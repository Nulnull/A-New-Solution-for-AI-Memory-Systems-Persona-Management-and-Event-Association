"""
Dreaming Service: background daemon that proactively consolidates memories
during user idle periods.

When the user has been inactive for a configurable duration (default 60s),
the daemon triggers a "dream cycle" that:
  1. Gathers all active MTM + LTM + STM entries for the current session
  2. Calls the memory_summarizer_model to analyze and consolidate
  3. Merges duplicate memories, logs contradictions, generates inferences

Place this file at: services/dreaming_service.py
"""
import asyncio
import json
import logging
import time
from typing import Optional, Callable, Awaitable, Dict, Any, List

from app_config import AppConfig
from models import database as db

logger = logging.getLogger(__name__)


class DreamingService:
    """
    Background daemon that monitors user idle time and triggers
    proactive memory consolidation ("dreaming") when idle threshold
    is exceeded.

    Reuses the existing memory_summarizer_model API for LLM analysis.
    """

    def __init__(self, model_client, memory_service):
        self.model_client = model_client
        self.memory_service = memory_service

        self._session_id: str = ""
        self._last_user_activity: float = time.time()
        self._is_dreaming: bool = False
        self._dream_done_this_idle: bool = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._current_dream_task: Optional[asyncio.Task] = None
        self._broadcast: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
        self._running: bool = False

        # Stats from last dream cycle
        self._last_dream_stats: Dict[str, Any] = {}

    # ─── Lifecycle ────────────────────────────────────────────────────

    def start(self):
        """Start the background monitor loop."""
        if self._monitor_task and not self._monitor_task.done():
            return
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info("Dreaming service started")

    def stop(self):
        """Stop the background monitor loop gracefully."""
        self._running = False
        if self._current_dream_task and not self._current_dream_task.done():
            self._current_dream_task.cancel()
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
        logger.info("Dreaming service stopped")

    def set_broadcast(self, fn: Callable[[Dict[str, Any]], Awaitable[None]]):
        self._broadcast = fn

    def set_session(self, session_id: str):
        """Switch session context. Resets idle tracking."""
        self._session_id = session_id
        self._dream_done_this_idle = False
        self._is_dreaming = False
        if self._current_dream_task and not self._current_dream_task.done():
            self._current_dream_task.cancel()
            self._current_dream_task = None

    async def _emit(self, event: str, data: Dict[str, Any] = None):
        if self._broadcast:
            try:
                await self._broadcast({"event": event, **(data or {})})
            except Exception:
                pass

    # ─── User Activity Tracking ───────────────────────────────────────

    def record_user_activity(self):
        """Called whenever user sends a message, types, or interacts."""
        self._last_user_activity = time.time()
        # Reset the "already dreamed" flag so we can dream again
        # after the user's next idle period
        self._dream_done_this_idle = False

        # If currently dreaming, cancel it — user is back
        if self._is_dreaming and self._current_dream_task and not self._current_dream_task.done():
            self._current_dream_task.cancel()
            self._is_dreaming = False
            logger.info("Dream interrupted by user activity")

    # ─── Monitor Loop ─────────────────────────────────────────────────

    async def _monitor_loop(self):
        """Periodically check if user has been idle long enough to dream."""
        while self._running:
            try:
                await asyncio.sleep(5)  # Check every 5 seconds

                cfg = AppConfig()
                if not cfg.hyper.get("dreaming_enabled", True):
                    continue

                if not self._session_id:
                    continue

                if self._is_dreaming or self._dream_done_this_idle:
                    continue

                threshold = cfg.hyper.get("dreaming_idle_threshold", 60)
                idle_time = time.time() - self._last_user_activity

                if idle_time >= threshold:
                    logger.info(
                        f"Idle threshold reached ({idle_time:.0f}s >= {threshold}s), "
                        f"starting dream cycle for session {self._session_id}"
                    )
                    self._current_dream_task = asyncio.create_task(
                        self._run_dream_cycle()
                    )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Dreaming monitor error: {e}")
                await asyncio.sleep(10)

    # ─── Dream Cycle ──────────────────────────────────────────────────

    async def _run_dream_cycle(self):
        """
        Execute one consolidation cycle:
        1. Gather all memories for current session
        2. Call LLM to find duplicates, contradictions, and inferences
        3. Apply the consolidation results
        """
        self._is_dreaming = True
        sid = self._session_id
        stats = {"merges": 0, "contradictions": 0, "inferences": 0, "session_id": sid}

        try:
            await self._emit("dreaming_start", {"session_id": sid})
            await self._emit("status", {"text": "💤 Dreaming — consolidating memories..."})

            # Step 1: Gather all memory data
            mtm_entries = await db.get_active_mtm(sid)
            ltm_entries = await self.memory_service.get_active_ltm(sid)
            stm_entries = await self.memory_service.get_active_stm(sid)

            total = len(mtm_entries) + len(ltm_entries) + len(stm_entries)
            if total < 3:
                logger.info("Not enough memories to consolidate, skipping dream cycle")
                self._dream_done_this_idle = True
                self._is_dreaming = False
                await self._emit("status", {"text": "Ready"})
                return

            # Step 2: Build memory inventory for LLM
            memory_inventory = self._build_memory_inventory(mtm_entries, ltm_entries, stm_entries)

            # Step 3: Call LLM for consolidation analysis
            consolidation = await self._call_consolidation_llm(memory_inventory)

            if consolidation is None:
                logger.warning("Dream cycle: LLM returned no consolidation results")
                self._dream_done_this_idle = True
                self._is_dreaming = False
                await self._emit("status", {"text": "Ready"})
                return

            # Step 4: Apply consolidation results
            stats = await self._apply_consolidation(consolidation, sid)
            stats["session_id"] = sid

            self._last_dream_stats = stats
            logger.info(
                f"Dream cycle complete: {stats['merges']} merges, "
                f"{stats['contradictions']} contradictions, "
                f"{stats['inferences']} inferences"
            )

            # Step 5: Notify frontend of memory updates
            if stats["merges"] > 0 or stats["inferences"] > 0:
                stm = await self.memory_service.get_stm(sid)
                ltm = await self.memory_service.get_ltm(sid)
                mtm = await db.get_active_mtm(sid)
                await self._emit("memory_updated", {
                    "stm": [e.model_dump() for e in stm],
                    "ltm": [e.model_dump() for e in ltm],
                    "mtm": [e.model_dump() for e in mtm],
                })

            await self._emit("dreaming_done", stats)
            await self._emit("status", {"text": "Ready"})

        except asyncio.CancelledError:
            logger.info("Dream cycle cancelled (user returned)")
            await self._emit("status", {"text": "Ready"})
        except Exception as e:
            logger.error(f"Dream cycle failed: {e}")
            await self._emit("status", {"text": "Ready"})
        finally:
            self._is_dreaming = False
            self._dream_done_this_idle = True
            self._current_dream_task = None

    # ─── Memory Inventory Builder ─────────────────────────────────────

    def _build_memory_inventory(self, mtm_entries, ltm_entries, stm_entries) -> str:
        """Build a text inventory of all memories for the LLM to analyze."""
        lines = []

        if mtm_entries:
            lines.append("=== Mid-Term Memory (MTM) ===")
            for e in mtm_entries:
                kw = ", ".join(e.keywords) if e.keywords else ""
                lines.append(
                    f"[MTM:{e.id}] heat={e.heat_score}, access={e.access_count}, "
                    f"keywords=[{kw}]\n  {e.summary}"
                )

        if ltm_entries:
            lines.append("\n=== Long-Term Memory (LTM) ===")
            for e in ltm_entries:
                lines.append(f"[LTM:{e.id}] importance={e.importance}\n  {e.content}")

        if stm_entries:
            lines.append("\n=== Short-Term Memory (STM) ===")
            for e in stm_entries:
                lines.append(f"[STM:{e.id}] importance={e.importance}\n  {e.content}")

        return "\n".join(lines)

    # ─── LLM Consolidation Call ───────────────────────────────────────

    async def _call_consolidation_llm(self, memory_inventory: str) -> Optional[Dict]:
        """
        Call the memory_summarizer_model to analyze memories and suggest
        consolidation operations.

        Returns a dict with keys: merges, contradictions, inferences
        """
        system_prompt = """你是一个记忆整理专家。你的任务是分析以下记忆库中的所有条目，执行记忆整合。

请仔细分析所有记忆条目，找出：

1. **重复项 (merges)**：语义相同或高度重叠的记忆对。对于每对，指定保留哪一个（keep_id），移除哪一个（remove_id），并给出合并后的内容（merged_content）。
2. **矛盾 (contradictions)**：内容互相矛盾的记忆对。列出两个ID和矛盾说明。
3. **推论 (inferences)**：基于现有记忆可以推断出的新知识。给出推论内容和重要度评分（0-100）。

请严格以如下 JSON 格式输出：
```json
{
  "merges": [
    {"keep_id": "xxx", "remove_id": "yyy", "merged_content": "合并后的内容"}
  ],
  "contradictions": [
    {"id_a": "xxx", "id_b": "yyy", "description": "矛盾说明"}
  ],
  "inferences": [
    {"content": "推论内容", "importance": 50}
  ]
}
```

规则：
- 仅当两条记忆确实高度重复时才建议合并，不要过度合并
- 矛盾检测要准确，只标记真正互相矛盾的内容
- 推论应基于多条已有记忆的交叉推理，不要凭空编造
- 推论的 importance 低于 40 的不要输出
- 如果没有需要操作的内容，输出空数组即可
- 只输出 JSON，不要有其他文字"""

        user_prompt = f"以下是当前的记忆库，请分析并给出整合建议：\n\n{memory_inventory}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            raw_response = await self.model_client._call_api(
                "memory_summarizer_model", messages, temperature=0.2
            )
            if not raw_response:
                logger.warning("Dreaming: memory_summarizer_model returned empty response")
                return None

            # Parse JSON from response
            result = self.model_client._extract_json_from_text(raw_response)
            if result and isinstance(result, dict):
                return result

            # Fallback: try to find JSON in the text
            import re
            json_match = re.search(r'\{[\s\S]*\}', raw_response)
            if json_match:
                return json.loads(json_match.group())

            logger.warning(f"Dreaming: could not parse LLM response as JSON")
            return None

        except Exception as e:
            logger.error(f"Dreaming LLM call failed: {e}")
            return None

    # ─── Apply Consolidation Results ──────────────────────────────────

    async def _apply_consolidation(self, consolidation: Dict, session_id: str) -> Dict[str, int]:
        """Apply the LLM-suggested consolidation operations."""
        stats = {"merges": 0, "contradictions": 0, "inferences": 0}

        # ── Apply Merges ──
        merges = consolidation.get("merges", [])
        for merge in merges:
            try:
                keep_id = merge.get("keep_id", "")
                remove_id = merge.get("remove_id", "")
                merged_content = merge.get("merged_content", "")
                if not keep_id or not remove_id:
                    continue

                # Determine which layer the IDs belong to
                await self._apply_single_merge(keep_id, remove_id, merged_content, session_id)
                stats["merges"] += 1
                logger.info(f"Dream merge: keep={keep_id}, remove={remove_id}")

            except Exception as e:
                logger.error(f"Dream merge failed: {e}")

        # ── Log Contradictions ──
        contradictions = consolidation.get("contradictions", [])
        for contradiction in contradictions:
            try:
                id_a = contradiction.get("id_a", "")
                id_b = contradiction.get("id_b", "")
                desc = contradiction.get("description", "")
                if id_a and id_b:
                    stats["contradictions"] += 1
                    logger.warning(f"Dream contradiction: {id_a} vs {id_b}: {desc}")
                    await self._emit("dreaming_contradiction", {
                        "id_a": id_a,
                        "id_b": id_b,
                        "description": desc,
                    })
            except Exception as e:
                logger.error(f"Dream contradiction logging failed: {e}")

        # ── Apply Inferences ──
        inferences = consolidation.get("inferences", [])
        for inference in inferences:
            try:
                content = inference.get("content", "").strip()
                importance = inference.get("importance", 50)
                if not content or importance < 40:
                    continue

                from models.schemas import MemoryEntry
                entry = MemoryEntry(
                    session_id=session_id,
                    content=f"[推理] {content}",
                    importance=importance,
                    memory_type="ltm" if importance >= 70 else "stm",
                    source_topic_id="dreaming",
                )
                if entry.memory_type == "ltm":
                    await self.memory_service.add_ltm(entry)
                else:
                    await self.memory_service.add_stm(entry)

                stats["inferences"] += 1
                logger.info(f"Dream inference added: importance={importance}, type={entry.memory_type}")

            except Exception as e:
                logger.error(f"Dream inference failed: {e}")

        return stats

    async def _apply_single_merge(
        self, keep_id: str, remove_id: str, merged_content: str, session_id: str
    ):
        """
        Merge two memory entries. Supports cross-layer merges
        (MTM+MTM, LTM+LTM, STM+STM, or mixed).
        """
        keep_type = self._detect_id_prefix(keep_id)
        remove_type = self._detect_id_prefix(remove_id)

        # Strip any prefix tags the LLM may have added (e.g. "MTM:abc123" → "abc123")
        keep_id_clean = keep_id.split(":")[-1] if ":" in keep_id else keep_id
        remove_id_clean = remove_id.split(":")[-1] if ":" in remove_id else remove_id

        # ── MTM merge ──
        if keep_type == "mtm" and remove_type == "mtm":
            keep_entry = await db.get_mtm_by_id(keep_id_clean)
            remove_entry = await db.get_mtm_by_id(remove_id_clean)
            if keep_entry and remove_entry:
                # Update the kept entry with merged content
                new_heat = min(100, keep_entry.heat_score + remove_entry.heat_score // 3)
                new_count = keep_entry.access_count + remove_entry.access_count
                merged_kw = list(set(keep_entry.keywords + remove_entry.keywords))
                await db.update_mtm(
                    keep_id_clean,
                    summary=merged_content or keep_entry.summary,
                    heat_score=new_heat,
                    access_count=new_count,
                    keywords=merged_kw,
                )
                await db.update_mtm(remove_id_clean, status="deleted")

                # Update embedding for merged content
                try:
                    from services.embedding_service import get_embedding_service
                    emb = get_embedding_service()
                    if emb.is_loaded:
                        vec = await emb.encode_single(merged_content or keep_entry.summary)
                        await db.update_mtm_embedding(keep_id_clean, emb.to_bytes(vec))
                except Exception:
                    pass
            return

        # ── STM/LTM merge ──
        if keep_type in ("stm", "ltm") and remove_type in ("stm", "ltm"):
            # Update kept entry content
            if merged_content:
                await db.update_memory_content(keep_id_clean, merged_content)
                # Update embedding
                try:
                    from services.embedding_service import get_embedding_service
                    emb = get_embedding_service()
                    if emb.is_loaded:
                        vec = await emb.encode_single(merged_content)
                        await db.update_memory_embedding(keep_id_clean, emb.to_bytes(vec))
                except Exception:
                    pass
            # Delete removed entry
            await self.memory_service.delete_memory(remove_id_clean)
            return

        # ── Cross-layer merge (MTM + STM/LTM): just delete the less important one ──
        if remove_type == "mtm":
            await db.update_mtm(remove_id_clean, status="deleted")
        else:
            await self.memory_service.delete_memory(remove_id_clean)

    @staticmethod
    def _detect_id_prefix(id_str: str) -> str:
        """Detect memory type from the ID prefix used in the inventory."""
        id_upper = id_str.upper()
        if id_upper.startswith("MTM:"):
            return "mtm"
        elif id_upper.startswith("LTM:"):
            return "ltm"
        elif id_upper.startswith("STM:"):
            return "stm"
        return "unknown"

    # ─── Status / API ─────────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """Return current dreaming status for API/debug."""
        cfg = AppConfig()
        idle_time = time.time() - self._last_user_activity
        threshold = cfg.hyper.get("dreaming_idle_threshold", 60)
        return {
            "enabled": cfg.hyper.get("dreaming_enabled", True),
            "is_dreaming": self._is_dreaming,
            "dream_done_this_idle": self._dream_done_this_idle,
            "idle_seconds": round(idle_time, 1),
            "idle_threshold": threshold,
            "time_until_dream": max(0, round(threshold - idle_time, 1)),
            "session_id": self._session_id,
            "last_stats": self._last_dream_stats,
            "running": self._running,
        }