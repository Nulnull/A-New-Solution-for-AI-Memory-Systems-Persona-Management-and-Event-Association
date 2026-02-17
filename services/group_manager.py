"""
Group Chat Manager: Multi-Agent Orchestration Service

Handles:
  - Routing: Determines which agent(s) should respond to a user message
  - Debate Loop: Manages multi-turn agent-to-agent exchanges
  - Memory Isolation: Each agent has independent memory from its source session
  - Interrupt Handling: Cancels debate when user sends a new message
  - ★ Memory Sync-Back: Copies LTM/MTM/Graph from group chat back to source sessions

Architecture:
  - ★ v2: Agents are loaded from existing 1-on-1 sessions
  - Each agent inherits persona, avatar, and memories from its source session
  - No separate OS processes; everything runs in the same asyncio event loop
"""
import asyncio
import json
import logging
from typing import Optional, Callable, Awaitable, Dict, Any, List

from app_config import AppConfig
from models.schemas import (
    ChatMessage, new_id, AIReply, AISegment,
    MemoryEntry, MidTermMemoryEntry,
)
from models import database as db

logger = logging.getLogger(__name__)


class GroupChatService:
    """
    Orchestrates multi-agent group chat within a single session.

    ★ v2: Agents are loaded from existing 1-on-1 sessions.
       Each agent inherits persona, avatar, and memory from its source session.
    """

    def __init__(self, model_client, memory_service):
        self.model_client = model_client
        self.memory_service = memory_service
        self._debate_task: Optional[asyncio.Task] = None
        self._interrupted = False
        self._broadcast: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None

    def set_broadcast(self, fn: Callable[[Dict[str, Any]], Awaitable[None]]):
        self._broadcast = fn

    async def _emit(self, event: str, data: Dict[str, Any] = None):
        if self._broadcast:
            await self._broadcast({"event": event, **(data or {})})

    # ─── Agent Config Helpers ─────────────────────────────────────────

    @staticmethod
    def parse_group_config(session) -> Dict[str, Any]:
        """Parse group_config JSON from a Session object."""
        try:
            config = json.loads(session.group_config) if session.group_config else {}
        except (json.JSONDecodeError, TypeError):
            config = {}

        cfg = AppConfig()

        # ★ v2: agents list with source_session_id
        agents = config.get("agents", [])
        agent_a = {}
        agent_b = {}

        if agents and len(agents) >= 2:
            agent_a = agents[0]
            agent_b = agents[1]
        else:
            # Legacy fallback
            agent_a = config.get("agent_a", {"id": "A", "name": "Agent A"})
            agent_b = config.get("agent_b", {"id": "B", "name": "Agent B"})

        agent_a.setdefault("id", "A")
        agent_b.setdefault("id", "B")
        agent_a.setdefault("emoji", "🐯")
        agent_b.setdefault("emoji", "🦊")
        agent_a.setdefault("avatar", "")
        agent_b.setdefault("avatar", "")
        agent_a.setdefault("name", "Agent A")
        agent_b.setdefault("name", "Agent B")
        agent_a.setdefault("persona", "")
        agent_b.setdefault("persona", "")
        agent_a.setdefault("source_session_id", "")
        agent_b.setdefault("source_session_id", "")

        return {
            "agent_a": agent_a,
            "agent_b": agent_b,
            "agents": agents,
            "debate_max_rounds": config.get("debate_max_rounds",
                                            cfg.hyper.get("group_debate_max_rounds", 6)),
            "debate_delay": config.get("debate_delay",
                                       cfg.hyper.get("group_debate_delay", 1.5)),
        }

    @staticmethod
    async def load_agent_from_session(session_id: str, agent_id: str = "A") -> Dict[str, Any]:
        """
        ★ NEW: Load agent config from an existing 1-on-1 session.
        Returns dict with: id, name, persona, source_session_id, color, emoji, avatar
        """
        default_color = "#6C5CE7" if agent_id == "A" else "#00B894"
        default_emoji = "🐯" if agent_id == "A" else "🦊"

        session = await db.get_session_by_id(session_id)
        if not session:
            return {
                "id": agent_id,
                "name": f"Agent {agent_id}",
                "persona": "",
                "source_session_id": session_id,
                "color": default_color,
                "emoji": default_emoji,
                "avatar": "",
            }

        persona = await db.get_persona(session_id)

        return {
            "id": agent_id,
            "name": session.title,
            "persona": persona,
            "source_session_id": session_id,
            "color": default_color,
            "emoji": default_emoji,
            "avatar": "",
        }

    # ─── Routing ──────────────────────────────────────────────────────

    async def route(
        self,
        user_text: str,
        agent_a_config: Dict,
        agent_b_config: Dict,
        conversation_history: List[Dict[str, str]],
    ) -> str:
        """
        Determine which agent(s) should respond.
        Returns: "A" | "B" | "BOTH"
        """
        a_name = agent_a_config.get("name", "Agent A")
        b_name = agent_b_config.get("name", "Agent B")
        a_persona_hint = agent_a_config.get("persona", "")[:200]
        b_persona_hint = agent_b_config.get("persona", "")[:200]

        routing_prompt = f"""你是一个对话路由器。当前有两个AI角色在群聊中：
- {a_name}: {a_persona_hint or '通用角色'}
- {b_name}: {b_persona_hint or '通用角色'}

用户刚才说了: "{user_text}"

请判断应该由谁回复。规则：
1. 如果用户明确指名某个角色，就由那个角色回复
2. 如果话题更适合某个角色的专长/性格，由该角色回复
3. 如果话题有争议性、可以辩论、或两个角色都有独特见解，返回 BOTH 进入辩论模式
4. 如果无法判断，默认返回 A

请只回复一个词: A 或 B 或 BOTH"""

        recent_history = conversation_history[-4:] if conversation_history else []
        messages = []
        for h in recent_history:
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": routing_prompt})

        try:
            result = await self.model_client._call_api(
                "reply_model", messages, temperature=0.1
            )
            if result:
                result = result.strip().upper()
                if "BOTH" in result:
                    return "BOTH"
                elif "B" in result and "A" not in result:
                    return "B"
                else:
                    return "A"
        except Exception as e:
            logger.error(f"Routing failed: {e}")

        return "A"

    # ─── Single Agent Reply ───────────────────────────────────────────

    async def generate_agent_reply(
        self,
        agent_id: str,
        agent_config: Dict,
        user_messages: List[str],
        conversation_history: List[Dict[str, str]],
        session_id: str,
        topic_id: str = "",
    ) -> Optional[AIReply]:
        """
        Generate a reply from a specific agent.
        ★ v2: Uses source session's persona + memory for richer context.
        """
        agent_name = agent_config.get("name", f"Agent {agent_id}")
        agent_persona = agent_config.get("persona", "")
        source_sid = agent_config.get("source_session_id", "")

        # Build agent-specific system prompt
        system_parts = [
            f"你是{agent_name}。你正在一个群聊中与用户和另一个AI角色交流。",
            f"请用{agent_name}的身份和语气回复。",
        ]
        if agent_persona:
            system_parts.append(f"\n你的角色设定:\n{agent_persona}")

        # ★ Load memory from source session if available
        memory_context = await self._build_source_memory_context(source_sid)
        if memory_context:
            system_parts.append(memory_context)

        system_prompt = "\n".join(system_parts)

        # Build messages for API call
        messages = [{"role": "system", "content": system_prompt}]

        cfg = AppConfig()
        max_ctx = cfg.hyper.get("conversation_context_max", 20)
        for h in conversation_history[-max_ctx:]:
            messages.append({"role": h["role"], "content": h["content"]})

        user_combined = "\n".join(user_messages)
        messages.append({"role": "user", "content": user_combined})

        try:
            result = await self.model_client._call_api(
                "reply_model", messages, temperature=0.7
            )
            if result:
                segment = AISegment(text=result.strip())
                reply = AIReply(topic_id=topic_id, segments=[segment])
                return reply
        except Exception as e:
            logger.error(f"Agent {agent_id} reply generation failed: {e}")

        return None

    async def _build_source_memory_context(self, source_sid: str) -> str:
        """Load memory context from source session for agent enrichment."""
        if not source_sid:
            return ""
        parts = []
        try:
            ltm = await self.memory_service.get_active_ltm(source_sid)
            if ltm:
                ltm_texts = [e.content for e in ltm[:10]]
                parts.append("[你的长期记忆]:\n" + "\n".join(f"- {t}" for t in ltm_texts))

            stm = await self.memory_service.get_active_stm(source_sid)
            if stm:
                stm_texts = [e.content for e in stm[:5]]
                parts.append("[你的近期记忆]:\n" + "\n".join(f"- {t}" for t in stm_texts))
        except Exception as e:
            logger.error(f"Failed to load source session memory: {e}")
        return "\n\n".join(parts) if parts else ""

    # ─── Debate Loop ──────────────────────────────────────────────────

    async def run_debate(
        self,
        user_text: str,
        agent_a_config: Dict,
        agent_b_config: Dict,
        conversation_history: List[Dict[str, str]],
        session_id: str,
        topic_id: str = "",
        max_rounds: int = 6,
        delay: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        Run a debate loop between Agent A and Agent B.
        ★ v2: Loads source session memories for each agent.
        """
        self._interrupted = False
        turns: List[Dict[str, Any]] = []

        a_name = agent_a_config.get("name", "Agent A")
        b_name = agent_b_config.get("name", "Agent B")
        a_persona = agent_a_config.get("persona", "")
        b_persona = agent_b_config.get("persona", "")
        a_source_sid = agent_a_config.get("source_session_id", "")
        b_source_sid = agent_b_config.get("source_session_id", "")

        debate_history = []
        speakers = [
            ("A", a_name, a_persona, agent_a_config, a_source_sid),
            ("B", b_name, b_persona, agent_b_config, b_source_sid),
        ]

        for round_num in range(max_rounds):
            for speaker_idx, (agent_id, name, persona, config, source_sid) in enumerate(speakers):
                if self._interrupted:
                    logger.info(f"Debate interrupted at round {round_num+1}, speaker {name}")
                    await self._emit("debate_interrupted", {
                        "round": round_num + 1,
                        "interrupted_by": "user",
                    })
                    return turns

                other_name = b_name if agent_id == "A" else a_name

                system_parts = [
                    f"你是{name}，正在与{other_name}进行辩论/讨论。",
                    f"用户说了: \"{user_text}\"",
                ]
                if persona:
                    system_parts.append(f"\n你的角色设定:\n{persona}")

                # ★ Load source memory context
                memory_ctx = await self._build_source_memory_context(source_sid)
                if memory_ctx:
                    system_parts.append(f"\n{memory_ctx}")

                system_parts.append(
                    f"\n请根据你的角色立场给出回应。保持简洁有力（2-4句话）。"
                    f"这是第{round_num+1}轮辩论。"
                )

                messages = [{"role": "system", "content": "\n".join(system_parts)}]
                for h in conversation_history[-6:]:
                    messages.append({"role": h["role"], "content": h["content"]})
                for dt in debate_history:
                    role = "assistant" if dt["agent_id"] == agent_id else "user"
                    messages.append({
                        "role": role,
                        "content": f"[{dt['agent_name']}]: {dt['text']}",
                    })
                if not debate_history:
                    messages.append({"role": "user", "content": user_text})

                await self._emit("status", {
                    "text": f"{name} is thinking...",
                    "style": "yellow",
                })

                try:
                    result = await self.model_client._call_api(
                        "reply_model", messages, temperature=0.8
                    )
                except asyncio.CancelledError:
                    logger.info("Debate generation cancelled")
                    return turns
                except Exception as e:
                    logger.error(f"Debate turn failed for {name}: {e}")
                    result = f"({name} 暂时无法回应)"

                if not result:
                    result = f"({name} 暂时无法回应)"

                text = result.strip()
                turn = {
                    "agent_id": agent_id,
                    "agent_name": name,
                    "text": text,
                    "round": round_num + 1,
                    "source_session_id": source_sid,
                }
                turns.append(turn)
                debate_history.append(turn)

                segment_id = new_id()
                await self._emit("group_ai_segment", {
                    "topic_id": topic_id,
                    "agent_id": agent_id,
                    "agent_name": name,
                    "agent_emoji": "",  # Frontend resolves from avatarMap
                    "source_session_id": source_sid,
                    "segment": {"id": segment_id, "text": text, "quotes": []},
                    "round": round_num + 1,
                    "is_debate": True,
                })

                chat_msg = ChatMessage(
                    id=segment_id,
                    session_id=session_id,
                    role="ai",
                    agent_id=agent_id,
                    content=text,
                    message_type="text",
                    meta_data=json.dumps({
                        "agent_name": name,
                        "source_session_id": source_sid,
                        "is_debate": True,
                        "round": round_num + 1,
                    }, ensure_ascii=False),
                )
                await db.save_chat_message(chat_msg)
                await asyncio.sleep(delay)

                if self._interrupted:
                    return turns

        await self._emit("debate_complete", {
            "total_rounds": max_rounds,
            "total_turns": len(turns),
        })
        return turns

    # ─── Memory Sync-Back ────────────────────────────────────────────

    async def sync_memories_to_source_sessions(
        self,
        group_session_id: str,
        group_config: Dict[str, Any],
    ):
        """
        ★ NEW: After a group chat topic ends, sync important memories
        back to the source sessions of each agent.
        Memories are prefixed with "用户在群聊中提到..." so the original
        sessions know this info came from a group conversation.
        """
        agents = group_config.get("agents", [])
        if not agents:
            # Legacy fallback
            for key in ("agent_a", "agent_b"):
                agent = group_config.get(key, {})
                if agent.get("source_session_id"):
                    agents.append(agent)

        if not agents:
            return

        for agent in agents:
            source_sid = agent.get("source_session_id", "")
            if not source_sid:
                continue
            agent_name = agent.get("name", "")

            try:
                # Sync LTM
                ltm_entries = await db.get_memories(group_session_id, "ltm", include_blocked=False)
                for entry in ltm_entries:
                    prefixed = f"[群聊] 用户在群聊中提到: {entry.content}"
                    new_entry = MemoryEntry(
                        session_id=source_sid,
                        agent_id="main",
                        content=prefixed,
                        source_topic_id=entry.source_topic_id,
                        importance=max(entry.importance - 10, 30),
                        memory_type="ltm",
                    )
                    embedding_blob = await self.memory_service._compute_embedding_blob(prefixed)
                    await db.save_memory(new_entry, embedding_blob=embedding_blob)

                # Sync MTM
                mtm_entries = await db.get_all_mtm(group_session_id, include_deleted=False)
                for mtm in mtm_entries:
                    if mtm.status != "active":
                        continue
                    prefixed = f"[群聊] 用户在群聊中提到: {mtm.summary}"
                    new_mtm = MidTermMemoryEntry(
                        session_id=source_sid,
                        agent_id="main",
                        summary=prefixed,
                        keywords=mtm.keywords,
                        heat_score=max(mtm.heat_score - 10, 30),
                        access_count=1,
                        status="active",
                    )
                    embedding_blob = await self.memory_service._compute_embedding_blob(prefixed)
                    await db.save_mtm(new_mtm, embedding_blob=embedding_blob)

                # Sync Knowledge Graph
                try:
                    from services.graph_service import get_graph_service
                    graph_svc = get_graph_service()
                    group_graph = await graph_svc.get_full_graph(group_session_id, max_nodes=500)
                    if group_graph and group_graph.get("nodes"):
                        await graph_svc.merge_graph_to_session(
                            source_session_id=source_sid,
                            graph_data=group_graph,
                            prefix="[群聊]",
                        )
                except Exception as e:
                    logger.error(f"Graph sync to {source_sid} failed: {e}")

                logger.info(f"Memory sync-back: group {group_session_id} → {source_sid} ({agent_name})")
            except Exception as e:
                logger.error(f"Memory sync-back failed for {source_sid}: {e}")

    # ─── Interrupt Control ────────────────────────────────────────────

    def interrupt_debate(self):
        self._interrupted = True
        if self._debate_task and not self._debate_task.done():
            self._debate_task.cancel()
            logger.info("Debate task cancelled via interrupt")

    def set_debate_task(self, task: asyncio.Task):
        self._debate_task = task

    def clear_debate_task(self):
        self._debate_task = None
        self._interrupted = False

    @property
    def is_debating(self) -> bool:
        return self._debate_task is not None and not self._debate_task.done()