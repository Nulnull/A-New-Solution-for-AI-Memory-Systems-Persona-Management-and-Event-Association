"""
Memory Service: handles STM, LTM, MTM, and Style Memory lifecycle.
Coordinates with database and model client.
All operations are session-aware for data isolation.

=== v2.0: Vector Retrieval / RAG ===
- MTM ingest now uses cosine similarity instead of Jaccard for merge decisions.
- New `retrieve_relevant_memories()` performs semantic search across LTM + MTM.
- STM "recent 5" mechanism is preserved as-is; vector search supplements it.
- All embedding computations are non-blocking (run_in_executor).
"""
import logging
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict
from models.schemas import (
    MemoryEntry, StyleMemoryEntry, MemorySummaryResult,
    MidTermMemoryEntry, TopicDigest,
)
from models import database as db
from app_config import AppConfig

logger = logging.getLogger(__name__)


class MemoryService:
    """Manages all three memory subsystems (STM, LTM, Style) with session isolation."""

    async def init(self):
        """Initialize database tables."""
        await db.init_db()

    # ─── STM Operations ──────────────────────────────────────────────

    async def get_stm(self, session_id: str, include_blocked: bool = True) -> List[MemoryEntry]:
        return await db.get_memories(session_id, "stm", include_blocked=include_blocked)

    async def get_active_stm(self, session_id: str) -> List[MemoryEntry]:
        """Get non-blocked STM entries for prompt injection."""
        return await db.get_memories(session_id, "stm", include_blocked=False)

    async def add_stm(self, entry: MemoryEntry):
        entry.memory_type = "stm"
        # Generate embedding for the new STM entry
        embedding_blob = await self._compute_embedding_blob(entry.content)
        await db.save_memory(entry, embedding_blob=embedding_blob)
        cfg = AppConfig()
        await db.evict_oldest_stm(entry.session_id, cfg.hyper["max_stm_size"])

    async def process_topic_memories(self, summary: MemorySummaryResult, topic_id: str, session_id: str):
        """
        After topic ends, store memory entries from summarizer.
        Auto-promote high-importance items to LTM.
        """
        cfg = AppConfig()
        threshold = cfg.hyper.get("ltm_importance_threshold", 70)

        for item in summary.items:
            mem_type = "ltm" if item.importance >= threshold else "stm"
            entry = MemoryEntry(
                session_id=session_id,
                content=item.content,
                source_topic_id=topic_id,
                importance=item.importance,
                memory_type=mem_type,
            )
            if mem_type == "stm":
                await self.add_stm(entry)
            else:
                await self.add_ltm(entry)

        logger.info(f"Processed {len(summary.items)} memory entries for topic {topic_id} (session={session_id})")

    # ─── LTM Operations ──────────────────────────────────────────────

    async def get_ltm(self, session_id: str, include_blocked: bool = True) -> List[MemoryEntry]:
        return await db.get_memories(session_id, "ltm", include_blocked=include_blocked)

    async def get_active_ltm(self, session_id: str) -> List[MemoryEntry]:
        return await db.get_memories(session_id, "ltm", include_blocked=False)

    async def add_ltm(self, entry: MemoryEntry):
        entry.memory_type = "ltm"
        embedding_blob = await self._compute_embedding_blob(entry.content)
        await db.save_memory(entry, embedding_blob=embedding_blob)

    async def build_persona_prompt(self, session_id: str) -> str:
        """Build persona prompt from all active LTM entries for a session."""
        entries = await self.get_active_ltm(session_id)
        if not entries:
            return ""
        lines = [e.content for e in entries]
        return "以下是你需要记住的关于用户和对话历史的重要信息：\n" + "\n".join(f"- {l}" for l in lines)

    # ─── Semantic Retrieval (NEW) ────────────────────────────────────

    async def retrieve_relevant_memories(
        self,
        session_id: str,
        query_text: str,
        top_k: int = None,
        threshold: float = None,
    ) -> List[Dict]:
        """
        Semantic search across LTM and deep STM entries.
        Returns top-K most relevant memory entries sorted by similarity.

        Each result dict contains:
          - id, content, importance, memory_type, similarity (float)

        This does NOT replace the "recent STM top 5" — it supplements it
        for recalling older or distant memories via meaning.
        """
        cfg = AppConfig()
        if not cfg.hyper.get("semantic_retrieval_enabled", True):
            return []

        if top_k is None:
            top_k = cfg.hyper.get("semantic_retrieval_top_k", 3)
        if threshold is None:
            threshold = cfg.hyper.get("semantic_retrieval_threshold", 0.35)

        from services.embedding_service import get_embedding_service
        emb = get_embedding_service()
        if not emb.is_loaded:
            logger.warning("Embedding model not loaded, skipping semantic retrieval")
            return []

        # Encode query
        query_vec = await emb.encode_single(query_text)

        # Fetch all non-blocked memories with embeddings
        rows = await db.get_memories_with_embeddings(session_id, include_blocked=False)

        if not rows:
            return []

        # Build matrix of existing embeddings
        valid_rows = []
        vectors = []
        for r in rows:
            vec = emb.from_bytes_or_none(r["embedding"])
            if vec is not None:
                valid_rows.append(r)
                vectors.append(vec)

        if not valid_rows:
            return []

        matrix = np.stack(vectors)
        scores = emb.cosine_similarity_batch(query_vec, matrix)
        top_indices = emb.top_k_indices(scores, top_k, threshold)

        results = []
        for idx in top_indices:
            r = valid_rows[idx]
            results.append({
                "id": r["id"],
                "content": r["content"],
                "importance": r["importance"],
                "memory_type": r["memory_type"],
                "similarity": float(scores[idx]),
            })

        if results:
            logger.info(
                f"Semantic retrieval found {len(results)} relevant memories "
                f"(top sim={results[0]['similarity']:.3f})"
            )

        return results

    async def build_semantic_memory_prompt(
        self,
        session_id: str,
        query_text: str,
    ) -> str:
        """
        Build a prompt section from semantically retrieved memories.
        Formatted for injection into the system prompt alongside existing memory blocks.
        """
        results = await self.retrieve_relevant_memories(session_id, query_text)
        if not results:
            return ""

        lines = []
        for r in results:
            sim_pct = int(r["similarity"] * 100)
            mem_label = "LTM" if r["memory_type"] == "ltm" else "STM"
            lines.append(f"- [{mem_label}, 相关度:{sim_pct}%] {r['content']}")

        return "【语义检索记忆（与当前话题相关的历史记忆）】\n" + "\n".join(lines)

    # ─── Common Memory Operations ────────────────────────────────────

    async def update_memory(self, entry_id: str, **kwargs):
        await db.update_memory(entry_id, **kwargs)
        # If content is updated, recompute embedding
        if "content" in kwargs and kwargs["content"]:
            blob = await self._compute_embedding_blob(kwargs["content"])
            if blob:
                await db.update_memory_embedding(entry_id, blob)

    async def delete_memory(self, entry_id: str):
        await db.delete_memory(entry_id)

    async def promote_to_ltm(self, entry_id: str):
        await db.update_memory(entry_id, memory_type="ltm")

    async def demote_to_stm(self, entry_id: str):
        await db.update_memory(entry_id, memory_type="stm")

    async def toggle_block(self, entry_id: str, blocked: bool):
        await db.update_memory(entry_id, blocked=blocked)

    # ─── Style Memory Operations ─────────────────────────────────────

    async def get_style_memories(self, session_id: str) -> List[StyleMemoryEntry]:
        return await db.get_style_memories(session_id)

    async def add_style_memory(self, entry: StyleMemoryEntry):
        await db.save_style_memory(entry)

    async def update_style_memory(self, entry_id: str, **kwargs):
        await db.update_style_memory(entry_id, **kwargs)

    async def delete_style_memory(self, entry_id: str):
        await db.delete_style_memory(entry_id)

    async def get_style_prompt_texts(self, session_id: str) -> List[str]:
        """Get style memory texts for prompt injection, sorted by weight."""
        entries = await self.get_style_memories(session_id)
        return [e.text for e in entries if e.text.strip()]

    # ─── Embedding Helper ────────────────────────────────────────────

    async def _compute_embedding_blob(self, text: str) -> Optional[bytes]:
        """
        Compute embedding for a text string. Returns bytes blob or None.
        Non-blocking: uses the embedding service's async encode.
        """
        if not text or not text.strip():
            return None
        try:
            from services.embedding_service import get_embedding_service
            emb = get_embedding_service()
            if not emb.is_loaded:
                return None
            vec = await emb.encode_single(text)
            return emb.to_bytes(vec)
        except Exception as e:
            logger.error(f"Failed to compute embedding: {e}")
            return None


class MidTermMemoryService:
    """
    Mid-Term Memory: dynamic topic heat pool.
    Memories grow when mentioned (irrigation), decay over time,
    and promote to LTM when hot enough.
    All operations are session-aware.

    === v2.0: Vector Merge ===
    Ingest now uses cosine similarity between topic summary embeddings
    instead of Jaccard keyword overlap. Falls back to Jaccard if
    embedding model is not loaded.
    """

    def __init__(self, memory_service: MemoryService):
        self.memory_service = memory_service

    # ─── A. Ingestion / Update (记忆灌溉) — UPGRADED ────────────────

    async def ingest(self, digest: TopicDigest, session_id: str):
        """
        Feed a topic digest into the MTM pool for a specific session.

        v2.0: Uses cosine similarity between summary embeddings for merge
        decisions. Falls back to Jaccard keyword overlap if embeddings
        are unavailable.
        """
        cfg = AppConfig()

        if not digest.summary.strip():
            return

        incoming_kw = set(k.lower().strip() for k in digest.keywords if k.strip())
        if not incoming_kw:
            incoming_kw = set()

        # ── Compute embedding for the incoming digest ──
        from services.embedding_service import get_embedding_service
        emb = get_embedding_service()
        incoming_vec = None
        incoming_blob = None

        if emb.is_loaded:
            try:
                incoming_vec = await emb.encode_single(digest.summary)
                incoming_blob = emb.to_bytes(incoming_vec)
            except Exception as e:
                logger.error(f"MTM ingest: failed to encode digest summary: {e}")

        # ── Find best matching existing entry ──
        best_match_entry: Optional[MidTermMemoryEntry] = None
        best_match_dict: Optional[dict] = None
        best_score = 0.0
        use_vector = incoming_vec is not None

        if use_vector:
            # Vector-based merge: cosine similarity on embeddings
            active_rows = await db.get_active_mtm_with_embeddings(session_id)
            for row_dict in active_rows:
                existing_vec = emb.from_bytes_or_none(row_dict["embedding"])
                if existing_vec is None:
                    continue
                sim = emb.cosine_similarity(incoming_vec, existing_vec)
                if sim > best_score:
                    best_score = sim
                    best_match_dict = row_dict

            merge_threshold = cfg.hyper.get("mtm_vector_merge_threshold", 0.75)
            if best_match_dict and best_score >= merge_threshold:
                # Fetch the full MidTermMemoryEntry for the matched row
                best_match_entry = await db.get_mtm_by_id(best_match_dict["id"])
                logger.info(
                    f"MTM vector merge: cosine_sim={best_score:.3f} >= {merge_threshold} "
                    f"→ merging with id={best_match_dict['id']}"
                )
            else:
                logger.info(
                    f"MTM vector merge: best cosine_sim={best_score:.3f} < {merge_threshold} "
                    f"→ creating new entry"
                )
        else:
            # Fallback: Jaccard keyword overlap (legacy behavior)
            logger.info("MTM ingest: embedding unavailable, falling back to Jaccard merge")
            active_entries = await db.get_active_mtm(session_id)
            best_overlap = 0.0

            for entry in active_entries:
                existing_kw = set(k.lower().strip() for k in entry.keywords)
                if not existing_kw and not incoming_kw:
                    continue
                union = existing_kw | incoming_kw
                if not union:
                    continue
                overlap = len(existing_kw & incoming_kw) / len(union)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match_entry = entry

            merge_threshold = cfg.hyper.get("mtm_merge_threshold", 0.25)
            if best_match_entry and best_overlap >= merge_threshold:
                best_score = best_overlap
            else:
                best_match_entry = None

        # ── Merge or Create ──
        heat_on_hit = cfg.hyper.get("mtm_heat_on_hit", 20)
        summary_max_len = cfg.hyper.get("mtm_summary_max_length", 200)

        if best_match_entry:
            new_heat = min(100, best_match_entry.heat_score + heat_on_hit)
            new_count = best_match_entry.access_count + 1
            merged_kw = list(set(best_match_entry.keywords) | incoming_kw)
            fused_summary = best_match_entry.summary
            if digest.summary.strip() and digest.summary.strip() != best_match_entry.summary.strip():
                fused_summary = f"{best_match_entry.summary}；{digest.summary}"
                if len(fused_summary) > summary_max_len:
                    fused_summary = fused_summary[-summary_max_len:]

            update_kwargs = dict(
                summary=fused_summary,
                keywords=merged_kw,
                heat_score=new_heat,
                access_count=new_count,
                last_active_timestamp=datetime.now().isoformat(),
            )
            await db.update_mtm(best_match_entry.id, **update_kwargs)

            # Update embedding for the merged summary
            if emb.is_loaded:
                try:
                    merged_vec = await emb.encode_single(fused_summary)
                    await db.update_mtm_embedding(best_match_entry.id, emb.to_bytes(merged_vec))
                except Exception as e:
                    logger.error(f"MTM: failed to update merged embedding: {e}")

            logger.info(
                f"MTM irrigated: id={best_match_entry.id}, heat={new_heat}, "
                f"count={new_count}, score={best_score:.3f}"
            )
        else:
            initial_heat = cfg.hyper.get("mtm_initial_heat", 50)
            entry = MidTermMemoryEntry(
                session_id=session_id,
                summary=digest.summary,
                keywords=list(incoming_kw),
                heat_score=initial_heat,
                access_count=1,
            )
            await db.save_mtm(entry, embedding_blob=incoming_blob)
            logger.info(f"MTM new entry: id={entry.id}, keywords={entry.keywords}")

        await self._enforce_max_entries(session_id)

    async def _enforce_max_entries(self, session_id: str):
        """Remove lowest-heat active entries if exceeding mtm_max_entries."""
        cfg = AppConfig()
        max_entries = cfg.hyper.get("mtm_max_entries", 50)
        active_entries = await db.get_active_mtm(session_id)

        if len(active_entries) > max_entries:
            to_evict = active_entries[max_entries:]
            for entry in to_evict:
                await db.update_mtm(entry.id, status="deleted")
                logger.info(f"MTM evicted (over limit): id={entry.id}, heat={entry.heat_score}")

    # ─── B. Decay (记忆衰退) ────────────────────────────────────────

    async def decay(self, session_id: str, amount: int = None):
        if amount is None:
            cfg = AppConfig()
            amount = cfg.hyper.get("mtm_decay_amount", 5)
        await db.decay_all_mtm(session_id, amount)
        logger.info(f"MTM decay applied: -{amount} to all active entries (session={session_id})")

    # ─── C. Promotion (记忆晋升) ────────────────────────────────────

    async def check_and_promote(self, session_id: str):
        cfg = AppConfig()
        promote_heat = cfg.hyper.get("mtm_promote_heat", 80)
        promote_access = cfg.hyper.get("mtm_promote_access", 5)

        entries = await db.get_active_mtm(session_id)
        promoted = 0
        for entry in entries:
            if entry.heat_score > promote_heat and entry.access_count >= promote_access:
                ltm_entry = MemoryEntry(
                    session_id=session_id,
                    content=f"[MTM晋升] {entry.summary}",
                    importance=85,
                    memory_type="ltm",
                )
                await self.memory_service.add_ltm(ltm_entry)
                await db.update_mtm(entry.id, status="archived")
                promoted += 1
                logger.info(f"MTM promoted to LTM: id={entry.id}, summary={entry.summary[:50]}")

        if promoted:
            logger.info(f"MTM promotion check: {promoted} entries promoted to LTM")

    # ─── D. Retrieval — UPGRADED with Vector Search ──────────────────

    async def retrieve(self, session_id: str, user_messages: List[str]) -> List[MidTermMemoryEntry]:
        """
        Retrieve relevant MTM entries using vector similarity (primary)
        with keyword fallback (secondary).
        """
        cfg = AppConfig()
        text_blob = " ".join(user_messages)

        from services.embedding_service import get_embedding_service
        emb = get_embedding_service()

        matched_ids = set()
        matched_entries: List[MidTermMemoryEntry] = []

        # ── Primary: Vector search ──
        if emb.is_loaded and cfg.hyper.get("semantic_retrieval_enabled", True):
            try:
                query_vec = await emb.encode_single(text_blob)
                active_rows = await db.get_active_mtm_with_embeddings(session_id)

                valid_rows = []
                vectors = []
                for row_dict in active_rows:
                    if row_dict["heat_score"] <= 0:
                        continue
                    vec = emb.from_bytes_or_none(row_dict["embedding"])
                    if vec is not None:
                        valid_rows.append(row_dict)
                        vectors.append(vec)

                if valid_rows:
                    matrix = np.stack(vectors)
                    scores = emb.cosine_similarity_batch(query_vec, matrix)
                    threshold = cfg.hyper.get("semantic_retrieval_threshold", 0.35)
                    top_k = cfg.hyper.get("semantic_retrieval_top_k", 3)
                    top_indices = emb.top_k_indices(scores, top_k, threshold)

                    for idx in top_indices:
                        row_dict = valid_rows[idx]
                        entry = await db.get_mtm_by_id(row_dict["id"])
                        if entry:
                            matched_entries.append(entry)
                            matched_ids.add(entry.id)

                    if matched_entries:
                        logger.info(
                            f"MTM vector retrieval: found {len(matched_entries)} entries "
                            f"(top sim={float(scores[top_indices[0]]):.3f})"
                        )
            except Exception as e:
                logger.error(f"MTM vector retrieval failed: {e}")

        # ── Secondary: Keyword fallback (catches entries without embeddings) ──
        text_lower = text_blob.lower()
        tokens = set(text_lower.replace(",", " ").replace(".", " ").replace("，", " ")
                      .replace("。", " ").replace("？", " ").replace("！", " ")
                      .replace("、", " ").replace("；", " ").split())

        active_entries = await db.get_active_mtm(session_id)
        for entry in active_entries:
            if entry.id in matched_ids:
                continue
            if entry.heat_score <= 0:
                continue
            entry_kw = set(k.lower().strip() for k in entry.keywords)
            if not entry_kw:
                continue
            if entry_kw & tokens:
                matched_entries.append(entry)

        # Sort by heat_score descending
        matched_entries.sort(key=lambda e: e.heat_score, reverse=True)
        return matched_entries

    async def build_mtm_prompt(self, session_id: str, user_messages: List[str]) -> str:
        entries = await self.retrieve(session_id, user_messages)
        if not entries:
            return ""
        lines = []
        for e in entries[:5]:
            kw_str = ", ".join(e.keywords[:5])
            lines.append(f"- [热度:{e.heat_score}] {e.summary} (关键词: {kw_str})")
        return "【中期记忆（近期活跃话题）】\n" + "\n".join(lines)

    # ─── Full Lifecycle (after topic ends) ───────────────────────────

    async def process_after_topic(self, digest: TopicDigest, session_id: str):
        await self.ingest(digest, session_id)
        await self.decay(session_id)
        await self.check_and_promote(session_id)

    # ─── CRUD for API / Panel ────────────────────────────────────────

    async def get_all(self, session_id: str, include_deleted: bool = False) -> List[MidTermMemoryEntry]:
        return await db.get_all_mtm(session_id, include_deleted=include_deleted)

    async def get_active(self, session_id: str) -> List[MidTermMemoryEntry]:
        return await db.get_active_mtm(session_id)

    async def delete(self, entry_id: str):
        await db.delete_mtm(entry_id)

    async def force_promote(self, entry_id: str, session_id: str):
        """Manually promote an MTM entry to LTM regardless of thresholds."""
        entry = await db.get_mtm_by_id(entry_id)
        if not entry:
            return
        ltm_entry = MemoryEntry(
            session_id=session_id,
            content=f"[MTM手动晋升] {entry.summary}",
            importance=80,
            memory_type="ltm",
        )
        await self.memory_service.add_ltm(ltm_entry)
        await db.update_mtm(entry_id, status="archived")
        logger.info(f"MTM force-promoted to LTM: id={entry_id}")

    async def update(self, entry_id: str, **kwargs):
        await db.update_mtm(entry_id, **kwargs)
        # If summary is updated, recompute embedding
        if "summary" in kwargs and kwargs["summary"]:
            try:
                from services.embedding_service import get_embedding_service
                emb = get_embedding_service()
                if emb.is_loaded:
                    vec = await emb.encode_single(kwargs["summary"])
                    await db.update_mtm_embedding(entry_id, emb.to_bytes(vec))
            except Exception as e:
                logger.error(f"MTM: failed to update embedding on edit: {e}")
# ─── ★ GraphRAG Fused Retrieval (NEW) ────────────────────────────

    async def graphrag_retrieve(
        self,
        session_id: str,
        query_text: str,
    ) -> str:
        """
        ★ NEW: GraphRAG — fuse vector memory retrieval with graph expansion.
        
        Pipeline:
          1. Vector search → Top-K relevant memories
          2. Collect all text (query + memory contents)
          3. Find graph entities mentioned in that text
          4. Expand entity neighborhoods in the graph
          5. Format as prompt context string
        
        Returns: formatted prompt string, or "" if nothing found.
        """
        cfg = AppConfig()
        if not cfg.hyper.get("graphrag_enabled", True):
            return ""

        # Step 1: Semantic retrieval
        memories = await self.retrieve_relevant_memories(session_id, query_text)
        if not memories:
            # Even without memory hits, try direct entity matching on query
            memory_texts = []
        else:
            memory_texts = [m["content"] for m in memories]

        # Step 2: Combine text for entity scanning
        combined_text = " ".join([query_text] + memory_texts)

        # Step 3-4: Graph entity matching + expansion
        from services.graph_service import get_graph_service
        graph_svc = get_graph_service()

        min_len = cfg.hyper.get("graphrag_entity_min_len", 2)
        max_hops = cfg.hyper.get("graphrag_max_hops", 1)
        max_assoc = cfg.hyper.get("graphrag_max_associations", 8)

        graphrag_prompt = await graph_svc.build_graphrag_context(
            session_id, combined_text,
            max_hops=max_hops,
            max_results=max_assoc,
            min_label_len=min_len,
        )

        if graphrag_prompt:
            logger.info(f"GraphRAG fused context: {len(graphrag_prompt)} chars, "
                       f"from {len(memories)} memories")

        return graphrag_prompt