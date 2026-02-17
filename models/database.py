"""
SQLite persistence layer for memories, sessions, and chat history.
Uses aiosqlite for async operations.

=== v2.0: Vector Embeddings ===
Added `embedding` BLOB columns to `memories` and `mid_term_memories` tables
for semantic similarity search. Migration fills existing rows on first startup.
"""
import json
import aiosqlite
import logging
from typing import List, Optional
from models.schemas import (
    MemoryEntry, StyleMemoryEntry, MidTermMemoryEntry,
    Session, ChatMessage,
)
from app_config import DB_PATH

logger = logging.getLogger(__name__)

# ─── Default Session ID for migration ────────────────────────────────
DEFAULT_SESSION_ID = "default_migrated"


async def init_db():
    """Create tables if they don't exist, and run migrations."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        # ── Sessions table ──
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Chat',
                created_at TEXT NOT NULL,
                last_active_at TEXT NOT NULL,
                persona_prompt TEXT NOT NULL DEFAULT '',
                is_group INTEGER NOT NULL DEFAULT 0,
                group_config TEXT NOT NULL DEFAULT '{}'
            )
        """)

        # ── Chat messages table (UI history replay) ──
        await db.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                agent_id TEXT NOT NULL DEFAULT 'main',
                content TEXT NOT NULL,
                message_type TEXT DEFAULT 'text',
                meta_data TEXT DEFAULT '{}',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session
            ON chat_messages(session_id, timestamp)
        """)

        # ── Memory tables (with session_id + agent_id + embedding) ──
        await db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT '',
                agent_id TEXT NOT NULL DEFAULT 'main',
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source_topic_id TEXT,
                importance INTEGER DEFAULT 50,
                blocked INTEGER DEFAULT 0,
                memory_type TEXT DEFAULT 'stm',
                embedding BLOB DEFAULT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS style_memories (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT '',
                agent_id TEXT NOT NULL DEFAULT 'main',
                text TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                timestamp TEXT NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS mid_term_memories (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT '',
                agent_id TEXT NOT NULL DEFAULT 'main',
                summary TEXT NOT NULL,
                keywords TEXT NOT NULL DEFAULT '[]',
                heat_score INTEGER DEFAULT 50,
                access_count INTEGER DEFAULT 1,
                last_active_timestamp TEXT NOT NULL,
                status TEXT DEFAULT 'active',
                embedding BLOB DEFAULT NULL
            )
        """)
        await db.commit()

        # ── Run migrations ──
        await _migrate_add_session_id(db)
        await _migrate_add_persona_prompt(db)
        await _migrate_add_embedding_columns(db)
        await _migrate_add_agent_id(db)
        await _migrate_add_group_chat_fields(db)


async def _migrate_add_session_id(db: aiosqlite.Connection):
    """Add session_id column to legacy tables if missing, backfill existing data."""
    cursor = await db.execute("PRAGMA table_info(memories)")
    columns = [row[1] for row in await cursor.fetchall()]

    if "session_id" not in columns:
        logger.info("Migrating: adding session_id to memories table")
        await db.execute("ALTER TABLE memories ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
        await db.execute(f"UPDATE memories SET session_id = ? WHERE session_id = ''", (DEFAULT_SESSION_ID,))

    cursor = await db.execute("PRAGMA table_info(style_memories)")
    columns = [row[1] for row in await cursor.fetchall()]
    if "session_id" not in columns:
        logger.info("Migrating: adding session_id to style_memories table")
        await db.execute("ALTER TABLE style_memories ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
        await db.execute(f"UPDATE style_memories SET session_id = ? WHERE session_id = ''", (DEFAULT_SESSION_ID,))

    cursor = await db.execute("PRAGMA table_info(mid_term_memories)")
    columns = [row[1] for row in await cursor.fetchall()]
    if "session_id" not in columns:
        logger.info("Migrating: adding session_id to mid_term_memories table")
        await db.execute("ALTER TABLE mid_term_memories ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
        await db.execute(f"UPDATE mid_term_memories SET session_id = ? WHERE session_id = ''", (DEFAULT_SESSION_ID,))

    # Create the default migration session if any data was migrated
    cursor = await db.execute("SELECT COUNT(*) FROM memories WHERE session_id = ?", (DEFAULT_SESSION_ID,))
    row = await cursor.fetchone()
    has_migrated_data = row and row[0] > 0

    if has_migrated_data:
        cursor = await db.execute("SELECT id FROM sessions WHERE id = ?", (DEFAULT_SESSION_ID,))
        if not await cursor.fetchone():
            from datetime import datetime
            now = datetime.now().isoformat()
            await db.execute(
                "INSERT INTO sessions (id, title, created_at, last_active_at) VALUES (?, ?, ?, ?)",
                (DEFAULT_SESSION_ID, "Migrated Chat", now, now),
            )
            logger.info(f"Created migration session: {DEFAULT_SESSION_ID}")

    await db.commit()


async def _migrate_add_persona_prompt(db: aiosqlite.Connection):
    """Add persona_prompt column to sessions table if missing."""
    cursor = await db.execute("PRAGMA table_info(sessions)")
    columns = [row[1] for row in await cursor.fetchall()]

    if "persona_prompt" not in columns:
        logger.info("Migrating: adding persona_prompt to sessions table")
        await db.execute("ALTER TABLE sessions ADD COLUMN persona_prompt TEXT NOT NULL DEFAULT ''")
        await db.commit()


async def _migrate_add_embedding_columns(db: aiosqlite.Connection):
    """Add embedding BLOB columns to memories and mid_term_memories if missing."""
    cursor = await db.execute("PRAGMA table_info(memories)")
    columns = [row[1] for row in await cursor.fetchall()]
    if "embedding" not in columns:
        logger.info("Migrating: adding embedding column to memories table")
        await db.execute("ALTER TABLE memories ADD COLUMN embedding BLOB DEFAULT NULL")
        await db.commit()

    cursor = await db.execute("PRAGMA table_info(mid_term_memories)")
    columns = [row[1] for row in await cursor.fetchall()]
    if "embedding" not in columns:
        logger.info("Migrating: adding embedding column to mid_term_memories table")
        await db.execute("ALTER TABLE mid_term_memories ADD COLUMN embedding BLOB DEFAULT NULL")
        await db.commit()


async def _migrate_add_agent_id(db: aiosqlite.Connection):
    """Add agent_id column to memory tables and chat_messages if missing."""
    tables_to_migrate = [
        ("memories", "agent_id", "TEXT NOT NULL DEFAULT 'main'"),
        ("style_memories", "agent_id", "TEXT NOT NULL DEFAULT 'main'"),
        ("mid_term_memories", "agent_id", "TEXT NOT NULL DEFAULT 'main'"),
        ("chat_messages", "agent_id", "TEXT NOT NULL DEFAULT 'main'"),
    ]
    for table, col, col_def in tables_to_migrate:
        cursor = await db.execute(f"PRAGMA table_info({table})")
        columns = [row[1] for row in await cursor.fetchall()]
        if col not in columns:
            logger.info(f"Migrating: adding {col} to {table} table")
            await db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
    await db.commit()


async def _migrate_add_group_chat_fields(db: aiosqlite.Connection):
    """Add is_group and group_config columns to sessions table if missing."""
    cursor = await db.execute("PRAGMA table_info(sessions)")
    columns = [row[1] for row in await cursor.fetchall()]

    if "is_group" not in columns:
        logger.info("Migrating: adding is_group to sessions table")
        await db.execute("ALTER TABLE sessions ADD COLUMN is_group INTEGER NOT NULL DEFAULT 0")

    if "group_config" not in columns:
        logger.info("Migrating: adding group_config to sessions table")
        await db.execute("ALTER TABLE sessions ADD COLUMN group_config TEXT NOT NULL DEFAULT '{}'")

    await db.commit()


# ─── Embedding Backfill (called from startup) ────────────────────────

async def backfill_embeddings():
    """
    Find all memory and MTM rows with NULL embedding, generate vectors,
    and store them. Called once at startup after the embedding model is loaded.
    """
    from services.embedding_service import get_embedding_service
    emb = get_embedding_service()
    if not emb.is_loaded:
        logger.warning("Embedding model not loaded, skipping backfill")
        return

    filled = 0

    # ── Memories ──
    async with aiosqlite.connect(str(DB_PATH)) as db:
        rows = await db.execute_fetchall(
            "SELECT id, content FROM memories WHERE embedding IS NULL AND content != ''"
        )
        if rows:
            ids = [r[0] for r in rows]
            texts = [r[1] for r in rows]
            vectors = await emb.encode(texts)
            for i, entry_id in enumerate(ids):
                blob = emb.to_bytes(vectors[i])
                await db.execute("UPDATE memories SET embedding = ? WHERE id = ?", (blob, entry_id))
            await db.commit()
            filled += len(ids)
            logger.info(f"Backfilled embeddings for {len(ids)} memory entries")

    # ── Mid-Term Memories ──
    async with aiosqlite.connect(str(DB_PATH)) as db:
        rows = await db.execute_fetchall(
            "SELECT id, summary FROM mid_term_memories WHERE embedding IS NULL AND summary != ''"
        )
        if rows:
            ids = [r[0] for r in rows]
            texts = [r[1] for r in rows]
            vectors = await emb.encode(texts)
            for i, entry_id in enumerate(ids):
                blob = emb.to_bytes(vectors[i])
                await db.execute("UPDATE mid_term_memories SET embedding = ? WHERE id = ?", (blob, entry_id))
            await db.commit()
            filled += len(ids)
            logger.info(f"Backfilled embeddings for {len(ids)} MTM entries")

    if filled == 0:
        logger.info("Embedding backfill: all entries already have vectors")
    else:
        logger.info(f"Embedding backfill complete: {filled} total entries updated")


# ─── Session CRUD ─────────────────────────────────────────────────────

async def create_session(session: Session):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "INSERT INTO sessions (id, title, created_at, last_active_at, persona_prompt, is_group, group_config) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session.id, session.title, session.created_at, session.last_active_at,
             session.persona_prompt, int(session.is_group), session.group_config),
        )
        await db.commit()


async def get_sessions() -> List[Session]:
    """Get all sessions ordered by last_active_at descending."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute("SELECT * FROM sessions ORDER BY last_active_at DESC")
        result = []
        async for row in rows:
            keys = row.keys()
            result.append(Session(
                id=row["id"], title=row["title"],
                created_at=row["created_at"], last_active_at=row["last_active_at"],
                persona_prompt=row["persona_prompt"] if "persona_prompt" in keys else "",
                is_group=bool(row["is_group"]) if "is_group" in keys else False,
                group_config=row["group_config"] if "group_config" in keys else "{}",
            ))
        return result


async def get_session_by_id(session_id: str) -> Optional[Session]:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
        row = await cur.fetchone()
        if row:
            keys = row.keys()
            return Session(
                id=row["id"], title=row["title"],
                created_at=row["created_at"], last_active_at=row["last_active_at"],
                persona_prompt=row["persona_prompt"] if "persona_prompt" in keys else "",
                is_group=bool(row["is_group"]) if "is_group" in keys else False,
                group_config=row["group_config"] if "group_config" in keys else "{}",
            )
        return None


async def update_session(session_id: str, **kwargs):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        sets = []
        vals = []
        for k, v in kwargs.items():
            sets.append(f"{k} = ?")
            vals.append(v)
        vals.append(session_id)
        await db.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE id = ?", vals)
        await db.commit()


async def delete_session(session_id: str):
    """Delete a session and all its associated data."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM style_memories WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM mid_term_memories WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        await db.commit()

    # ★ NEW: Also delete the knowledge graph file for this session
    try:
        from services.graph_service import get_graph_service
        graph_svc = get_graph_service()
        await graph_svc.delete_session_graph(session_id)
    except Exception as e:
        logger.warning(f"Failed to delete graph for session {session_id}: {e}")


async def touch_session(session_id: str):
    """Update last_active_at to now."""
    from datetime import datetime
    now = datetime.now().isoformat()
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "UPDATE sessions SET last_active_at = ? WHERE id = ?", (now, session_id)
        )
        await db.commit()


# ─── Persona CRUD ─────────────────────────────────────────────────────

async def get_persona(session_id: str) -> str:
    """Get persona_prompt for a session."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        cur = await db.execute("SELECT persona_prompt FROM sessions WHERE id = ?", (session_id,))
        row = await cur.fetchone()
        return row[0] if row else ""


async def set_persona(session_id: str, persona_prompt: str):
    """Set persona_prompt for a session."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "UPDATE sessions SET persona_prompt = ? WHERE id = ?",
            (persona_prompt, session_id),
        )
        await db.commit()


# ─── Chat Messages CRUD ───────────────────────────────────────────────

async def save_chat_message(msg: ChatMessage):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "INSERT OR REPLACE INTO chat_messages "
            "(id, session_id, role, agent_id, content, message_type, meta_data, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (msg.id, msg.session_id, msg.role, msg.agent_id, msg.content,
             msg.message_type, msg.meta_data, msg.timestamp),
        )
        await db.commit()


async def get_chat_history(session_id: str, limit: int = 500) -> List[ChatMessage]:
    """Get chat messages for a session, oldest first, limited."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY timestamp ASC LIMIT ?",
            (session_id, limit),
        )
        result = []
        async for row in rows:
            keys = row.keys()
            result.append(ChatMessage(
                id=row["id"], session_id=row["session_id"], role=row["role"],
                agent_id=row["agent_id"] if "agent_id" in keys else "main",
                content=row["content"], message_type=row["message_type"],
                meta_data=row["meta_data"], timestamp=row["timestamp"],
            ))
        return result


# ─── Memory CRUD (session-aware, with embedding) ────────────────────

async def save_memory(entry: MemoryEntry, embedding_blob: bytes = None):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "INSERT OR REPLACE INTO memories "
            "(id, session_id, content, timestamp, source_topic_id, importance, blocked, memory_type, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (entry.id, entry.session_id, entry.content, entry.timestamp,
             entry.source_topic_id, entry.importance, int(entry.blocked), entry.memory_type,
             embedding_blob),
        )
        await db.commit()


async def get_memories(session_id: str, memory_type: str = "stm", include_blocked: bool = False) -> List[MemoryEntry]:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        query = "SELECT * FROM memories WHERE session_id = ? AND memory_type = ?"
        params: list = [session_id, memory_type]
        if not include_blocked:
            query += " AND blocked = 0"
        query += " ORDER BY timestamp DESC"
        rows = await db.execute(query, params)
        result = []
        async for row in rows:
            result.append(MemoryEntry(
                id=row["id"], session_id=row["session_id"],
                content=row["content"], timestamp=row["timestamp"],
                source_topic_id=row["source_topic_id"], importance=row["importance"],
                blocked=bool(row["blocked"]), memory_type=row["memory_type"],
            ))
        return result


async def get_all_memories(session_id: str, include_blocked: bool = True) -> List[MemoryEntry]:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        query = "SELECT * FROM memories WHERE session_id = ?"
        params = [session_id]
        if not include_blocked:
            query += " AND blocked = 0"
        query += " ORDER BY timestamp DESC"
        rows = await db.execute(query, params)
        result = []
        async for row in rows:
            result.append(MemoryEntry(
                id=row["id"], session_id=row["session_id"],
                content=row["content"], timestamp=row["timestamp"],
                source_topic_id=row["source_topic_id"], importance=row["importance"],
                blocked=bool(row["blocked"]), memory_type=row["memory_type"],
            ))
        return result


async def get_memories_with_embeddings(
    session_id: str,
    memory_type: str = None,
    include_blocked: bool = False,
) -> List[dict]:
    """
    Fetch memory entries WITH their embedding blobs for vector search.
    Returns list of dicts with keys: id, content, importance, memory_type, embedding (bytes|None).
    """
    async with aiosqlite.connect(str(DB_PATH)) as db:
        query = "SELECT id, content, importance, memory_type, blocked, embedding FROM memories WHERE session_id = ?"
        params: list = [session_id]
        if memory_type:
            query += " AND memory_type = ?"
            params.append(memory_type)
        if not include_blocked:
            query += " AND blocked = 0"
        rows = await db.execute_fetchall(query, params)
        return [
            {
                "id": r[0], "content": r[1], "importance": r[2],
                "memory_type": r[3], "blocked": bool(r[4]), "embedding": r[5],
            }
            for r in rows
        ]


async def update_memory(entry_id: str, **kwargs):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        sets = []
        vals = []
        for k, v in kwargs.items():
            if k == "blocked":
                v = int(v)
            sets.append(f"{k} = ?")
            vals.append(v)
        vals.append(entry_id)
        await db.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", vals)
        await db.commit()


async def update_memory_embedding(entry_id: str, embedding_blob: bytes):
    """Update only the embedding for a memory entry."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("UPDATE memories SET embedding = ? WHERE id = ?", (embedding_blob, entry_id))
        await db.commit()


async def update_memory_content(entry_id: str, content: str):
    """Update the content text of a memory entry (used by Dreaming merge)."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("UPDATE memories SET content = ? WHERE id = ?", (content, entry_id))
        await db.commit()


async def delete_memory(entry_id: str):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("DELETE FROM memories WHERE id = ?", (entry_id,))
        await db.commit()


async def count_stm(session_id: str) -> int:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        cur = await db.execute(
            "SELECT COUNT(*) FROM memories WHERE memory_type = 'stm' AND session_id = ?",
            (session_id,),
        )
        row = await cur.fetchone()
        return row[0] if row else 0


async def evict_oldest_stm(session_id: str, max_size: int):
    """Remove oldest STM entries exceeding max_size (FIFO) for a specific session."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("""
            DELETE FROM memories WHERE id IN (
                SELECT id FROM memories WHERE memory_type = 'stm' AND session_id = ?
                ORDER BY timestamp ASC
                LIMIT MAX(0, (SELECT COUNT(*) FROM memories WHERE memory_type = 'stm' AND session_id = ?) - ?)
            )
        """, (session_id, session_id, max_size))
        await db.commit()


# ─── Style Memory CRUD (session-aware) ───────────────────────────────

async def save_style_memory(entry: StyleMemoryEntry):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "INSERT OR REPLACE INTO style_memories (id, session_id, text, weight, timestamp) VALUES (?, ?, ?, ?, ?)",
            (entry.id, entry.session_id, entry.text, entry.weight, entry.timestamp),
        )
        await db.commit()


async def get_style_memories(session_id: str) -> List[StyleMemoryEntry]:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute(
            "SELECT * FROM style_memories WHERE session_id = ? ORDER BY weight DESC, timestamp DESC",
            (session_id,),
        )
        result = []
        async for row in rows:
            result.append(StyleMemoryEntry(
                id=row["id"], session_id=row["session_id"],
                text=row["text"], weight=row["weight"], timestamp=row["timestamp"],
            ))
        return result


async def update_style_memory(entry_id: str, **kwargs):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        sets = []
        vals = []
        for k, v in kwargs.items():
            sets.append(f"{k} = ?")
            vals.append(v)
        vals.append(entry_id)
        await db.execute(f"UPDATE style_memories SET {', '.join(sets)} WHERE id = ?", vals)
        await db.commit()


async def delete_style_memory(entry_id: str):
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("DELETE FROM style_memories WHERE id = ?", (entry_id,))
        await db.commit()


# ─── Mid-Term Memory (MTM) CRUD (session-aware, with embedding) ─────

async def save_mtm(entry: MidTermMemoryEntry, embedding_blob: bytes = None):
    """Insert or replace a mid-term memory entry, optionally with embedding."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "INSERT OR REPLACE INTO mid_term_memories "
            "(id, session_id, summary, keywords, heat_score, access_count, "
            "last_active_timestamp, status, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.id,
                entry.session_id,
                entry.summary,
                json.dumps(entry.keywords, ensure_ascii=False),
                entry.heat_score,
                entry.access_count,
                entry.last_active_timestamp,
                entry.status,
                embedding_blob,
            ),
        )
        await db.commit()


async def get_active_mtm(session_id: str) -> List[MidTermMemoryEntry]:
    """Get all active MTM entries for a session, ordered by heat_score descending."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        rows = await db.execute(
            "SELECT * FROM mid_term_memories WHERE session_id = ? AND status = 'active' ORDER BY heat_score DESC",
            (session_id,),
        )
        result = []
        async for row in rows:
            result.append(_row_to_mtm(row))
        return result


async def get_active_mtm_with_embeddings(session_id: str) -> List[dict]:
    """
    Fetch active MTM entries WITH their embedding blobs for vector search.
    Returns list of dicts: {id, summary, keywords, heat_score, access_count, embedding, ...}
    """
    async with aiosqlite.connect(str(DB_PATH)) as db:
        rows = await db.execute_fetchall(
            "SELECT id, session_id, summary, keywords, heat_score, access_count, "
            "last_active_timestamp, status, embedding "
            "FROM mid_term_memories WHERE session_id = ? AND status = 'active' "
            "ORDER BY heat_score DESC",
            (session_id,),
        )
        result = []
        for r in rows:
            keywords_raw = r[3]
            try:
                keywords = json.loads(keywords_raw) if keywords_raw else []
            except (json.JSONDecodeError, TypeError):
                keywords = []
            result.append({
                "id": r[0], "session_id": r[1], "summary": r[2],
                "keywords": keywords, "heat_score": r[4], "access_count": r[5],
                "last_active_timestamp": r[6], "status": r[7], "embedding": r[8],
            })
        return result


async def get_all_mtm(session_id: str, include_deleted: bool = False) -> List[MidTermMemoryEntry]:
    """Get all MTM entries for a session, optionally including deleted ones."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        if include_deleted:
            rows = await db.execute(
                "SELECT * FROM mid_term_memories WHERE session_id = ? ORDER BY heat_score DESC",
                (session_id,),
            )
        else:
            rows = await db.execute(
                "SELECT * FROM mid_term_memories WHERE session_id = ? AND status != 'deleted' ORDER BY heat_score DESC",
                (session_id,),
            )
        result = []
        async for row in rows:
            result.append(_row_to_mtm(row))
        return result


async def get_mtm_by_id(entry_id: str) -> Optional[MidTermMemoryEntry]:
    async with aiosqlite.connect(str(DB_PATH)) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM mid_term_memories WHERE id = ?", (entry_id,))
        row = await cur.fetchone()
        if row:
            return _row_to_mtm(row)
        return None


async def update_mtm(entry_id: str, **kwargs):
    """Update specific fields of an MTM entry."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        sets = []
        vals = []
        for k, v in kwargs.items():
            if k == "keywords":
                v = json.dumps(v, ensure_ascii=False)
            sets.append(f"{k} = ?")
            vals.append(v)
        vals.append(entry_id)
        await db.execute(f"UPDATE mid_term_memories SET {', '.join(sets)} WHERE id = ?", vals)
        await db.commit()


async def update_mtm_embedding(entry_id: str, embedding_blob: bytes):
    """Update only the embedding for an MTM entry."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "UPDATE mid_term_memories SET embedding = ? WHERE id = ?", (embedding_blob, entry_id)
        )
        await db.commit()


async def delete_mtm(entry_id: str):
    """Hard-delete an MTM entry."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute("DELETE FROM mid_term_memories WHERE id = ?", (entry_id,))
        await db.commit()


async def decay_all_mtm(session_id: str, decay_amount: int = 5):
    """Decay heat_score of all active MTM entries for a session and mark dead ones as deleted."""
    async with aiosqlite.connect(str(DB_PATH)) as db:
        await db.execute(
            "UPDATE mid_term_memories SET heat_score = MAX(0, heat_score - ?) WHERE status = 'active' AND session_id = ?",
            (decay_amount, session_id),
        )
        await db.execute(
            "UPDATE mid_term_memories SET status = 'deleted' WHERE status = 'active' AND heat_score <= 0 AND session_id = ?",
            (session_id,),
        )
        await db.commit()


def _row_to_mtm(row) -> MidTermMemoryEntry:
    """Convert a database row to MidTermMemoryEntry."""
    keywords_raw = row["keywords"]
    try:
        keywords = json.loads(keywords_raw) if keywords_raw else []
    except (json.JSONDecodeError, TypeError):
        keywords = []
    return MidTermMemoryEntry(
        id=row["id"],
        session_id=row["session_id"] if "session_id" in row.keys() else "",
        summary=row["summary"],
        keywords=keywords,
        heat_score=row["heat_score"],
        access_count=row["access_count"],
        last_active_timestamp=row["last_active_timestamp"],
        status=row["status"],
    )