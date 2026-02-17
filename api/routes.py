"""
REST API routes for configuration, memory management, model testing,
session management, persona management, and image upload.

★ FIXED: Added /api/graph/data endpoint, ensured vis-network format consistency.
"""
import os
import uuid
import json
import logging
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from app_config import AppConfig
from models.schemas import MemoryEntry, StyleMemoryEntry, Session, ChatMessage
from models import database as db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# Will be injected from main.py
memory_service = None
topic_manager = None
model_client = None

# Upload directory (relative to project root)
UPLOAD_DIR = Path(__file__).parent.parent / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_IMAGE_SIZE = 2 * 1024 * 1024  # 2MB


def inject_services(mem_svc, topic_mgr, mdl_client):
    global memory_service, topic_manager, model_client
    memory_service = mem_svc
    topic_manager = topic_mgr
    model_client = mdl_client


def _get_session_id() -> str:
    """Get current active session ID from topic manager."""
    if topic_manager and topic_manager.session_id:
        return topic_manager.session_id
    return ""


# ─── Session Management ─────────────────────────────────────────────

@router.get("/sessions")
async def get_sessions():
    """Get all sessions ordered by last_active_at descending."""
    sessions = await db.get_sessions()
    return {
        "sessions": [s.model_dump() for s in sessions],
        "current_session_id": _get_session_id(),
    }


class CreateSessionBody(BaseModel):
    title: Optional[str] = "New Chat"
    is_group: Optional[bool] = False
    group_config: Optional[str] = "{}"


@router.post("/sessions")
async def create_session(body: CreateSessionBody):
    """Create a new session (regular or group chat)."""
    session = Session(
        title=body.title or ("New Group Chat" if body.is_group else "New Chat"),
        is_group=body.is_group or False,
        group_config=body.group_config or "{}",
    )
    await db.create_session(session)
    logger.info(f"Created new session: {session.id} ({session.title}) [group={session.is_group}]")
    return {"ok": True, "session": session.model_dump()}


@router.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str, limit: int = 500):
    """Get chat history for a session (for UI replay on load/switch)."""
    session = await db.get_session_by_id(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    messages = await db.get_chat_history(session_id, limit=limit)
    return {
        "session": session.model_dump(),
        "messages": [m.model_dump() for m in messages],
    }


class SwitchSessionBody(BaseModel):
    session_id: str


@router.post("/sessions/switch")
async def switch_session(body: SwitchSessionBody):
    """Switch to a different session. Resets TopicManager state."""
    session = await db.get_session_by_id(body.session_id)
    if not session:
        raise HTTPException(404, "Session not found")

    if topic_manager:
        await topic_manager.switch_session(body.session_id)

    return {"ok": True, "session_id": body.session_id}


class RenameSessionBody(BaseModel):
    session_id: str
    title: str


@router.post("/sessions/rename")
async def rename_session(body: RenameSessionBody):
    """Rename a session."""
    await db.update_session(body.session_id, title=body.title)
    return {"ok": True}


class DeleteSessionBody(BaseModel):
    session_id: str


@router.post("/sessions/delete")
async def delete_session_api(body: DeleteSessionBody):
    """Delete a session and all its data."""
    current_id = _get_session_id()
    if body.session_id == current_id:
        raise HTTPException(400, "Cannot delete the currently active session")

    await db.delete_session(body.session_id)
    return {"ok": True}


# ─── Group Chat Management ─────────────────────────────────────────

class GroupConfigBody(BaseModel):
    session_id: str
    group_config: str = "{}"


@router.get("/sessions/{session_id}/group_config")
async def get_group_config(session_id: str):
    """Get group chat configuration for a session."""
    session = await db.get_session_by_id(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return {
        "session_id": session_id,
        "is_group": session.is_group,
        "group_config": session.group_config,
    }


@router.post("/sessions/{session_id}/group_config")
async def update_group_config(session_id: str, body: GroupConfigBody):
    """Update group chat configuration for a session."""
    session = await db.get_session_by_id(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    await db.update_session(session_id, group_config=body.group_config, is_group=1)
    # Reload config in topic manager if this is the active session
    if topic_manager and topic_manager.session_id == session_id:
        await topic_manager.reload_group_config()
    logger.info(f"Group config updated for session {session_id}")
    return {"ok": True}


class CreateGroupBody(BaseModel):
    title: Optional[str] = "New Group Chat"
    agent_sessions: List[Dict[str, str]] = []


@router.post("/sessions/create_group")
async def create_group_session(body: CreateGroupBody):
    """
    ★ v2: Create a group chat session by pulling in existing 1-on-1 sessions as agents.
    body: {
        title: str,
        agent_sessions: [{session_id, id}],   // list of session IDs to pull in
    }
    """
    import json as _json
    title = body.title or "New Group Chat"
    agent_sessions = body.agent_sessions or []

    if len(agent_sessions) < 2:
        raise HTTPException(400, "At least 2 agent sessions required")

    # Load agent info from source sessions
    from services.group_manager import GroupChatService
    agents = []
    for i, agent_ref in enumerate(agent_sessions[:2]):
        sid = agent_ref.get("session_id", "") if isinstance(agent_ref, dict) else getattr(agent_ref, 'session_id', '')
        aid = "A" if i == 0 else "B"
        agent_data = await GroupChatService.load_agent_from_session(sid, aid)
        agents.append(agent_data)

    cfg = AppConfig()
    group_config = _json.dumps({
        "agents": agents,
        "debate_max_rounds": cfg.hyper.get("group_debate_max_rounds", 6),
        "debate_delay": cfg.hyper.get("group_debate_delay", 1.5),
    }, ensure_ascii=False)

    session = Session(
        title=title,
        is_group=True,
        group_config=group_config,
    )
    await db.create_session(session)
    logger.info(f"Created group session: {session.id} ({title}) agents: {[a['name'] for a in agents]}")
    return {"ok": True, "session": session.model_dump(), "agents": agents}


@router.get("/sessions/non_group")
async def get_non_group_sessions():
    """★ NEW: Get all non-group sessions for agent selection in group chat creation."""
    sessions = await db.get_sessions()
    non_group = [s for s in sessions if not s.is_group]
    return {
        "sessions": [s.model_dump() for s in non_group],
    }


# ─── Persona Management ─────────────────────────────────────────────

class PersonaBody(BaseModel):
    persona_prompt: str = ""


@router.get("/sessions/{session_id}/persona")
async def get_persona(session_id: str):
    """Get the persona prompt for a session."""
    session = await db.get_session_by_id(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    persona = await db.get_persona(session_id)
    return {"session_id": session_id, "persona_prompt": persona}


@router.post("/sessions/{session_id}/persona")
async def set_persona(session_id: str, body: PersonaBody):
    """Save/update the persona prompt for a session."""
    session = await db.get_session_by_id(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    await db.set_persona(session_id, body.persona_prompt)
    logger.info(f"Persona updated for session {session_id} ({len(body.persona_prompt)} chars)")
    return {"ok": True, "session_id": session_id}


# ─── Configuration ───────────────────────────────────────────────────

@router.get("/config")
async def get_config():
    return AppConfig().to_dict()


class HyperUpdate(BaseModel):
    input_wait_time: Optional[int] = None
    max_stm_size: Optional[int] = None
    topic_relevancy_threshold: Optional[float] = None
    ltm_importance_threshold: Optional[int] = None
    topic_context_window: Optional[int] = None
    conversation_context_max: Optional[int] = None
    mtm_max_entries: Optional[int] = None
    mtm_merge_threshold: Optional[float] = None
    mtm_initial_heat: Optional[int] = None
    mtm_heat_on_hit: Optional[int] = None
    mtm_decay_amount: Optional[int] = None
    mtm_promote_heat: Optional[int] = None
    mtm_promote_access: Optional[int] = None
    mtm_summary_max_length: Optional[int] = None
    topic_persona_inject_freq: Optional[int] = None   # ★ Persona
    # ★ NEW: Vector / Embedding parameters
    embedding_model_name: Optional[str] = None
    mtm_vector_merge_threshold: Optional[float] = None
    semantic_retrieval_top_k: Optional[int] = None
    semantic_retrieval_threshold: Optional[float] = None
    semantic_retrieval_enabled: Optional[bool] = None
    # ★ Group Chat parameters
    group_debate_max_rounds: Optional[int] = None
    group_debate_delay: Optional[float] = None
    # ★ Dreaming parameters
    dreaming_enabled: Optional[bool] = None
    dreaming_idle_threshold: Optional[int] = None


@router.post("/config/hyper")
async def update_hyper(body: HyperUpdate):
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    AppConfig().update_hyper(**updates)
    return {"ok": True, "hyper": AppConfig().hyper}


@router.post("/config/hyper/reset")
async def reset_hyper():
    AppConfig().reset_hyper()
    return {"ok": True, "hyper": AppConfig().hyper}


class ModelConfigUpdate(BaseModel):
    model_key: str
    model_name: Optional[str] = None
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None


@router.post("/config/model")
async def update_model_config(body: ModelConfigUpdate):
    updates = {k: v for k, v in body.model_dump().items() if v is not None and k != "model_key"}
    AppConfig().update_model(body.model_key, **updates)
    return {"ok": True}


@router.post("/config/model/test")
async def test_model_connection(body: Dict[str, str]):
    model_key = body.get("model_key", "")
    if not model_client:
        raise HTTPException(500, "Service not ready")
    result = await model_client.test_connection(model_key)
    return result


# ─── Stickers API ────────────────────────────────────────────────────

@router.get("/stickers")
async def list_stickers():
    from services.model_client import scan_stickers
    mapping = scan_stickers()
    return {"stickers": mapping}


# ─── Image Upload ────────────────────────────────────────────────────

@router.post("/upload/image")
async def upload_image(file: UploadFile = File(...)):
    if not model_client:
        raise HTTPException(500, "Service not ready")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files are allowed.")

    content = await file.read()
    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(400, f"Image too large. Max {MAX_IMAGE_SIZE // (1024*1024)}MB.")

    ext = file.filename.rsplit(".", 1)[-1].lower() if file.filename and "." in file.filename else "png"
    image_id = uuid.uuid4().hex[:12]
    filename = f"{image_id}.{ext}"
    filepath = UPLOAD_DIR / filename

    with open(filepath, "wb") as f:
        f.write(content)

    logger.info(f"Image uploaded: {filename} ({len(content)} bytes)")

    description = await model_client.describe_image(str(filepath))
    if not description:
        description = "(视觉模型未返回描述，请检查 Vision Model 配置)"

    image_url = f"/static/uploads/{filename}"
    return {
        "image_id": image_id,
        "image_url": image_url,
        "filename": file.filename or filename,
        "description": description,
    }


# ─── Memory Management (session-aware) ───────────────────────────────

@router.get("/memory/stm")
async def get_stm():
    sid = _get_session_id()
    entries = await memory_service.get_stm(sid, include_blocked=True)
    return [e.model_dump() for e in entries]


@router.get("/memory/ltm")
async def get_ltm():
    sid = _get_session_id()
    entries = await memory_service.get_ltm(sid, include_blocked=True)
    return [e.model_dump() for e in entries]


class MemoryUpdate(BaseModel):
    id: str
    content: Optional[str] = None
    importance: Optional[int] = None
    blocked: Optional[bool] = None


@router.post("/memory/update")
async def update_memory(body: MemoryUpdate):
    updates = {k: v for k, v in body.model_dump().items() if v is not None and k != "id"}
    await memory_service.update_memory(body.id, **updates)
    return {"ok": True}


@router.post("/memory/delete")
async def delete_memory(body: Dict[str, str]):
    await memory_service.delete_memory(body["id"])
    return {"ok": True}


@router.post("/memory/promote")
async def promote_memory(body: Dict[str, str]):
    await memory_service.promote_to_ltm(body["id"])
    return {"ok": True}


@router.post("/memory/demote")
async def demote_memory(body: Dict[str, str]):
    await memory_service.demote_to_stm(body["id"])
    return {"ok": True}


@router.post("/memory/block")
async def block_memory(body: Dict[str, Any]):
    await memory_service.toggle_block(body["id"], body.get("blocked", True))
    return {"ok": True}


class NewMemory(BaseModel):
    content: str
    importance: int = 50
    memory_type: str = "stm"


@router.post("/memory/add")
async def add_memory(body: NewMemory):
    sid = _get_session_id()
    entry = MemoryEntry(
        session_id=sid,
        content=body.content,
        importance=body.importance,
        memory_type=body.memory_type,
    )
    if body.memory_type == "ltm":
        await memory_service.add_ltm(entry)
    else:
        await memory_service.add_stm(entry)
    return {"ok": True, "entry": entry.model_dump()}


# ─── Style Memory ────────────────────────────────────────────────────

@router.get("/memory/style")
async def get_style_memories():
    sid = _get_session_id()
    entries = await memory_service.get_style_memories(sid)
    return [e.model_dump() for e in entries]


class StyleUpdate(BaseModel):
    id: str
    text: Optional[str] = None
    weight: Optional[float] = None


@router.post("/memory/style/update")
async def update_style(body: StyleUpdate):
    updates = {k: v for k, v in body.model_dump().items() if v is not None and k != "id"}
    await memory_service.update_style_memory(body.id, **updates)
    return {"ok": True}


@router.post("/memory/style/delete")
async def delete_style(body: Dict[str, str]):
    await memory_service.delete_style_memory(body["id"])
    return {"ok": True}


class NewStyle(BaseModel):
    text: str
    weight: float = 1.0


@router.post("/memory/style/add")
async def add_style(body: NewStyle):
    sid = _get_session_id()
    entry = StyleMemoryEntry(session_id=sid, text=body.text, weight=body.weight)
    await memory_service.add_style_memory(entry)
    return {"ok": True, "entry": entry.model_dump()}


# ─── Mid-Term Memory (MTM) ──────────────────────────────────────────

@router.get("/memory/mtm")
async def get_mtm():
    sid = _get_session_id()
    if not topic_manager:
        return []
    entries = await topic_manager.mtm_service.get_all(sid, include_deleted=False)
    return [e.model_dump() for e in entries]


@router.post("/memory/mtm/delete")
async def delete_mtm(body: Dict[str, str]):
    if not topic_manager:
        raise HTTPException(500, "Service not ready")
    await topic_manager.mtm_service.delete(body["id"])
    return {"ok": True}


@router.post("/memory/mtm/promote")
async def promote_mtm(body: Dict[str, str]):
    if not topic_manager:
        raise HTTPException(500, "Service not ready")
    sid = _get_session_id()
    await topic_manager.mtm_service.force_promote(body["id"], sid)
    return {"ok": True}


class MTMUpdate(BaseModel):
    id: str
    summary: Optional[str] = None
    heat_score: Optional[int] = None
    status: Optional[str] = None


@router.post("/memory/mtm/update")
async def update_mtm(body: MTMUpdate):
    if not topic_manager:
        raise HTTPException(500, "Service not ready")
    updates = {k: v for k, v in body.model_dump().items() if v is not None and k != "id"}
    await topic_manager.mtm_service.update(body.id, **updates)
    return {"ok": True}


# ─── Debug / Prompt Preview ─────────────────────────────────────────

@router.get("/debug/prompt")
async def get_prompt_preview():
    if not topic_manager:
        return {"prompt": "(Not initialized)"}
    text = await topic_manager.get_current_prompt_preview()
    return {"prompt": text}


@router.get("/debug/raw")
async def get_raw_responses():
    if not model_client:
        return {}
    return model_client.last_raw


@router.post("/topic/end")
async def force_end_topic():
    if topic_manager:
        await topic_manager.force_end_topic()
    return {"ok": True}


# ─── Dreaming (Proactive Memory Consolidation) ──────────────────────

@router.get("/dreaming/status")
async def dreaming_status():
    """Get current dreaming daemon status."""
    if not topic_manager:
        raise HTTPException(500, "Service not ready")
    return topic_manager.dreaming_service.get_status()


@router.post("/dreaming/trigger")
async def trigger_dreaming():
    """Manually trigger a dream cycle (debug/testing)."""
    if not topic_manager:
        raise HTTPException(500, "Service not ready")
    ds = topic_manager.dreaming_service
    if ds._is_dreaming:
        return {"ok": False, "message": "Already dreaming"}
    import asyncio
    ds._dream_done_this_idle = False
    asyncio.create_task(ds._run_dream_cycle())
    return {"ok": True, "message": "Dream cycle triggered"}


# ─── Knowledge Graph API ─────────────────────────────────────────────

def _ensure_vis_format(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    ★ SAFETY: Validate and ensure the output strictly matches vis-network format.
    Guarantees:
      - nodes[].id is lowercase string
      - edges[].from matches a node id (lowercase)
      - edges[].to matches a node id (lowercase)
      - All required fields present
    """
    if not data:
        return {"nodes": [], "edges": []}

    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    # Build a set of valid node IDs
    valid_ids = set()
    clean_nodes = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id", "")).lower().strip()
        if not node_id:
            continue
        valid_ids.add(node_id)

        # Ensure required fields
        clean_node = {
            "id": node_id,
            "label": node.get("label", node_id),
            "group": node.get("group", node.get("node_type", "entity")).lower(),
        }
        # Pass through optional vis-network fields
        for key in ("title", "node_type", "color", "font", "size", "borderWidth", "shape"):
            if key in node:
                clean_node[key] = node[key]
        clean_nodes.append(clean_node)

    clean_edges = []
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        from_id = str(edge.get("from", "")).lower().strip()
        to_id = str(edge.get("to", "")).lower().strip()
        if not from_id or not to_id:
            continue
        # ★ CRITICAL: Only include edges whose endpoints exist in the node set
        if from_id not in valid_ids or to_id not in valid_ids:
            logger.warning(f"Dropping edge ({from_id})-->({to_id}): endpoint not in node set")
            continue

        clean_edge = {
            "from": from_id,
            "to": to_id,
            "label": edge.get("label", edge.get("relation", "")),
        }
        # Pass through optional vis-network fields
        for key in ("title", "arrows", "font", "color", "width", "dashes"):
            if key in edge:
                clean_edge[key] = edge[key]
        clean_edges.append(clean_edge)

    return {"nodes": clean_nodes, "edges": clean_edges}


@router.get("/graph/data")
async def get_graph_data(max_nodes: int = 200):
    """
    ★ NEW: Primary endpoint for frontend graph rendering.
    Returns ALL graph data in strict vis-network format:
    {
      "nodes": [{"id": "luna", "label": "Luna", "group": "animal"}, ...],
      "edges": [{"from": "user", "to": "luna", "label": "HAS_PET"}, ...]
    }

    GUARANTEE: edges.from/to always match an existing node.id (all lowercase).
    """
    from services.graph_service import get_graph_service
    sid = _get_session_id()
    if not sid:
        return {"nodes": [], "edges": []}

    graph_svc = get_graph_service()
    raw_data = await graph_svc.get_full_graph(sid, max_nodes=max_nodes)
    return _ensure_vis_format(raw_data)


@router.get("/graph/query")
async def query_graph(center_node: str = "", depth: int = 1, max_nodes: int = 50):
    """
    Get subgraph around a center node. If center_node is empty, returns recent/high-degree nodes.
    Returns vis-network-compatible {nodes: [...], edges: [...]}.

    ★ FIXED: Output is validated through _ensure_vis_format().
    """
    from services.graph_service import get_graph_service
    sid = _get_session_id()
    if not sid:
        return {"nodes": [], "edges": []}

    graph_svc = get_graph_service()
    if center_node:
        raw_data = await graph_svc.get_neighborhood(sid, node_label=center_node, depth=depth, max_nodes=max_nodes)
    else:
        raw_data = await graph_svc.get_recent_graph(sid, max_nodes=max_nodes)
    return _ensure_vis_format(raw_data)


@router.get("/graph/search")
async def search_graph_nodes(keyword: str = "", limit: int = 20):
    """Search nodes by keyword."""
    from services.graph_service import get_graph_service
    sid = _get_session_id()
    if not sid or not keyword:
        return {"results": []}
    graph_svc = get_graph_service()
    results = await graph_svc.search_nodes(sid, keyword, limit=limit)
    return {"results": results}


@router.get("/graph/stats")
async def graph_stats():
    """Get basic graph statistics."""
    from services.graph_service import get_graph_service
    sid = _get_session_id()
    if not sid:
        return {"node_count": 0, "edge_count": 0}
    graph_svc = get_graph_service()
    return await graph_svc.get_stats(sid)


@router.post("/graph/force_update")
async def force_graph_update():
    """
    Manually trigger knowledge graph extraction on recent conversation.
    Useful for debugging.
    """
    if not topic_manager or not model_client:
        raise HTTPException(500, "Service not ready")

    sid = _get_session_id()
    if not sid:
        raise HTTPException(400, "No active session")

    # Gather recent chat messages
    messages = await db.get_chat_history(sid, limit=20)
    user_msgs = [m.content for m in messages if m.role == "user"][-10:]
    ai_msgs = [m.content for m in messages if m.role == "ai"][-10:]

    if not user_msgs:
        return {"ok": True, "triplets_added": 0, "message": "No messages to extract from"}

    triplets = await model_client.extract_triplets(user_msgs, ai_msgs)
    if not triplets:
        return {"ok": True, "triplets_added": 0, "message": "No triplets extracted"}

    from services.graph_service import get_graph_service
    graph_svc = get_graph_service()
    count = await graph_svc.add_triplets_batch(sid, triplets, source_topic_id="manual_extract")
    return {"ok": True, "triplets_added": count, "triplets": triplets}


@router.post("/graph/clear")
async def clear_graph():
    """Clear all graph data for the current session."""
    from services.graph_service import get_graph_service
    sid = _get_session_id()
    if not sid:
        raise HTTPException(400, "No active session")
    graph_svc = get_graph_service()
    await graph_svc.clear_graph(sid)
    return {"ok": True}