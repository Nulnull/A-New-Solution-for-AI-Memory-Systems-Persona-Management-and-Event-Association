"""
Main entry point for the AI Chat Application.
Starts FastAPI server with WebSocket support.

=== v2.0: Embedding Model + Vector Retrieval ===
On startup, the embedding model is loaded and existing memory entries
without embeddings are backfilled.
"""
import logging
from pathlib import Path
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app_config import AppConfig, DATA_DIR

from models.database import init_db, backfill_embeddings
from models import database as db
from models.schemas import Session
from services.model_client import ModelClient
from services.memory_service import MemoryService
from services.topic_manager import TopicManager
from services.embedding_service import get_embedding_service
from services.graph_service import get_graph_service
from api.routes import router as api_router, inject_services
from api.websocket import websocket_endpoint

# ─── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App Setup ───────────────────────────────────────────────────────
app = FastAPI(title="AI Chat App", version="2.1.0")

# Services (singletons)
model_client = ModelClient()
memory_service = MemoryService()
topic_manager = TopicManager(model_client, memory_service)

# Inject into routes
inject_services(memory_service, topic_manager, model_client)

# Register REST routes
app.include_router(api_router)


# ─── WebSocket ───────────────────────────────────────────────────────
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await websocket_endpoint(ws, topic_manager)


# ─── Stickers Directory ─────────────────────────────────────────────
STICKERS_DIR = Path(__file__).parent / "stickers"
STICKERS_DIR.mkdir(exist_ok=True)
app.mount("/static/stickers", StaticFiles(directory=str(STICKERS_DIR)), name="stickers")

# ─── Static Files & SPA ─────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


# ─── Startup ─────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("Initializing database...")
    await init_db()
    await memory_service.init()
    logger.info("Database ready.")

    # Ensure uploads directory exists
    uploads_dir = Path("static/uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Uploads directory: {uploads_dir.resolve()}")

    # ★ Count all supported sticker formats
    from services.model_client import STICKER_EXTENSIONS
    sticker_files = [f for f in STICKERS_DIR.iterdir()
                     if f.is_file() and f.suffix.lower() in STICKER_EXTENSIONS]
    exts_found = set(f.suffix.lower() for f in sticker_files)
    logger.info(
        f"Stickers directory: {STICKERS_DIR.resolve()} "
        f"({len(sticker_files)} stickers, formats: {', '.join(sorted(exts_found)) or 'none'})"
    )

    # ── Load Embedding Model (NEW) ──
    logger.info("Loading embedding model (this may take a moment on first run)...")
    try:
        emb_service = get_embedding_service()
        cfg = AppConfig()
        model_name = cfg.hyper.get("embedding_model_name", "all-MiniLM-L6-v2")
        await emb_service.ensure_loaded(model_name)
        logger.info(f"Embedding model ready: {model_name} (dim={emb_service.dimension})")

        # Backfill embeddings for existing entries that don't have them yet
        logger.info("Checking for memory entries without embeddings...")
        await backfill_embeddings()
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        logger.warning("Vector retrieval will be unavailable. "
                       "Install sentence-transformers: pip install sentence-transformers")

    # ── Session initialization ──
    cfg = AppConfig()

    # ── Initialize Knowledge Graph Service (NEW) ──
    logger.info("Initializing Knowledge Graph service...")
    graph_svc = get_graph_service()
    logger.info(f"Graph data directory: {DATA_DIR / 'graphs'}")

    last_sid = cfg.last_opened_session_id

    if last_sid:
        # Verify the session still exists
        session = await db.get_session_by_id(last_sid)
        if session:
            logger.info(f"Resuming last session: {last_sid} ({session.title})")
            await topic_manager.switch_session(last_sid)
        else:
            logger.warning(f"Last session {last_sid} not found, creating new one")
            last_sid = ""

    if not last_sid:
        # Check if any sessions exist (e.g. from migration)
        sessions = await db.get_sessions()
        if sessions:
            session = sessions[0]  # Most recent
            logger.info(f"Loading most recent session: {session.id} ({session.title})")
            await topic_manager.switch_session(session.id)
        else:
            # Create first session
            session = Session(title="New Chat")
            await db.create_session(session)
            logger.info(f"Created initial session: {session.id}")
            await topic_manager.switch_session(session.id)

    logger.info(f"Data directory: {DATA_DIR}")
    logger.info(f"Active session: {topic_manager.session_id}")

    # ── Dreaming daemon ──
    dreaming_cfg = cfg.hyper.get("dreaming_enabled", True)
    dreaming_idle = cfg.hyper.get("dreaming_idle_threshold", 60)
    logger.info(f"Dreaming: enabled={dreaming_cfg}, idle_threshold={dreaming_idle}s")
    # Dreaming daemon is started inside topic_manager.initialize()
    # which is triggered by the first WebSocket connection

    logger.info("Server started. Open http://localhost:8001 in your browser.")


@app.on_event("shutdown")
async def shutdown():
    """Gracefully stop background services."""
    logger.info("Shutting down...")
    if topic_manager and hasattr(topic_manager, 'dreaming_service'):
        topic_manager.dreaming_service.stop()
    logger.info("Shutdown complete.")


# ─── Run ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)