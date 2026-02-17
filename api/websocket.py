"""
WebSocket handler for real-time bidirectional communication.
Handles user input and broadcasts events to all connected clients.
"""
import json
import logging
import asyncio
from typing import Set, Dict, Any
from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages WebSocket connections and broadcasts."""

    def __init__(self):
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.add(ws)
        logger.info(f"Client connected. Total: {len(self.active)}")

    def disconnect(self, ws: WebSocket):
        self.active.discard(ws)
        logger.info(f"Client disconnected. Total: {len(self.active)}")

    async def broadcast(self, data: Dict[str, Any]):
        """Send event to all connected clients."""
        payload = json.dumps(data, ensure_ascii=False)
        dead = set()
        for ws in self.active:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self.active.discard(ws)


manager = ConnectionManager()


async def websocket_endpoint(ws: WebSocket, topic_manager):
    """
    Main WebSocket loop.
    Receives user messages and dispatches to topic manager.
    """
    await manager.connect(ws)

    # Set broadcast function on topic manager
    topic_manager.set_broadcast(manager.broadcast)

    # Send initialization status
    if topic_manager.is_initialized:
        await ws.send_text(json.dumps({
            "event": "initialized",
            "persona_loaded": True,
            "session_id": topic_manager.session_id,
        }))
    else:
        asyncio.create_task(topic_manager.initialize())

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            action = msg.get("action", "")

            if action == "send_message":
                text = msg.get("text", "").strip()
                quoted_id = msg.get("quoted_ai_segment_id")
                quoted_text = msg.get("quoted_ai_text")
                image_description = msg.get("image_description")
                image_url = msg.get("image_url")
                if text:
                    asyncio.create_task(
                        topic_manager.handle_user_input(
                            text, quoted_id, quoted_text,
                            image_description=image_description,
                            image_url=image_url,
                        )
                    )

            elif action == "end_topic":
                asyncio.create_task(topic_manager.force_end_topic())

            elif action == "typing_start":
                topic_manager.pause_timer()
                # ★ Dreaming: record user activity
                if hasattr(topic_manager, 'dreaming_service'):
                    topic_manager.dreaming_service.record_user_activity()
                # Also signal interrupt for ongoing debates
                if hasattr(topic_manager, 'group_service') and topic_manager.group_service.is_debating:
                    topic_manager.group_service.interrupt_debate()

            elif action == "typing_stop":
                topic_manager.resume_timer()
                # ★ Dreaming: record user activity
                if hasattr(topic_manager, 'dreaming_service'):
                    topic_manager.dreaming_service.record_user_activity()

            elif action == "typing":
                # ★ Dreaming: record user activity on any typing event
                if hasattr(topic_manager, 'dreaming_service'):
                    topic_manager.dreaming_service.record_user_activity()

            # ★ GROUP CHAT: Explicit interrupt from user
            elif action == "interrupt_debate":
                if hasattr(topic_manager, 'group_service'):
                    topic_manager.group_service.interrupt_debate()
                    logger.info("Debate interrupted by user action")

            # ★ NEW: Persona initialization (silent warmup)
            elif action == "init_persona":
                asyncio.create_task(topic_manager.handle_init_persona())

    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(ws)