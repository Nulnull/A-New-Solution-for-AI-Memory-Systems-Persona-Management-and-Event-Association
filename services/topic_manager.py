"""
Topic Manager: the core state machine orchestrating input collection,
timer with pause-on-typing, topic relevance via judge model, and memory processing.

States:
  IDLE        → waiting for first input
  COLLECTING  → receiving user messages, timer running
  PROCESSING  → timer expired, generating reply
  GENERATING  → calling main reply model

=== v1.3: Multi-Session Support ===

All operations are now session-aware. TopicManager tracks a current session_id
and isolates all memory/history operations per session.

=== v1.4: Persona System ===

Supports per-session persona prompts with:
- Silent initialization via WebSocket
- Periodic injection based on topic_persona_inject_freq
"""
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Callable, Awaitable, Dict, Any

from models.schemas import (
    UserMessage, Topic, AIReply, AISegment,
    TopicRelevanceResult, ChatMessage, new_id,
)
from services.model_client import ModelClient, scan_stickers
from services.memory_service import MemoryService, MidTermMemoryService
from services.graph_service import get_graph_service
from services.group_manager import GroupChatService
from services.dreaming_service import DreamingService
from models import database as db
from app_config import AppConfig

logger = logging.getLogger(__name__)

# State constants
STATE_IDLE = "idle"
STATE_COLLECTING = "collecting"
STATE_PROCESSING = "processing"
STATE_GENERATING = "generating"


class TopicManager:
    """
    Manages the lifecycle of topics, input timers, and reply generation.
    Communicates state changes via a broadcast callback (WebSocket push).
    Session-aware: all operations scoped to self._session_id.
    """

    def __init__(self, model_client: ModelClient, memory_service: MemoryService):
        self.model_client = model_client
        self.memory_service = memory_service
        self.mtm_service = MidTermMemoryService(memory_service)
        self.group_service = GroupChatService(model_client, memory_service)
        self.dreaming_service = DreamingService(model_client, memory_service)
        self.state: str = STATE_IDLE
        self.current_topic: Optional[Topic] = None
        self.all_topics: List[Topic] = []
        self._timer_task: Optional[asyncio.Task] = None
        self._generation_task: Optional[asyncio.Task] = None
        self._broadcast: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
        self._timer_start: float = 0
        self._initialized: bool = False

        # ── Timer pause state ──
        self._timer_paused: bool = False
        self._paused_remaining: float = 0

        # ── Background relevance check ──
        self._relevance_task: Optional[asyncio.Task] = None
        self._processing_lock = asyncio.Lock()

        # ── Continuous Conversation State ──
        self._global_msg_index: int = 0
        self._conversation_history: List[Dict[str, str]] = []
        self._pending_messages: List[UserMessage] = []
        self._session_started: bool = False

        # ── Session State ──
        self._session_id: str = ""

        # ── Persona System ──
        self._total_topic_count: int = 0   # cumulative topic count for this session
        self._cached_persona: str = ""     # cached persona text for current session

        # ── Group Chat State ──
        self._is_group_session: bool = False
        self._group_config: Dict[str, Any] = {}
        self._cached_session = None        # cached Session object

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def is_group_session(self) -> bool:
        return self._is_group_session

    @property
    def group_config(self) -> Dict[str, Any]:
        return self._group_config

    async def reload_group_config(self):
        """Reload group config from DB (called after frontend updates)."""
        session_obj = await db.get_session_by_id(self._session_id)
        if session_obj and session_obj.is_group:
            self._is_group_session = True
            self._group_config = GroupChatService.parse_group_config(session_obj)
        else:
            self._is_group_session = False
            self._group_config = {}

    def set_broadcast(self, fn: Callable[[Dict[str, Any]], Awaitable[None]]):
        self._broadcast = fn
        self.group_service.set_broadcast(fn)
        self.dreaming_service.set_broadcast(fn)

    async def _emit(self, event: str, data: Dict[str, Any] = None):
        if self._broadcast:
            await self._broadcast({"event": event, **(data or {})})

    # ─── Session Management ──────────────────────────────────────────

    async def switch_session(self, session_id: str):
        """
        Switch to a different session. Completely resets in-memory state.
        Any pending work in the current session is discarded.
        """
        logger.info(f"Switching session: {self._session_id} → {session_id}")

        # Cancel any running tasks
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
        if self._generation_task and not self._generation_task.done():
            self._generation_task.cancel()
        if self._relevance_task and not self._relevance_task.done():
            self._relevance_task.cancel()

        # Reset all in-memory state
        self.state = STATE_IDLE
        self.current_topic = None
        self.all_topics = []
        self._timer_task = None
        self._generation_task = None
        self._relevance_task = None
        self._timer_start = 0
        self._timer_paused = False
        self._paused_remaining = 0
        self._global_msg_index = 0
        self._conversation_history = []
        self._pending_messages = []
        self._session_started = False

        # ★ Reset persona state
        self._total_topic_count = 0
        self._cached_persona = ""

        # ★ Reset group chat state
        self._is_group_session = False
        self._group_config = {}
        self._cached_session = None
        if self.group_service.is_debating:
            self.group_service.interrupt_debate()

        # Set new session
        self._session_id = session_id

        # ★ Dreaming: update session context
        self.dreaming_service.set_session(session_id)
        self.dreaming_service.record_user_activity()

        # Rebuild conversation history from chat_messages for context
        await self._rebuild_conversation_history()

        # ★ Load cached persona
        self._cached_persona = await db.get_persona(session_id)

        # ★ Load group chat config
        session_obj = await db.get_session_by_id(session_id)
        self._cached_session = session_obj
        if session_obj and session_obj.is_group:
            self._is_group_session = True
            self._group_config = GroupChatService.parse_group_config(session_obj)
            logger.info(f"Group chat session loaded: A={self._group_config['agent_a']['name']}, B={self._group_config['agent_b']['name']}")
        else:
            self._is_group_session = False
            self._group_config = {}

        # Persist last opened session
        cfg = AppConfig()
        cfg.set_last_session(session_id)

        # Touch the session
        await db.touch_session(session_id)

        logger.info(f"Session switched to {session_id}, history rebuilt ({len(self._conversation_history)} turns)")

    async def _rebuild_conversation_history(self):
        """Rebuild conversation_history from persisted chat_messages for the current session."""
        messages = await db.get_chat_history(self._session_id, limit=500)
        cfg = AppConfig()
        max_turns = cfg.hyper.get("conversation_context_max", 20)

        history: List[Dict[str, str]] = []
        for msg in messages:
            if msg.role == "user":
                history.append({"role": "user", "content": msg.content})
            elif msg.role == "ai":
                history.append({"role": "assistant", "content": msg.content})

        # Keep only the most recent N turns
        if len(history) > max_turns:
            history = history[-max_turns:]

        self._conversation_history = history

        # Also update global msg index
        user_msgs = [m for m in messages if m.role == "user"]
        self._global_msg_index = len(user_msgs)

    # ─── Initialization ──────────────────────────────────────────────

    async def initialize(self):
        await self._emit("status", {"text": "Initializing persona..."})
        if self._session_id:
            persona = await self.memory_service.build_persona_prompt(self._session_id)
        else:
            persona = ""
        if persona:
            logger.info(f"Persona loaded: {len(persona)} chars")
        self._initialized = True

        # ★ Start dreaming daemon
        self.dreaming_service.set_session(self._session_id)
        self.dreaming_service.start()

        await self._emit("status", {"text": "Ready"})
        await self._emit("initialized", {"persona_loaded": bool(persona)})

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    # ─── Persona System ──────────────────────────────────────────────

    async def handle_init_persona(self):
        """
        Handle the init_persona WebSocket action.
        Reads the session's persona_prompt, optionally sends it to the model
        for silent warmup, then emits persona_ready.
        This message is NOT stored in chat_messages and NOT rendered in the UI.
        """
        sid = self._session_id
        if not sid:
            await self._emit("persona_ready", {"status": "no_session"})
            return

        # Read latest persona from DB
        persona_text = await db.get_persona(sid)
        self._cached_persona = persona_text

        if not persona_text.strip():
            logger.info(f"Persona init: empty persona for session {sid}, skipping warmup")
            await self._emit("persona_ready", {"status": "empty"})
            return

        logger.info(f"Persona init: warming up persona for session {sid} ({len(persona_text)} chars)")
        await self._emit("status", {"text": "Initializing persona..."})

        # Silent warmup: send persona to the reply model for acknowledgement
        # This primes the model but does NOT persist anything
        try:
            warmup_messages = [
                {"role": "system", "content": f"【人设预热】以下是你需要扮演的角色设定：\n{persona_text}\n\n请简短回复\"OK\"表示你已理解。"},
                {"role": "user", "content": "请确认你已理解以上人设。"},
            ]
            result = await self.model_client._call_api("reply_model", warmup_messages, temperature=0.1)
            if result:
                logger.info(f"Persona warmup response: {result[:100]}")
            else:
                logger.warning("Persona warmup: empty response (model may not be configured)")
        except Exception as e:
            logger.error(f"Persona warmup failed: {e}")

        await self._emit("status", {"text": "Ready"})
        await self._emit("persona_ready", {"status": "ok", "persona_length": len(persona_text)})
        logger.info(f"Persona init complete for session {sid}")

    def _should_inject_persona(self) -> bool:
        """
        Determine whether persona should be force-injected based on topic count.
        Returns True if persona exists and current_topic_count % inject_freq == 0.
        """
        if not self._cached_persona.strip():
            return False
        cfg = AppConfig()
        freq = cfg.hyper.get("topic_persona_inject_freq", 15)
        if freq <= 0:
            return False
        return self._total_topic_count % freq == 0

    # ─── Chat Message Persistence ────────────────────────────────────

    async def _persist_user_message(self, msg: UserMessage):
        """Save a user message to the chat_messages table for history replay."""
        if not self._session_id:
            return
        meta = {}
        if msg.quoted_ai_text:
            meta["quoted_ai_text"] = msg.quoted_ai_text
            meta["quoted_ai_segment_id"] = msg.quoted_ai_segment_id
        if msg.image_url:
            meta["image_url"] = msg.image_url

        chat_msg = ChatMessage(
            id=msg.id,
            session_id=self._session_id,
            role="user",
            content=msg.text,
            message_type="image" if msg.is_hidden else "text",
            meta_data=json.dumps(meta, ensure_ascii=False),
            timestamp=msg.timestamp,
        )
        await db.save_chat_message(chat_msg)
        await db.touch_session(self._session_id)

    async def _persist_ai_reply(self, reply: AIReply, agent_id: str = "main"):
        """Save AI reply segments to the chat_messages table for history replay."""
        if not self._session_id:
            return
        for seg in reply.segments:
            meta = {}
            if seg.quotes:
                meta["quotes"] = [q.model_dump() for q in seg.quotes]

            chat_msg = ChatMessage(
                id=seg.id,
                session_id=self._session_id,
                role="ai",
                agent_id=agent_id,
                content=seg.text,
                message_type="text",
                meta_data=json.dumps(meta, ensure_ascii=False),
            )
            await db.save_chat_message(chat_msg)
        await db.touch_session(self._session_id)

    # ─── Group Chat Processing ───────────────────────────────────────

    async def _process_group_chat(self, topic: Topic, pending_messages: List[UserMessage]):
        """
        Process a user message in group chat mode:
        1. ROUTING: Determine which agent(s) respond
        2. SINGLE or DEBATE: Generate response(s)
        """
        self.state = STATE_GENERATING
        msg_texts = [m.text for m in pending_messages if not m.is_hidden]
        user_text = " ".join(msg_texts)
        sid = self._session_id
        gc = self._group_config

        agent_a = gc["agent_a"]
        agent_b = gc["agent_b"]

        # Step 1: Route
        await self._emit("status", {"text": "🔀 Routing message...", "style": "yellow"})
        route_result = await self.group_service.route(
            user_text, agent_a, agent_b, self._conversation_history,
        )
        logger.info(f"Group chat route result: {route_result}")
        await self._emit("group_route", {"result": route_result})

        if route_result == "BOTH":
            # Step 2a: Debate mode
            await self._emit("status", {"text": "⚔️ Debate mode!", "style": "yellow"})

            async def debate_wrapper():
                try:
                    turns = await self.group_service.run_debate(
                        user_text=user_text,
                        agent_a_config=agent_a,
                        agent_b_config=agent_b,
                        conversation_history=self._conversation_history,
                        session_id=sid,
                        topic_id=topic.id,
                        max_rounds=gc.get("debate_max_rounds", 6),
                        delay=gc.get("debate_delay", 1.5),
                    )
                    # Add debate turns to conversation history
                    for turn in turns:
                        self._conversation_history.append({
                            "role": "assistant",
                            "content": f"[{turn['agent_name']}]: {turn['text']}",
                        })
                    self._trim_conversation_history()
                except asyncio.CancelledError:
                    logger.info("Debate task cancelled")
                finally:
                    self.group_service.clear_debate_task()

            task = asyncio.create_task(debate_wrapper())
            self.group_service.set_debate_task(task)
            self._generation_task = task
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                self._generation_task = None

        else:
            # Step 2b: Single agent reply
            target_agent = agent_a if route_result == "A" else agent_b
            agent_id = route_result

            await self._emit("status", {
                "text": f"{target_agent.get('emoji', '')} {target_agent['name']} is thinking...",
                "style": "yellow",
            })

            try:
                self._generation_task = asyncio.current_task()

                reply = await self.group_service.generate_agent_reply(
                    agent_id=agent_id,
                    agent_config=target_agent,
                    user_messages=msg_texts,
                    conversation_history=self._conversation_history,
                    session_id=sid,
                    topic_id=topic.id,
                )

                if reply:
                    reply.topic_id = topic.id
                    topic.ai_replies.append(reply)

                    # Persist and emit
                    await self._persist_ai_reply(reply, agent_id=agent_id)

                    source_sid = target_agent.get("source_session_id", "")
                    for seg in reply.segments:
                        await self._emit("group_ai_segment", {
                            "topic_id": topic.id,
                            "agent_id": agent_id,
                            "agent_name": target_agent["name"],
                            "agent_emoji": "",
                            "source_session_id": source_sid,
                            "segment": seg.model_dump(),
                            "is_debate": False,
                        })
                        await asyncio.sleep(0.3)

            except asyncio.CancelledError:
                logger.info("Group reply generation cancelled")
                await self._emit("status", {"text": "Generation cancelled"})
                return
            finally:
                self._generation_task = None

    # ─── New message from user (ALWAYS non-blocking) ─────────────────

    async def handle_user_input(
        self, text: str,
        quoted_ai_segment_id: Optional[str] = None,
        quoted_ai_text: Optional[str] = None,
        image_description: Optional[str] = None,
        image_url: Optional[str] = None,
    ):
        text = text.strip()
        if not text:
            return

        # ★ Record activity for dreaming daemon
        self.dreaming_service.record_user_activity()

        cfg = AppConfig()
        wait_time = cfg.hyper["input_wait_time"]

        # ── If currently generating, cancel it ──
        if self.state == STATE_GENERATING and self._generation_task:
            self._generation_task.cancel()
            self._generation_task = None
            # Also interrupt any ongoing debate
            if self.group_service.is_debating:
                self.group_service.interrupt_debate()
            await self._emit("status", {"text": "Generation cancelled — new input received"})

        # ── First message of session or after idle → start a new topic ──
        if self.state == STATE_IDLE or self.current_topic is None:
            self._start_new_topic()

            if not self._session_started:
                self._session_started = True
                await self._emit("new_topic", {"topic_id": self.current_topic.id})

            if image_description:
                hidden_msg = self._add_hidden_message(image_description, image_url)
                self._pending_messages.append(hidden_msg)
                await self._emit("user_message", {"message": hidden_msg.model_dump()})
                await self._persist_user_message(hidden_msg)

            msg = self._add_message(text, quoted_ai_segment_id, quoted_ai_text, image_url=image_url)
            self._pending_messages.append(msg)
            await self._emit("user_message", {"message": msg.model_dump()})
            await self._persist_user_message(msg)
            self.state = STATE_COLLECTING
            self._restart_timer(wait_time)
            return

        if image_description:
            hidden_msg = self._add_hidden_message(image_description, image_url)
            self._pending_messages.append(hidden_msg)
            await self._emit("user_message", {"message": hidden_msg.model_dump()})
            await self._persist_user_message(hidden_msg)

        msg = self._add_message(text, quoted_ai_segment_id, quoted_ai_text, image_url=image_url)
        self._pending_messages.append(msg)
        await self._emit("user_message", {"message": msg.model_dump()})
        await self._persist_user_message(msg)
        self.state = STATE_COLLECTING
        self._timer_paused = False
        self._restart_timer(wait_time)

        # ── Fire background relevance check (for memory system only) ──
        if len(self.current_topic.messages) > 1:
            visible_msgs = [m for m in self.current_topic.messages if not m.is_hidden]
            if len(visible_msgs) > 1:
                if self._relevance_task and not self._relevance_task.done():
                    self._relevance_task.cancel()
                self._relevance_task = asyncio.create_task(
                    self._background_relevance_check(msg)
                )

    # ─── Background Relevance Check & Silent Topic Split ────────────

    async def _background_relevance_check(self, trigger_msg: UserMessage):
        try:
            cfg = AppConfig()
            threshold = cfg.hyper.get("topic_relevancy_threshold", 0.5)
            window = cfg.hyper.get("topic_context_window", 4)

            topic = self.current_topic
            if not topic:
                return

            trigger_idx = None
            for i, m in enumerate(topic.messages):
                if m.id == trigger_msg.id:
                    trigger_idx = i
                    break
            if trigger_idx is None or trigger_idx == 0:
                return

            visible_before = [m.text for m in topic.messages[:trigger_idx] if not m.is_hidden]
            context_msgs = visible_before[-window:]

            result = await self.model_client.judge_topic_relevance(context_msgs, trigger_msg.text)

            await self._emit("debug_model", {
                "model": "output_judge_model",
                "raw": self.model_client.last_raw.get("output_judge_model"),
            })

            if result.related and result.confidence >= threshold:
                return

            logger.info(
                f"Silent topic split at msg '{trigger_msg.text[:30]}' "
                f"(related={result.related}, confidence={result.confidence:.2f})"
            )

            async with self._processing_lock:
                await self._silent_split_topic_at(trigger_msg.id)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Background relevance check failed: {e}")

    async def _silent_split_topic_at(self, split_msg_id: str):
        topic = self.current_topic
        if not topic or topic.is_closed:
            return

        split_idx = None
        for i, m in enumerate(topic.messages):
            if m.id == split_msg_id:
                split_idx = i
                break
        if split_idx is None or split_idx == 0:
            return

        old_messages = topic.messages[:split_idx]
        new_messages = topic.messages[split_idx:]

        if not old_messages:
            return

        logger.info(f"Silent split: {len(old_messages)} msgs → memory, {len(new_messages)} msgs → new topic")

        topic.messages = old_messages
        topic.is_closed = True
        asyncio.create_task(self._process_memory_for_topic(topic))

        self._start_new_topic()
        for m in new_messages:
            m.topic_id = self.current_topic.id
        self.current_topic.messages = new_messages

    # ─── Timer Management ────────────────────────────────────────────

    def _restart_timer(self, seconds: float):
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
        self._timer_paused = False
        self._paused_remaining = 0
        self._timer_start = time.time()
        self._timer_task = asyncio.create_task(self._timer_loop(seconds))

    async def _timer_loop(self, seconds: float):
        remaining = seconds
        try:
            while True:
                if self._timer_paused:
                    await self._emit("timer", {
                        "remaining": round(self._paused_remaining, 1),
                        "total": seconds,
                        "paused": True,
                    })
                    await asyncio.sleep(0.5)
                    continue

                elapsed = time.time() - self._timer_start
                remaining = max(0, seconds - elapsed)
                await self._emit("timer", {
                    "remaining": round(remaining, 1),
                    "total": seconds,
                    "paused": False,
                })
                if remaining <= 0:
                    break
                await asyncio.sleep(0.5)

            await self._emit("timer", {"remaining": 0, "total": seconds, "paused": False})
            async with self._processing_lock:
                await self._process_current_topic()
        except asyncio.CancelledError:
            pass

    def pause_timer(self):
        if self._timer_paused or self.state != STATE_COLLECTING:
            return
        cfg = AppConfig()
        elapsed = time.time() - self._timer_start
        self._paused_remaining = max(0, cfg.hyper["input_wait_time"] - elapsed)
        self._timer_paused = True

    def resume_timer(self):
        if not self._timer_paused or self.state != STATE_COLLECTING:
            return
        cfg = AppConfig()
        total = cfg.hyper["input_wait_time"]
        self._timer_start = time.time() - (total - self._paused_remaining)
        self._timer_paused = False

    def get_timer_remaining(self) -> float:
        if self._timer_paused:
            return self._paused_remaining
        if not self._timer_start:
            return 0
        cfg = AppConfig()
        elapsed = time.time() - self._timer_start
        return max(0, cfg.hyper["input_wait_time"] - elapsed)

    # ─── Topic Lifecycle ─────────────────────────────────────────────

    def _start_new_topic(self):
        topic = Topic()
        self.current_topic = topic
        self.all_topics.append(topic)
        self._total_topic_count += 1  # ★ Increment cumulative topic counter

    def _add_message(
        self, text: str,
        quoted_ai_segment_id: Optional[str] = None,
        quoted_ai_text: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> UserMessage:
        self._global_msg_index += 1
        idx = self._global_msg_index
        msg = UserMessage(
            topic_id=self.current_topic.id,
            index=idx,
            text=text,
            quoted_ai_segment_id=quoted_ai_segment_id,
            quoted_ai_text=quoted_ai_text,
            is_hidden=False,
            image_url=image_url,
        )
        self.current_topic.messages.append(msg)
        return msg

    def _add_hidden_message(
        self, description: str,
        image_url: Optional[str] = None,
    ) -> UserMessage:
        msg = UserMessage(
            topic_id=self.current_topic.id,
            index=0,
            text=description,
            is_hidden=True,
            image_url=image_url,
        )
        self.current_topic.messages.append(msg)
        return msg

    # ─── Conversation History Management ─────────────────────────────

    def _trim_conversation_history(self):
        cfg = AppConfig()
        max_turns = cfg.hyper.get("conversation_context_max", 20)
        if len(self._conversation_history) > max_turns:
            self._conversation_history = self._conversation_history[-max_turns:]

    def _add_user_turns_to_history(self, messages: List[UserMessage]):
        combined = ""
        for m in messages:
            if m.is_hidden:
                combined += f"[图片描述] {m.text}\n"
            else:
                combined += f"[第{m.index}句] {m.text}\n"
        if combined.strip():
            self._conversation_history.append({
                "role": "user",
                "content": combined.strip(),
            })
        self._trim_conversation_history()

    def _add_ai_turn_to_history(self, reply: AIReply):
        texts = [seg.text for seg in reply.segments if seg.text.strip()]
        if texts:
            self._conversation_history.append({
                "role": "assistant",
                "content": "\n".join(texts),
            })
        self._trim_conversation_history()

    def _get_history_context(self) -> List[Dict[str, str]]:
        return list(self._conversation_history)

    # ─── Core Processing ─────────────────────────────────────────────

    async def _process_current_topic(self):
        if not self.current_topic or not self._pending_messages:
            if self.current_topic and self.current_topic.is_closed:
                self.current_topic = None
            self.state = STATE_IDLE
            await self._emit("status", {"text": "Ready"})
            return

        self.state = STATE_PROCESSING
        await self._emit("status", {"text": "Processing..."})

        topic = self.current_topic
        pending = list(self._pending_messages)

        # ★ GROUP CHAT: Route and potentially debate
        if self._is_group_session and self._group_config:
            await self._process_group_chat(topic, pending)
        else:
            # Standard single-agent flow
            await self._generate_reply_with_context(topic, pending)

        self._add_user_turns_to_history(pending)
        if topic.ai_replies:
            self._add_ai_turn_to_history(topic.ai_replies[-1])

        self._pending_messages.clear()

        topic.is_closed = True
        asyncio.create_task(self._process_memory_for_topic(topic))

        self._start_new_topic()

        self.state = STATE_IDLE
        await self._emit("status", {"text": "Ready"})

    async def _generate_reply_with_context(self, topic: Topic, pending_messages: List[UserMessage]):
        self.state = STATE_GENERATING
        await self._emit("status", {"text": "Thinking..."})

        msg_texts = [m.text for m in pending_messages if not m.is_hidden]
        sid = self._session_id

        # Step 1: Memory retrieval gate
        await self._emit("status", {"text": "Scanning memory gate..."})
        retrieval = await self.model_client.check_memory_needed(msg_texts)
        await self._emit("debug_model", {
            "model": "retrieval_gate_model",
            "raw": self.model_client.last_raw.get("retrieval_gate_model"),
        })
        need_memory = retrieval.need_memory

        if need_memory:
            await self._emit("status", {
                "text": "\U0001f9e0 Memory activated — loading memories...",
                "style": "yellow",
            })

        # Step 2: Gather memory context (session-scoped)
        style_texts = await self.memory_service.get_style_prompt_texts(sid)
        recent_stm = await self.memory_service.get_active_stm(sid)
        recent_stm_limit = min(5, len(recent_stm))
        recent_stm_texts = [e.content for e in recent_stm[:recent_stm_limit]]

        deep_stm_texts = []
        ltm_texts = []
        persona = ""
        mtm_prompt = ""
        semantic_prompt = ""
        graph_prompt = ""

        if need_memory:
            if len(recent_stm) > recent_stm_limit:
                deep_stm_texts = [e.content for e in recent_stm[recent_stm_limit:]]
            ltm = await self.memory_service.get_active_ltm(sid)
            ltm_texts = [e.content for e in ltm]
            persona = await self.memory_service.build_persona_prompt(sid)
            mtm_prompt = await self.mtm_service.build_mtm_prompt(sid, msg_texts)
            if mtm_prompt:
                logger.info(f"MTM context injected into prompt ({len(mtm_prompt)} chars)")

            # ★ NEW: Semantic vector retrieval (supplements STM/LTM)
            try:
                query_for_retrieval = " ".join(msg_texts)
                semantic_prompt = await self.memory_service.build_semantic_memory_prompt(
                    sid, query_for_retrieval
                )
                if semantic_prompt:
                    logger.info(f"Semantic memory context injected ({len(semantic_prompt)} chars)")
            except Exception as e:
                logger.error(f"Semantic retrieval failed: {e}")
                semantic_prompt = ""

            # ★ NEW: Knowledge Graph associative memory retrieval
            try:
                graph_svc = get_graph_service()
                # Use both user message text and any existing keywords for lookup
                graph_keywords = list(msg_texts)
                graph_prompt = await graph_svc.build_graph_context_prompt(sid, graph_keywords)
                if graph_prompt:
                    logger.info(f"Graph context injected ({len(graph_prompt)} chars)")
            except Exception as e:
                logger.error(f"Graph retrieval failed: {e}")
                graph_prompt = ""

        # ★ Step 2.5: Persona periodic injection
        # Force-inject persona_prompt if the topic count triggers it
        persona_inject = ""
        if self._should_inject_persona():
            persona_inject = self._cached_persona
            logger.info(f"Persona force-injected at topic #{self._total_topic_count}")

        # Step 3: Build quote context
        quote_context = None
        for m in pending_messages:
            if m.quoted_ai_text:
                quote_context = {"quoted_text": m.quoted_ai_text}
                break

        # Step 4: Scan available stickers
        sticker_map = scan_stickers()
        sticker_names = list(sticker_map.keys())

        # Step 5: Get conversation history context
        history_context = self._get_history_context()

        # Step 6: Call main reply model
        await self._emit("status", {"text": "Generating reply..."})

        try:
            self._generation_task = asyncio.current_task()

            reply = await self.model_client.generate_reply(
                user_messages=pending_messages,
                style_memories=style_texts,
                stm_entries=deep_stm_texts,
                ltm_entries=ltm_texts,
                need_memory=need_memory,
                persona_prompt=persona,
                quote_context=quote_context,
                mtm_prompt=mtm_prompt,
                conversation_history=history_context,
                sticker_names=sticker_names,
                recent_stm_entries=recent_stm_texts,
                persona_inject=persona_inject,       # ★ periodic persona injection
                semantic_prompt=semantic_prompt,      # ★ NEW: semantic vector retrieval
                graph_prompt=graph_prompt,            # ★ NEW: knowledge graph associations
            )
            reply.topic_id = topic.id
            topic.ai_replies.append(reply)

            await self._emit("debug_model", {
                "model": "reply_model",
                "raw": self.model_client.last_raw.get("reply_model"),
            })

            # Persist AI reply to chat history
            await self._persist_ai_reply(reply)

            for seg in reply.segments:
                await self._emit("ai_segment", {
                    "topic_id": topic.id,
                    "segment": seg.model_dump(),
                })
                await asyncio.sleep(0.3)

        except asyncio.CancelledError:
            logger.info("Reply generation cancelled")
            await self._emit("status", {"text": "Generation cancelled"})
            return
        finally:
            self._generation_task = None

    async def _process_memory_for_topic(self, topic: Topic):
        if not topic.messages:
            return

        sid = self._session_id
        await self._emit("status", {"text": "Storing memory..."})

        msg_texts = [m.text for m in topic.messages]
        ai_texts = []
        for r in topic.ai_replies:
            for s in r.segments:
                ai_texts.append(s.text)

        summary = await self.model_client.summarize_topic_for_memory(msg_texts, ai_texts)
        await self._emit("debug_model", {
            "model": "memory_summarizer_model",
            "raw": self.model_client.last_raw.get("memory_summarizer_model"),
        })

        await self.memory_service.process_topic_memories(summary, topic.id, sid)

        try:
            await self._emit("status", {"text": "Processing mid-term memory..."})
            digest = await self.model_client.generate_topic_digest(msg_texts, ai_texts)
            logger.info(f"Topic digest: summary='{digest.summary[:50]}', keywords={digest.keywords}")
            await self.mtm_service.process_after_topic(digest, sid)
        except Exception as e:
            logger.error(f"MTM processing failed: {e}")

        # ★ NEW: Knowledge Graph triplet extraction (non-blocking)
        try:
            await self._emit("status", {"text": "Extracting knowledge graph..."})
            triplets = await self.model_client.extract_triplets(msg_texts, ai_texts)
            if triplets:
                graph_svc = get_graph_service()
                count = await graph_svc.add_triplets_batch(
                    sid, triplets, source_topic_id=topic.id,
                )
                logger.info(f"Knowledge graph: {count} triplets added from topic {topic.id}")
                # Emit graph update event to frontend
                stats = await graph_svc.get_stats(sid)
                await self._emit("graph_updated", {
                    "new_triplets": count,
                    "total_nodes": stats["node_count"],
                    "total_edges": stats["edge_count"],
                })
            else:
                logger.info("Knowledge graph: no triplets extracted from this topic")
        except Exception as e:
            logger.error(f"Graph triplet extraction failed: {e}")

        stm = await self.memory_service.get_stm(sid)
        ltm = await self.memory_service.get_ltm(sid)
        mtm = await self.mtm_service.get_active(sid)
        await self._emit("memory_updated", {
            "stm": [e.model_dump() for e in stm],
            "ltm": [e.model_dump() for e in ltm],
            "mtm": [e.model_dump() for e in mtm],
        })

        # ★ NEW: Sync memories back to source sessions if this is a group chat
        if self._is_group_session and self._group_config:
            try:
                await self._emit("status", {"text": "Syncing memories to source sessions..."})
                await self.group_service.sync_memories_to_source_sessions(
                    group_session_id=sid,
                    group_config=self._group_config,
                )
                logger.info("Group chat memory sync-back complete")
            except Exception as e:
                logger.error(f"Group chat memory sync-back failed: {e}")

        await self._emit("status", {"text": "Ready"})

    # ─── Force close topic (manual) ──────────────────────────────────

    async def force_end_topic(self):
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
        if self._relevance_task and not self._relevance_task.done():
            self._relevance_task.cancel()
        async with self._processing_lock:
            if self._pending_messages and self.current_topic and not self.current_topic.is_closed:
                pending = list(self._pending_messages)
                await self._generate_reply_with_context(self.current_topic, pending)

                self._add_user_turns_to_history(pending)
                if self.current_topic.ai_replies:
                    self._add_ai_turn_to_history(self.current_topic.ai_replies[-1])

                self._pending_messages.clear()
                self.current_topic.is_closed = True
                asyncio.create_task(self._process_memory_for_topic(self.current_topic))

        self.current_topic = None
        self.state = STATE_IDLE
        await self._emit("status", {"text": "Ready"})

    # ─── Prompt preview for debug HUD ────────────────────────────────

    async def get_current_prompt_preview(self) -> str:
        parts = []
        sid = self._session_id

        # ★ Show persona info
        if self._cached_persona:
            inject_status = "WILL INJECT" if self._should_inject_persona() else "standby"
            parts.append(f"[Persona ({inject_status}, topic#{self._total_topic_count})]\n{self._cached_persona[:200]}...")

        style_texts = await self.memory_service.get_style_prompt_texts(sid)
        if style_texts:
            parts.append("[Style Memory]\n" + "\n---\n".join(style_texts))

        persona = await self.memory_service.build_persona_prompt(sid)
        if persona:
            parts.append(f"[Persona/LTM]\n{persona}")

        sticker_map = scan_stickers()
        if sticker_map:
            sticker_info = ", ".join(f"{k}({v})" for k, v in sticker_map.items())
            parts.append(f"[Stickers] {sticker_info}")

        msg_texts = [m.text for m in self._pending_messages if not m.is_hidden]
        if msg_texts:
            mtm_prompt = await self.mtm_service.build_mtm_prompt(sid, msg_texts)
            if mtm_prompt:
                parts.append(f"[MTM]\n{mtm_prompt}")

            # ★ NEW: Semantic retrieval preview
            try:
                sem_prompt = await self.memory_service.build_semantic_memory_prompt(
                    sid, " ".join(msg_texts)
                )
                if sem_prompt:
                    parts.append(f"[Semantic Retrieval]\n{sem_prompt}")
            except Exception:
                pass

            # ★ NEW: Knowledge Graph preview
            try:
                graph_svc = get_graph_service()
                graph_prompt = await graph_svc.build_graph_context_prompt(sid, msg_texts)
                if graph_prompt:
                    parts.append(f"[Knowledge Graph]\n{graph_prompt}")
            except Exception:
                pass

        stm = await self.memory_service.get_active_stm(sid)
        if stm:
            parts.append("[STM (recent always-on)]\n" + "\n".join(f"- {e.content}" for e in stm[:5]))
            if len(stm) > 5:
                parts.append(f"[STM (deep, gate-only)] +{len(stm) - 5} entries")

        if self._conversation_history:
            parts.append(f"[Conversation History] ({len(self._conversation_history)} turns)")
            for turn in self._conversation_history[-6:]:
                role = turn["role"].upper()
                content = turn["content"][:80]
                parts.append(f"  [{role}] {content}...")

        if self._pending_messages:
            parts.append("[Pending Messages]")
            for m in self._pending_messages:
                if m.is_hidden:
                    parts.append(f"  [IMG] {m.text}")
                else:
                    parts.append(f"  [{m.index}] {m.text}")
        else:
            parts.append("[No pending messages]")

        parts.append(f"\n[Session] {self._session_id}")

        # ★ Dreaming status
        ds = self.dreaming_service.get_status()
        dream_info = f"[Dreaming] enabled={ds['enabled']}, dreaming={ds['is_dreaming']}, idle={ds['idle_seconds']:.0f}s/{ds['idle_threshold']}s"
        if ds['last_stats']:
            dream_info += f", last: merges={ds['last_stats'].get('merges',0)}, infer={ds['last_stats'].get('inferences',0)}"
        parts.append(dream_info)

        return "\n\n".join(parts)