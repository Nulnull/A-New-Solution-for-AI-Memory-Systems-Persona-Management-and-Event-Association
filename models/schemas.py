"""
Data schemas for the AI Chat Application.
Covers messages, topics, memory entries, sessions, and model I/O structures.
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
import uuid


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ─── Sessions ────────────────────────────────────────────────────────

class Session(BaseModel):
    id: str = Field(default_factory=new_id)
    title: str = "New Chat"
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    last_active_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    persona_prompt: str = ""              # ★ NEW: per-session persona text
    is_group: bool = False                # ★ GROUP CHAT: is this a group chat session?
    group_config: str = "{}"              # ★ GROUP CHAT: JSON config for agents (names, personas, etc.)


class ChatMessage(BaseModel):
    """Persistent chat message for UI history replay."""
    id: str = Field(default_factory=new_id)
    session_id: str = ""
    role: str = "user"                    # "user" | "ai" | "system"
    agent_id: str = "main"               # ★ GROUP CHAT: which agent generated this (main|A|B)
    content: str = ""
    message_type: str = "text"            # "text" | "image" | "system"
    meta_data: str = "{}"                 # JSON string for extra info
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


# ─── Chat Messages ──────────────────────────────────────────────────

class UserMessage(BaseModel):
    id: str = Field(default_factory=new_id)
    topic_id: str = ""
    index: int = 0                        # 1-based index within topic
    text: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    quoted_ai_segment_id: Optional[str] = None   # if user is quoting an AI segment
    quoted_ai_text: Optional[str] = None
    is_hidden: bool = False               # hidden messages (e.g. image descriptions) are invisible in UI
    image_url: Optional[str] = None       # relative URL to uploaded image (for thumbnail display)


class QuoteRef(BaseModel):
    user_msg_index: Optional[int] = None          # "第X句" of user
    ai_segment_id: Optional[str] = None           # or quoting AI segment
    original_text: str = ""


class AISegment(BaseModel):
    id: str = Field(default_factory=new_id)
    text: str = ""
    quotes: List[QuoteRef] = Field(default_factory=list)


class AIReply(BaseModel):
    """Unified JSON reply from the main reply model."""
    topic_id: str = ""
    segments: List[AISegment] = Field(default_factory=list)


# ─── Topic ───────────────────────────────────────────────────────────

class Topic(BaseModel):
    id: str = Field(default_factory=new_id)
    messages: List[UserMessage] = Field(default_factory=list)
    ai_replies: List[AIReply] = Field(default_factory=list)
    is_closed: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ─── Memory Entries ──────────────────────────────────────────────────

class MemoryEntry(BaseModel):
    id: str = Field(default_factory=new_id)
    session_id: str = ""                  # ★ NEW: session isolation
    agent_id: str = "main"                # ★ GROUP CHAT: agent isolation (main|A|B)
    content: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    source_topic_id: str = ""
    importance: int = 50                  # 0-100
    blocked: bool = False
    memory_type: str = "stm"              # stm | ltm


class StyleMemoryEntry(BaseModel):
    id: str = Field(default_factory=new_id)
    session_id: str = ""                  # ★ NEW: session isolation
    agent_id: str = "main"                # ★ GROUP CHAT: agent isolation
    text: str = ""                        # the AI output example
    weight: float = 1.0                   # priority / weight
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


# ─── Mid-Term Memory (MTM) ──────────────────────────────────────────

class MidTermMemoryEntry(BaseModel):
    """Dynamic topic heat pool — memories grow with mention, decay over time."""
    id: str = Field(default_factory=new_id)
    session_id: str = ""                      # ★ NEW: session isolation
    agent_id: str = "main"                    # ★ GROUP CHAT: agent isolation
    summary: str = ""                         # topic summary text
    keywords: List[str] = Field(default_factory=list)  # quick-match keywords
    heat_score: int = 50                      # 0-100, heat value
    access_count: int = 1                     # times mentioned / hit
    last_active_timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    status: str = "active"                    # active | archived | deleted


# ─── Model I/O Structures ───────────────────────────────────────────

class TopicRelevanceResult(BaseModel):
    related: bool = True
    confidence: float = 0.5


class MemoryRetrievalResult(BaseModel):
    need_memory: bool = False


class MemorySummaryItem(BaseModel):
    content: str = ""
    importance: int = 50


class MemorySummaryResult(BaseModel):
    items: List[MemorySummaryItem] = Field(default_factory=list)


# ─── MTM Model I/O ──────────────────────────────────────────────────

class TopicDigest(BaseModel):
    """Output from the summarizer: a summary + keywords for the topic."""
    summary: str = ""
    keywords: List[str] = Field(default_factory=list)