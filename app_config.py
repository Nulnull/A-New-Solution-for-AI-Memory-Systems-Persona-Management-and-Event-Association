"""
Global configuration for the AI Chat Application.
All hyper-parameters and model settings are managed here.
"""
import os
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "memory.db"
CONFIG_PATH = DATA_DIR / "config.json"

# ─── Default Hyper-parameters ───────────────────────────────────────
DEFAULTS = {
    # ── General ──
    "input_wait_time": 30,            # seconds before treating input as complete
    "max_stm_size": 50,               # max short-term memory entries
    "topic_relevancy_threshold": 0.5, # 0-1, higher = stricter
    "ltm_importance_threshold": 70,   # importance >= this auto-promotes to LTM
    "topic_context_window": 4,        # recent N messages for topic relevancy

    # ── Conversation Context ──
    "conversation_context_max": 20,   # max recent turns (user+AI) included in reply prompt
    "conversation_sticker_freq": 0.15,# hint to model: suggested sticker frequency

    # ── Mid-Term Memory (MTM) ──
    "mtm_max_entries": 50,            # max active MTM entries (oldest low-heat evicted)
    "mtm_merge_threshold": 0.25,      # 0-1, Jaccard similarity to merge topics (LEGACY fallback)
    "mtm_initial_heat": 50,           # heat score for newly created MTM entries
    "mtm_heat_on_hit": 20,            # heat added when an existing MTM is hit/irrigated
    "mtm_decay_amount": 5,            # heat subtracted from all active MTM per topic end
    "mtm_promote_heat": 80,           # heat_score > this triggers auto-promotion to LTM
    "mtm_promote_access": 5,          # access_count >= this (AND heat threshold) triggers promotion
    "mtm_summary_max_length": 200,    # max chars for a single MTM summary before truncation

    # ── Persona System ──
    "topic_persona_inject_freq": 15,  # inject persona prompt every N topics

    # ── Vector / Embedding (NEW) ──
    "embedding_model_name": "all-MiniLM-L6-v2",  # sentence-transformers model name
    "mtm_vector_merge_threshold": 0.75,           # cosine similarity threshold for MTM merge
    "semantic_retrieval_top_k": 3,                # Top-K results for semantic memory search
    "semantic_retrieval_threshold": 0.35,          # min cosine similarity to include in results
    "semantic_retrieval_enabled": True,            # master switch for vector retrieval

    # ── Group Chat / Multi-Agent ──
    "group_debate_max_rounds": 6,           # max rounds in a debate loop
    "group_debate_delay": 1.5,              # seconds delay between debate turns (simulates thinking)
    "group_default_agent_a_name": "Agent A",
    "group_default_agent_b_name": "Agent B",

    # ── GraphRAG ──
    "graphrag_enabled": True,              # master switch for GraphRAG fusion
    "graphrag_entity_min_len": 2,          # min label length to match in text
    "graphrag_max_hops": 1,                # neighborhood expansion depth
    "graphrag_max_associations": 8,        # max association triples returned

    # ── Streaming ──
    "streaming_enabled": True,             # enable streaming reply output

    # ── Dreaming (Proactive Memory Consolidation) ──
    "dreaming_enabled": True,              # master switch for dreaming daemon
    "dreaming_idle_threshold": 60,         # seconds of user inactivity before dreaming starts
}

# ─── Model API Configs ──────────────────────────────────────────────
MODEL_KEYS = [
    "reply_model",
    "output_judge_model",
    "memory_summarizer_model",
    "retrieval_gate_model",
    "vision_model",
]

DEFAULT_MODEL_CONFIG = {
    "model_name": "",
    "api_endpoint": "",
    "api_key": "",
}


class AppConfig:
    """Runtime-mutable configuration singleton."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load()
        return cls._instance

    def _load(self):
        if CONFIG_PATH.exists():
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {}

        self.hyper = {**DEFAULTS, **data.get("hyper", {})}
        self.models = {}
        saved_models = data.get("models", {})
        for key in MODEL_KEYS:
            self.models[key] = {**DEFAULT_MODEL_CONFIG, **saved_models.get(key, {})}

        # ── Multi-Session ──
        self.last_opened_session_id = data.get("last_opened_session_id", "")

    def save(self):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "hyper": self.hyper,
                "models": self.models,
                "last_opened_session_id": self.last_opened_session_id,
            }, f, indent=2, ensure_ascii=False)

    def update_hyper(self, **kwargs):
        for k, v in kwargs.items():
            if k in DEFAULTS:
                self.hyper[k] = v
        self.save()

    def update_model(self, model_key: str, **kwargs):
        if model_key in self.models:
            self.models[model_key].update(kwargs)
            self.save()

    def reset_hyper(self):
        """Reset all hyper-parameters to their default values."""
        self.hyper = {**DEFAULTS}
        self.save()

    def set_last_session(self, session_id: str):
        """Persist the last opened session ID."""
        self.last_opened_session_id = session_id
        self.save()

    def to_dict(self):
        return {
            "hyper": self.hyper,
            "models": self.models,
            "defaults": DEFAULTS,
            "last_opened_session_id": self.last_opened_session_id,
        }