"""
Unified API client for all 5 model endpoints.
Supports OpenAI-compatible and Anthropic-style APIs.
Falls back to mock responses when no API is configured.
"""
import json
import re
import base64
import httpx
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from models.schemas import (
    AIReply, AISegment, QuoteRef,
    TopicRelevanceResult, MemoryRetrievalResult,
    MemorySummaryResult, MemorySummaryItem, UserMessage,
    TopicDigest,
)
from app_config import AppConfig

logger = logging.getLogger(__name__)

# ─── Sticker Utilities ───────────────────────────────────────────────
STICKERS_DIR = Path(__file__).parent.parent / "stickers"

# ★ Supported sticker image formats
STICKER_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg")


def scan_stickers() -> Dict[str, str]:
    """
    Scan the stickers/ directory and return a mapping of display_name → filename.
    e.g. {"happy": "happy.gif", "sad": "sad.png", "wave": "wave.jpg"}

    Supports: jpg, jpeg, png, gif, webp, bmp, svg
    If multiple files share the same stem (e.g. happy.jpg and happy.gif),
    only the first one found (alphabetically by extension) is kept.
    """
    if not STICKERS_DIR.exists():
        return {}
    mapping: Dict[str, str] = {}
    for f in sorted(STICKERS_DIR.iterdir()):
        if f.is_file() and f.suffix.lower() in STICKER_EXTENSIONS:
            name = f.stem
            if name not in mapping:
                mapping[name] = f.name
    return mapping


class ModelClient:
    """Handles all LLM API calls."""

    def __init__(self):
        self.timeout = 120.0
        # Stores raw responses for debug HUD
        self.last_raw: Dict[str, Any] = {
            "reply_model": None,
            "output_judge_model": None,
            "memory_summarizer_model": None,
            "retrieval_gate_model": None,
            "vision_model": None,
        }

    async def _call_api(self, model_key: str, messages: List[Dict], temperature: float = 0.7) -> str:
        """Generic OpenAI-compatible chat completion call."""
        cfg = AppConfig()
        model_cfg = cfg.models.get(model_key, {})
        endpoint = model_cfg.get("api_endpoint", "").strip()
        api_key = model_cfg.get("api_key", "").strip()
        model_name = model_cfg.get("model_name", "").strip()

        if not endpoint or not model_name:
            return ""

        # Normalize endpoint
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                self.last_raw[model_key] = data
                # OpenAI-style
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return content
        except Exception as e:
            logger.error(f"API call to {model_key} failed: {e}")
            self.last_raw[model_key] = {"error": str(e)}
            return ""

    async def test_connection(self, model_key: str) -> Dict:
        """Test if a model endpoint is reachable."""
        try:
            result = await self._call_api(model_key, [
                {"role": "user", "content": "Reply with exactly: OK"}
            ], temperature=0)
            if result:
                return {"success": True, "message": f"Connected. Response: {result[:100]}"}
            return {"success": False, "message": "Empty response from API."}
        except Exception as e:
            return {"success": False, "message": str(e)}

    # ─── Vision Model ──────────────────────────────────────────────────

    async def describe_image(self, image_path: str) -> str:
        """
        Call the vision model with a base64-encoded image to get a text description.
        Uses OpenAI-compatible vision API format (content array with image_url).
        Returns the description text, or empty string on failure.
        """
        cfg = AppConfig()
        model_cfg = cfg.models.get("vision_model", {})
        endpoint = model_cfg.get("api_endpoint", "").strip()
        api_key = model_cfg.get("api_key", "").strip()
        model_name = model_cfg.get("model_name", "").strip()

        if not endpoint or not model_name:
            logger.warning("Vision model not configured, skipping image description.")
            return ""

        # Normalize endpoint
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"

        # Read and encode image
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()
        except Exception as e:
            logger.error(f"Failed to read image file {image_path}: {e}")
            return ""

        b64_data = base64.b64encode(image_bytes).decode("utf-8")

        # Detect MIME type from extension
        ext = image_path.rsplit(".", 1)[-1].lower() if "." in image_path else "png"
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp"}
        mime_type = mime_map.get(ext, "image/png")

        data_uri = f"data:{mime_type};base64,{b64_data}"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "请简要且精准地描述这张图片的内容，不要添加多余的废话。",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri},
                        },
                        {
                            "type": "text",
                            "text": "描述这张图片。",
                        },
                    ],
                },
            ],
            "temperature": 0.3,
            "max_tokens": 300,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                self.last_raw["vision_model"] = data
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                logger.info(f"Vision model returned description ({len(content)} chars)")
                return content.strip()
        except Exception as e:
            logger.error(f"Vision model API call failed: {e}")
            self.last_raw["vision_model"] = {"error": str(e)}
            return ""

    # ─── Main Reply Model ────────────────────────────────────────────

    async def generate_reply(
        self,
        user_messages: List[UserMessage],
        style_memories: List[str],
        stm_entries: List[str],
        ltm_entries: List[str],
        need_memory: bool,
        persona_prompt: str = "",
        quote_context: Optional[Dict] = None,
        mtm_prompt: str = "",
        conversation_history: Optional[List[Dict]] = None,
        sticker_names: Optional[List[str]] = None,
        recent_stm_entries: Optional[List[str]] = None,
        persona_inject: str = "",          # ★ periodic persona injection
        semantic_prompt: str = "",         # ★ NEW: semantic vector retrieval context
        graph_prompt: str = "",            # ★ NEW: knowledge graph associative memory
    ) -> AIReply:
        """
        Call the main reply model with full context.
        Returns structured AIReply with segments and quotes.

        sticker_names: list of available sticker display names (without extension).
        """
        # Build system prompt
        system_parts = []

        # 0) ★ Periodic persona injection (highest priority, before style)
        if persona_inject:
            system_parts.append(
                "【角色人设 — 你必须始终遵循以下角色设定】\n"
                + persona_inject
            )

        # 1) Style memory (highest priority, always injected)
        if style_memories:
            system_parts.append(
                "【语言风格规范 - 你必须严格遵循以下写作风格示例】\n"
                + "\n---\n".join(style_memories)
            )

        # 2) Persona / LTM prompt
        if persona_prompt:
            system_parts.append(f"【人设与长期记忆】\n{persona_prompt}")

        # 3) Mid-Term Memory (injected before STM when memory is needed)
        if need_memory and mtm_prompt:
            system_parts.append(mtm_prompt)

        # 3.5) ★ NEW: Semantic Vector Retrieval (related historical memories)
        if need_memory and semantic_prompt:
            system_parts.append(semantic_prompt)

        # 3.6) ★ NEW: Knowledge Graph associative memory
        if need_memory and graph_prompt:
            system_parts.append(graph_prompt)

        # 4) Recent STM: ALWAYS injected as lightweight context
        if recent_stm_entries:
            system_parts.append(
                "【近期对话要点（始终可见）】\n"
                + "\n".join(f"- {s}" for s in recent_stm_entries)
            )

        # 5) Deep memory (only if need_memory gate triggered)
        if need_memory:
            if stm_entries:
                system_parts.append("【短期记忆（更多历史要点）】\n" + "\n".join(f"- {s}" for s in stm_entries))
            if ltm_entries:
                system_parts.append("【长期记忆（重要归档信息）】\n" + "\n".join(f"- {s}" for s in ltm_entries))

        # 6) Sticker instruction
        if sticker_names:
            sticker_list = "、".join(sticker_names)
            system_parts.append(
                "【表情包功能】\n"
                f"可用表情包列表：[{sticker_list}]\n"
                "触发规则：如果你觉得当前语境适合使用某个表情包来增强情绪表达，"
                "请在回复文本中插入 [表情包文件名] 格式的标签（例如 [happy]）。\n"
                "频率限制：不宜每条都用"
                "普通回复不应包含表情包。（一个心情可能有多个表情包，随机选择一个即可）"
            )

        # 7) Output format instruction
        system_parts.append(
            "***【输出格式要求】\n"
            "你必须以纯 JSON 格式回复，不要包含 markdown 代码块标记。结构如下：\n"
            '{"segments": [{"text": "回复内容", "quotes": [{"user_msg_index": 1, "original_text": "用户原文"}]}]}\n'
            "segments 数组可包含多段回复。每段的 quotes 数组可选，用于引用用户的某句话。\n"
            "user_msg_index 是用户消息的序号（从1开始，基于本次用户输入中的序号）。\n"
            "请像真人聊天一样分段回复，自然流畅。"
            '你可以经常使用以下几个语气词，独词成段："哈哈" "呵呵" "呜呜" "喵喵喵"\n'
        )

        system_prompt = "\n\n".join(system_parts)

        # Build message list
        msgs = [{"role": "system", "content": system_prompt}]

        # Add quote context if user is quoting AI
        if quote_context:
            msgs.append({
                "role": "system",
                "content": f"用户正在引用你之前的回复进行追问。被引用的原文：\"{quote_context.get('quoted_text', '')}\""
            })

        # ── Build conversation context (multi-turn) ──
        if conversation_history:
            for turn in conversation_history:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if content.strip():
                    msgs.append({"role": role, "content": content})

        # ── Current batch of user messages (the ones to reply to) ──
        combined = ""
        has_image_context = False
        for m in user_messages:
            if m.is_hidden:
                combined += f"[图片描述] {m.text}\n"
                has_image_context = True
            else:
                combined += f"[第{m.index}句] {m.text}\n"

        if has_image_context:
            combined += "\n（注意：上方的[图片描述]是用户发送的图片经视觉模型识别后的内容描述，请结合图片内容来回复用户的文字消息。）\n"

        msgs.append({"role": "user", "content": combined.strip()})

        raw = await self._call_api("reply_model", msgs, temperature=0.7)

        # Parse JSON response
        return self._parse_reply(raw, user_messages)

    def _parse_reply(self, raw: str, user_messages: List[UserMessage]) -> AIReply:
        """Parse model output into AIReply, with fallback."""
        reply = AIReply()
        if not raw:
            reply.segments = [AISegment(text="（模型未返回有效回复，请检查 API 配置。）")]
            return reply

        # Try to extract JSON from the response
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        try:
            data = json.loads(text)
            segments_data = data.get("segments", [])
            for seg in segments_data:
                quotes = []
                for q in seg.get("quotes", []):
                    idx = q.get("user_msg_index")
                    orig = q.get("original_text", "")
                    if idx and not orig:
                        for m in user_messages:
                            if m.index == idx:
                                orig = m.text
                                break
                    quotes.append(QuoteRef(user_msg_index=idx, original_text=orig))
                reply.segments.append(AISegment(text=seg.get("text", ""), quotes=quotes))
        except json.JSONDecodeError:
            reply.segments = [AISegment(text=raw)]

        return reply

    # ─── Output Judge Model ──────────────────────────────────────────

    async def judge_topic_relevance(self, recent_messages: List[str], new_message: str) -> TopicRelevanceResult:
        cfg = AppConfig()
        threshold = cfg.hyper.get("topic_relevancy_threshold", 0.5)
        context = "\n".join(f"- {m}" for m in recent_messages)
        prompt = (
            "你是一个主题关联判定模型。判断新消息是否与当前对话主题相关。\n"
            f"当前主题最近的消息：\n{context}\n\n"
            f"新消息：{new_message}\n\n"
            '请只返回 JSON：{{"related": true/false, "confidence": 0.0-1.0}}'
        )
        raw = await self._call_api("output_judge_model", [
            {"role": "user", "content": prompt}
        ], temperature=0.1)
        try:
            text = raw.strip().strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
            data = json.loads(text)
            return TopicRelevanceResult(
                related=data.get("related", True),
                confidence=data.get("confidence", 0.5),
            )
        except Exception:
            return TopicRelevanceResult(related=True, confidence=0.5)

    # ─── Memory Retrieval Gate ───────────────────────────────────────

    async def check_memory_needed(self, user_messages: List[str]) -> MemoryRetrievalResult:
        combined = "\n".join(user_messages[-3:])
        prompt = (
            "你是一个记忆调用判定模型。根据以下用户输入，判断回复时是否需要调用历史记忆。\n"
            f"用户输入：\n{combined}\n\n"
            '只返回 JSON：{{"need_memory": true/false}}'
        )
        raw = await self._call_api("retrieval_gate_model", [
            {"role": "user", "content": prompt}
        ], temperature=0.0)
        try:
            text = raw.strip().strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
            data = json.loads(text)
            return MemoryRetrievalResult(need_memory=data.get("need_memory", False))
        except Exception:
            return MemoryRetrievalResult(need_memory=False)

    # ─── Memory Summarizer ───────────────────────────────────────────

    async def summarize_topic_for_memory(self, messages: List[str], ai_replies: List[str]) -> MemorySummaryResult:
        conversation = ""
        for i, m in enumerate(messages, 1):
            conversation += f"用户第{i}句: {m}\n"
        for r in ai_replies:
            conversation += f"AI回复: {r}\n"
        prompt = (
            "你是一个记忆总结模型。请分析以下对话，提取值得记住的要点并生成记忆条目。\n"
            f"对话内容：\n{conversation}\n\n"
            "【记忆提取规则 — 请严格遵守】\n"
            "1. 每条记忆用一句精炼的话概括，不超过50字。\n"
            "2. 给出重要程度评分 0-100，评分标准如下：\n\n"
            "   ▸ 90-100（极重要/必须长期记住）：\n"
            "     - 用户明确透露的个人核心信息（真实姓名、职业、家庭成员、住址、生日等）\n"
            "     - 用户明确表达的长期偏好或原则（如\"我讨厌XX\"、\"我一直喜欢XX\"）\n"
            "     - 用户做出的重大决定或人生事件（换工作、搬家、结婚等）\n\n"
            "   ▸ 70-89（较重要）：\n"
            "     - 用户分享的具体经历、观点或情感（非一次性闲聊）\n"
            "     - 反复提到的话题或关注点\n"
            "     - 对后续对话有明确参考价值的技术细节或项目信息\n\n"
            "   ▸ 40-69（一般/短期记忆）：\n"
            "     - 当前话题的上下文要点\n"
            "     - 一次性的问答内容\n"
            "     - 临时性的讨论细节\n\n"
            "   ▸ 0-39（低价值）：\n"
            "     - 纯粹的寒暄、打招呼\n"
            "     - 无实质内容的闲聊\n"
            "     - AI自身的回复内容（不需要记忆AI说了什么）\n\n"
            "3. 【严格限制】只有真正具有长期参考价值的信息才应获得70分以上。\n"
            "   普通聊天、日常问答、临时讨论一律不超过65分。\n"
            "   不要因为对话内容丰富就给高分，要看信息是否值得在未来对话中调用。\n"
            "4. 如果对话纯属闲聊且无实质信息，可以返回空数组。\n"
            "5. 不要记忆AI自己的回复内容，只记忆用户侧的关键信息。\n\n"
            '返回格式：{{"items": [{{"content": "...", "importance": 50}}]}}\n'
            '如果没有值得记忆的内容，返回：{"items": []}'
        )
        raw = await self._call_api("memory_summarizer_model", [
            {"role": "user", "content": prompt}
        ], temperature=0.3)
        try:
            text = raw.strip().strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
            data = json.loads(text)
            items = [MemorySummaryItem(**i) for i in data.get("items", [])]
            return MemorySummaryResult(items=items)
        except Exception:
            return MemorySummaryResult(items=[])

    # ─── Topic Digest for MTM ────────────────────────────────────────

    async def generate_topic_digest(self, messages: List[str], ai_replies: List[str]) -> TopicDigest:
        conversation = ""
        for i, m in enumerate(messages, 1):
            conversation += f"用户第{i}句: {m}\n"
        for r in ai_replies:
            conversation += f"AI回复: {r}\n"
        prompt = (
            "你是一个话题摘要提取模型。请分析以下对话，生成一句话的主题摘要和3-5个核心关键词。\n"
            f"对话内容：\n{conversation}\n\n"
            "要求：\n"
            "1. summary: 用一句话概括这段对话的主题，不超过40字。\n"
            "2. keywords: 提取3-5个关键词，方便后续匹配。用户提到的人名、地名、技术名词优先。\n\n"
            '只返回 JSON：{{"summary": "...", "keywords": ["关键词1", "关键词2", ...]}}'
        )
        raw = await self._call_api("memory_summarizer_model", [
            {"role": "user", "content": prompt}
        ], temperature=0.2)
        try:
            text = raw.strip().strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
            data = json.loads(text)
            return TopicDigest(
                summary=data.get("summary", ""),
                keywords=data.get("keywords", []),
            )
        except Exception:
            if messages:
                return TopicDigest(summary=messages[0][:40], keywords=[])
            return TopicDigest()

    # ─── Robust JSON Extraction Helper ───────────────────────────────

    @staticmethod
    def _extract_json_from_text(raw: str) -> Optional[Any]:
        """
        Robustly extract a JSON object/array from raw LLM output.
        Handles: markdown fences, leading/trailing text, BOM, etc.
        Returns parsed Python object or None.
        """
        if not raw or not raw.strip():
            return None

        text = raw.strip()

        # 1) Strip markdown code fences (```json ... ``` or ``` ... ```)
        fence_pattern = r'```(?:json)?\s*\n?(.*?)\n?\s*```'
        fence_match = re.search(fence_pattern, text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        # 2) Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 3) Try to find the first { ... } or [ ... ] block
        # Find the first '{' or '['
        for start_char, end_char in [('{', '}'), ('[', ']')]:
            start_idx = text.find(start_char)
            if start_idx == -1:
                continue
            # Find the matching closing bracket by counting depth
            depth = 0
            for i in range(start_idx, len(text)):
                if text[i] == start_char:
                    depth += 1
                elif text[i] == end_char:
                    depth -= 1
                if depth == 0:
                    candidate = text[start_idx:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

        return None

    # ─── Knowledge Graph Triplet Extraction (REWRITTEN) ──────────────

    async def extract_triplets(
        self, messages: List[str], ai_replies: List[str]
    ) -> List[Dict[str, str]]:
        """
        Extract knowledge graph triplets from a topic's conversation.
        Returns list of dicts: {source, relation, target, source_type, target_type}

        ★ REWRITTEN: Stronger prompt, robust JSON parsing, debug logging.
        """
        conversation = ""
        for i, m in enumerate(messages, 1):
            conversation += f"用户第{i}句: {m}\n"
        for r in ai_replies:
            conversation += f"AI回复: {r}\n"

        # ★ Stronger system prompt forces JSON-only output
        system_prompt = (
            "你是一个**知识图谱三元组提取引擎**。你的唯一任务是从对话中提取实体关系三元组。\n\n"
            "【绝对规则 — 违反即失败】\n"
            "1. 你只能输出一个合法的 JSON 对象，不允许输出任何其他文字、解释、markdown标记。\n"
            "2. 不要输出 ```json 或 ``` 等代码围栏。\n"
            "3. 不要输出 \"以下是提取结果\" 等前言后语。\n"
            "4. 如果没有可提取的三元组，返回：{\"triplets\": []}\n\n"
            "【输出格式 — 严格遵循】\n"
            "{\"triplets\": [\n"
            "  {\"source\": \"源实体\", \"relation\": \"RELATION_TYPE\", \"target\": \"目标实体\", "
            "\"source_type\": \"类型\", \"target_type\": \"类型\"}\n"
            "]}\n\n"
            "【提取规则】\n"
            "• source / target: 用原文语言（中文名写中文，英文名写英文）\n"
            "• relation: 大写英文 + 下划线（如 HAS_PET, IS_A, LIKES, LIVES_IN, WORKS_AT, BELONGS_TO）\n"
            "• source_type / target_type 从以下选择: Person, Animal, Food, Place, Object, Concept, Event, Entity\n"
            "• 用户自身用 \"用户\" 作为 source\n"
            "• 优先提取: 人名、宠物名、地名、物品名、个人属性、实体间明确关系\n"
            "• 不要编造对话中没有明确提到的关系\n\n"
            "【示例】\n"
            "对话: \"我刚领养了一只布偶猫，她的名字叫Luna。\"\n"
            "正确输出:\n"
            "{\"triplets\": [\n"
            "  {\"source\": \"用户\", \"relation\": \"HAS_PET\", \"target\": \"Luna\", "
            "\"source_type\": \"Person\", \"target_type\": \"Animal\"},\n"
            "  {\"source\": \"Luna\", \"relation\": \"IS_A\", \"target\": \"布偶猫\", "
            "\"source_type\": \"Animal\", \"target_type\": \"Concept\"}\n"
            "]}"
        )

        user_prompt = f"请从以下对话中提取所有实体关系三元组：\n\n{conversation}"

        print(f"[Graph Extraction] Sending request to LLM...")
        print(f"[Graph Extraction] Conversation input:\n{conversation.strip()}")

        raw = await self._call_api("memory_summarizer_model", [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], temperature=0.1)

        # ★ Debug logging: always print raw output
        print(f"[Graph Extraction] Raw LLM output: {raw}")
        logger.info(f"[Graph Extraction] Raw output: {raw[:500]}")

        if not raw or not raw.strip():
            print("[Graph Extraction] Empty response from LLM, returning []")
            logger.warning("Graph triplet extraction: empty LLM response")
            return []

        # ★ Robust JSON parsing with multiple fallback strategies
        try:
            data = self._extract_json_from_text(raw)

            if data is None:
                print(f"[Graph Extraction] Failed to extract JSON from output: {raw[:300]}")
                logger.error(f"Triplet extraction: could not find JSON in output: {raw[:300]}")
                return []

            print(f"[Graph Extraction] Parsed JSON: {json.dumps(data, ensure_ascii=False)[:500]}")

            # Handle both {"triplets": [...]} and direct [...] format
            if isinstance(data, list):
                triplets = data
            elif isinstance(data, dict):
                triplets = data.get("triplets", [])
            else:
                print(f"[Graph Extraction] Unexpected data type: {type(data)}")
                return []

            # Validate each triplet
            valid = []
            for t in triplets:
                if not isinstance(t, dict):
                    print(f"[Graph Extraction] Skipping non-dict triplet: {t}")
                    continue

                source = str(t.get("source", "")).strip()
                relation = str(t.get("relation", "")).strip()
                target = str(t.get("target", "")).strip()

                if not source or not relation or not target:
                    print(f"[Graph Extraction] Skipping incomplete triplet: {t}")
                    continue

                # Normalize relation to UPPER_SNAKE_CASE
                relation = relation.upper().replace(" ", "_").replace("-", "_")
                # Remove any non-alphanumeric/underscore chars from relation
                relation = re.sub(r'[^A-Z0-9_]', '', relation)
                if not relation:
                    relation = "RELATED_TO"

                triplet = {
                    "source": source,
                    "relation": relation,
                    "target": target,
                    "source_type": str(t.get("source_type", "Entity")).strip(),
                    "target_type": str(t.get("target_type", "Entity")).strip(),
                }
                valid.append(triplet)
                print(f"[Graph Extraction] ✓ Triplet: ({source}) --[{relation}]--> ({target})")

            logger.info(f"[Graph Extraction] Extracted {len(valid)} valid triplets from topic")
            print(f"[Graph Extraction] Total valid triplets: {len(valid)}")
            return valid

        except Exception as e:
            print(f"[Graph Extraction] ERROR during parsing: {e}")
            print(f"[Graph Extraction] Raw was: {raw[:500]}")
            logger.error(f"Triplet extraction parse failed: {e}, raw={raw[:300]}")
            return []