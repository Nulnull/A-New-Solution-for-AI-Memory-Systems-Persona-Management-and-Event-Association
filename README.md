# 🧠 AI Chat Application v2.1

一个具有**多层记忆系统**、**知识图谱**、**语义向量检索**、**群聊多智能体**和**主动记忆整合**能力的智能聊天应用。系统采用话题驱动的对话管理架构，通过五个专用 LLM 模型协同工作，实现拟人化的长期记忆与上下文理解能力。

---

## 目录

- [系统架构总览](#系统架构总览)
- [子系统详解](#子系统详解)
  - [话题管理器 (Topic Manager)](#1-话题管理器-topic-manager)
  - [三层记忆系统 (Memory System)](#2-三层记忆系统-memory-system)
  - [中期记忆热力池 (Mid-Term Memory)](#3-中期记忆热力池-mid-term-memory)
  - [语义向量检索 (Embedding & RAG)](#4-语义向量检索-embedding--rag)
  - [知识图谱与 GraphRAG](#5-知识图谱与-graphrag)
  - [模型调用层 (Model Client)](#6-模型调用层-model-client)
  - [流式输出 (Streaming)](#7-流式输出-streaming)
  - [WebSocket 实时通信](#8-websocket-实时通信)
  - [REST API 路由层](#9-rest-api-路由层)
  - [数据库持久层 (Database)](#10-数据库持久层-database)
  - [风格记忆系统 (Style Memory)](#11-风格记忆系统-style-memory)
  - [群聊多智能体 (Group Chat)](#12-群聊多智能体-group-chat)
  - [主动记忆整合 (Dreaming Service)](#13-主动记忆整合-dreaming-service)
- [五大模型角色说明](#五大模型角色说明)
- [数据流与处理管线](#数据流与处理管线)
- [配置系统](#配置系统)
- [快速开始](#快速开始)
- [项目结构](#项目结构)

---

## 系统架构总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    前端 (index.html + app.js)                    │
│                WebSocket ↕ REST API ↕ 静态资源                   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   FastAPI 应用 (main.py)                         │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  WebSocket   │  │  REST Routes │  │  Static Files/Stickers│   │
│  └──────┬──────┘  └──────┬───────┘  └──────────────────────┘   │
│         │                │                                       │
│  ┌──────▼────────────────▼─────────────────────────────────┐    │
│  │             Topic Manager (状态机核心)                    │    │
│  │  IDLE → COLLECTING → PROCESSING → GENERATING → IDLE      │    │
│  └──┬──────┬──────┬──────┬──────┬──────────────┬───────────┘    │
│     │      │      │      │      │              │                │
│  ┌──▼──┐ ┌─▼──┐ ┌─▼────┐ ┌─▼──────┐ ┌────▼────┐ ┌────▼─────┐  │
│  │Mem  │ │Mdl │ │Graph │ │Embedd-│ │  MTM    │ │Dreaming  │  │
│  │Svc  │ │Clt │ │Svc   │ │ing Svc│ │  Svc    │ │Service   │  │
│  └──┬──┘ └─┬──┘ └──────┘ └───────┘ └─────────┘ └──────────┘  │
│     │      │                                                    │
│  ┌──▼──────▼──────────────────────────────────────────────┐    │
│  │         SQLite 数据库 (memory.db)                        │    │
│  │  memories │ style_memories │ mid_term_memories           │    │
│  │  sessions │ chat_messages                                │    │
│  └────────────────────────────────────────────────────────┘    │
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │       GroupChatService (多智能体群聊编排)                    │  │
│  │  路由判定 → 单智能体回复 / 辩论循环 → 记忆回写源会话          │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │       GraphML 文件 (data/graphs/{session_id}.graphml)      │  │
│  └───────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 子系统详解

### 1. 话题管理器 (Topic Manager)

**文件**: `services/topic_manager.py`

话题管理器是整个系统的**核心状态机**，负责编排输入收集、计时器管理、话题切换与回复生成的完整生命周期。

**状态流转**：

| 状态 | 说明 |
|------|------|
| `IDLE` | 等待用户首次输入 |
| `COLLECTING` | 正在接收用户消息，计时器倒计时中 |
| `PROCESSING` | 计时器到期，准备生成回复（记忆检索、上下文组装） |
| `GENERATING` | 正在调用主回复模型生成回复 |

**核心机制**：

- **输入等待计时器**：用户发送消息后启动倒计时（默认 30 秒），期间可继续输入。用户打字时计时器暂停，停止打字后恢复，从而实现"等用户说完再回复"的自然体验。
- **话题自动切分**：通过后台调用 Output Judge Model 判断新消息与当前话题的关联性。若判定为不相关，系统静默结束当前话题（触发记忆存储流程）并开启新话题，对用户无感知。
- **连续对话上下文**：维护滚动的对话历史窗口（默认最近 20 轮），作为回复模型的多轮上下文。
- **人设注入**：支持 per-session 的角色人设提示词，按配置的频率（每 N 个话题）周期性注入系统提示。
- **话题结束处理**：话题关闭时自动触发记忆总结、MTM 灌溉、MTM 衰退与晋升检查、知识图谱三元组提取等一系列后台处理。

---

### 2. 三层记忆系统 (Memory System)

**文件**: `services/memory_service.py`

记忆系统采用**短期记忆（STM）、长期记忆（LTM）、中期记忆（MTM）**三层架构，模拟人类记忆的形成与遗忘过程。

#### 短期记忆 (STM)
- 存储每个话题结束后总结出的一般性信息
- 有数量上限（默认 50 条），超出时淘汰最早的条目
- 最近 5 条 STM 始终注入系统提示（轻量上下文），更多条目仅在记忆检索门控触发时注入
- 重要度低于 70 的记忆条目存入 STM

#### 长期记忆 (LTM)
- 存储高重要度（≥70）的核心信息：用户身份、偏好、重大事件等
- 无数量上限，长期保持
- 始终作为 persona prompt 的一部分注入回复模型
- MTM 晋升的条目也会进入 LTM

#### 记忆生命周期
```
话题结束 → Memory Summarizer 提取要点并评分
  ├─ importance ≥ 70 → 直接存入 LTM
  └─ importance < 70 → 存入 STM → 超限时被淘汰
```

---

### 3. 中期记忆热力池 (Mid-Term Memory)

**文件**: `services/memory_service.py` → `MidTermMemoryService`

MTM 是一个基于**热力值（heat score）**的动态话题池，模拟"越聊越记得、不聊就忘了"的记忆特性。

**运作机制**：

| 操作 | 说明 |
|------|------|
| **灌溉 (Ingest)** | 话题结束时，生成摘要和关键词（TopicDigest），与现有 MTM 条目进行相似度匹配。匹配成功则合并（热力 +20），否则新建条目（初始热力 50） |
| **衰退 (Decay)** | 每个话题结束时，所有活跃 MTM 条目的热力值统一衰减（默认 -5） |
| **晋升 (Promote)** | 当某条目热力 >80 且被访问 ≥5 次时，自动晋升为 LTM 并标记为 archived |
| **淘汰 (Evict)** | 活跃条目超过上限（默认 50）时，淘汰热力最低的条目 |

**向量合并**：MTM 的合并判定使用**余弦相似度**（阈值 0.75），通过 embedding 向量更准确地识别语义重复的话题。若 embedding 服务不可用，则回退到 Jaccard 关键词重叠（`mtm_merge_threshold` 阈值）。

---

### 4. 语义向量检索 (Embedding & RAG)

**文件**: `services/embedding_service.py`

语义检索子系统为记忆系统引入了向量相似度搜索能力。

**核心组件**：

- **Embedding 模型**：使用 `sentence-transformers` 库加载本地模型（默认 `all-MiniLM-L6-v2`，约 80MB），所有编码操作通过线程池异步执行，不阻塞 FastAPI 事件循环。
- **向量存储**：embedding 向量以 float32 BLOB 形式存储在 SQLite 的 `memories` 和 `mid_term_memories` 表中，无需外部向量数据库。
- **语义检索流程**：当记忆检索门控触发时，将用户输入编码为向量，与所有非屏蔽的 STM/LTM 条目做批量余弦相似度计算，返回 Top-K 最相关的记忆条目（默认 K=3，相似度阈值 0.35）。
- **启动回填**：首次启动时自动为已有但缺少 embedding 的记忆条目生成向量（backfill）。

语义检索**补充**而非替代原有的"最近 5 条 STM"机制——它擅长召回较远的、但语义相关的历史记忆。

---

### 5. 知识图谱与 GraphRAG

**文件**: `services/graph_service.py`

基于 **NetworkX** 的会话级知识图谱，以 GraphML 文件持久化存储，同时支持 **GraphRAG**（图谱与向量融合检索）。

#### 知识图谱数据结构

- **节点**：实体（人名、地名、物品等），附带 `label`、`node_type`（Person/Animal/Food/Place 等）属性
- **边**：关系三元组，附带 `relation`（如 HAS_PET、LIKES、WORKS_AT）、`weight`、`source_topic_id` 属性
- **节点 ID 归一化**：所有节点 ID 统一转为小写以避免重复，原始大小写保留在 `label` 属性中

#### 知识图谱工作流程

1. 话题结束时，Memory Summarizer Model 从对话中提取实体关系三元组
2. GraphService 将三元组合并入当前会话的图中（已有边则增加权重）
3. 回复生成时，从用户消息中提取关键词，搜索图中匹配的节点
4. 对匹配节点做多跳邻域扩展（默认 1 跳，可配置），组装为关联记忆提示注入系统 prompt

#### GraphRAG 融合检索

v2.1 新增的 **GraphRAG** 将向量检索与图谱遍历融合为统一的检索管线：

1. 用户 Query → 向量检索 Top-K 相似记忆条目
2. 以匹配的实体节点为**锚点**，在 NetworkX 中执行多跳邻域扩展
3. 获取子图后转化为自然语言关联描述，注入 Context
4. 可配置最大返回关联三元组数（`graphrag_max_associations`，默认 8）

通过 `graphrag_enabled` 开关可整体禁用 GraphRAG，退回到纯关键词图谱搜索。

**示例**：用户曾提到"我养了一只布偶猫叫 Luna"，图中存储 `(用户) --[HAS_PET]--> (Luna) --[IS_A]--> (布偶猫)`。日后用户提到"猫"时，系统通过图谱关联回忆起 Luna 的信息。

---

### 6. 模型调用层 (Model Client)

**文件**: `services/model_client.py`

统一的 LLM API 调用客户端，支持 **OpenAI 兼容格式**的任意 API 端点。每个模型可独立配置端点、密钥和模型名称。

**五大模型及其职责**：

| 模型 | 配置键 | 职责 | 温度 |
|------|--------|------|------|
| **回复模型** | `reply_model` | 主聊天回复生成，接收完整的系统提示（人设+记忆+上下文），输出结构化 JSON 回复 | 0.7 |
| **话题判定模型** | `output_judge_model` | 判断新消息与当前话题的关联性（返回 related + confidence），驱动话题自动切分 | 0.1 |
| **记忆总结模型** | `memory_summarizer_model` | 话题结束后提取记忆要点并评估重要度；生成话题摘要与关键词（TopicDigest）；提取知识图谱三元组；执行 Dreaming 整合分析 | 0.2~0.3 |
| **记忆门控模型** | `retrieval_gate_model` | 判断当前用户输入是否需要调用深度记忆（STM/LTM/语义检索），避免每次回复都做全量检索 | 0.0 |
| **视觉模型** | `vision_model` | 接收 base64 编码的图片，返回图片内容的文字描述，描述结果作为隐藏消息注入对话上下文 | 0.3 |

所有 API 调用都包含超时处理（120 秒）和错误回退机制。未配置 API 时返回空字符串，系统可降级运行。

---

### 7. 流式输出 (Streaming)

**配置键**: `streaming_enabled`（默认 `true`）

开启后，回复模型的输出通过 WebSocket 以增量 `delta` 包实时推送到前端，显著降低首字延迟（TTFT）。完整的结构化数据（用于存库和渲染引用）在流式结束后以 `final_json` 包补发。

流式输出可通过超参数 `streaming_enabled` 随时关闭，退回到等待完整回复后一次性推送的传统模式。

---

### 8. WebSocket 实时通信

**文件**: `api/websocket.py`

双向实时通信层，处理以下交互：

**客户端 → 服务端**：

| 动作 | 说明 |
|------|------|
| `send_message` | 发送文字消息（支持引用 AI 回复、附带图片描述） |
| `end_topic` | 手动结束当前话题 |
| `typing_start` / `typing_stop` | 打字状态通知（用于暂停/恢复计时器，同时通知 Dreaming Service 用户在线） |
| `typing` | 打字中事件（同步到 Dreaming Service 的用户活跃时间戳） |
| `init_persona` | 触发人设初始化 |
| `interrupt_debate` | 强制中断当前群聊辩论循环 |

**服务端 → 客户端**（通过广播）：

| 事件 | 说明 |
|------|------|
| `user_message` | 回显用户消息 |
| `ai_reply` | AI 回复内容（非流式） |
| `ai_stream_delta` | 流式回复增量包 |
| `ai_stream_final` | 流式回复结束，包含完整结构化数据 |
| `group_ai_segment` | 群聊单智能体回复片段 |
| `debate_interrupted` | 辩论被用户中断 |
| `debate_complete` | 辩论正常结束 |
| `dreaming_start` | 主动记忆整合开始 |
| `dreaming_complete` | 整合完成，附带统计数据 |
| `dreaming_contradiction` | 发现记忆矛盾（附带 id_a/id_b 和描述） |
| `status` | 系统状态更新（如"正在思考…"） |
| `new_topic` | 新话题开始 |
| `debug_model` | 模型原始输出（调试用） |
| `initialized` | 服务就绪通知 |

---

### 9. REST API 路由层

**文件**: `api/routes.py`

提供配置管理、记忆管理、会话管理等 HTTP 接口，前缀 `/api`。

**主要端点分组**：

#### 会话管理 `/api/sessions`
| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/sessions` | GET | 获取所有会话列表 |
| `/api/sessions` | POST | 创建新会话（普通或群聊） |
| `/api/sessions/switch` | POST | 切换活跃会话 |
| `/api/sessions/rename` | POST | 重命名会话 |
| `/api/sessions/delete` | POST | 删除会话 |
| `/api/sessions/non_group` | GET | 获取所有非群聊会话（用于创建群聊时选择智能体） |
| `/api/sessions/{id}/history` | GET | 获取会话聊天历史（UI 回放） |
| `/api/sessions/{id}/persona` | GET/POST | 读取/更新会话人设提示词 |
| `/api/sessions/{id}/group_config` | GET/POST | 读取/更新群聊配置 |
| `/api/sessions/create_group` | POST | 从已有 1-on-1 会话创建群聊 |

#### 记忆管理 `/api/memory`
- 查看/编辑/删除/屏蔽/升降级 STM/LTM 条目
- 管理风格记忆（添加、删除、权重调整）
- 查看中期记忆池（MTM）状态、手动晋升/更新条目

#### 配置管理 `/api/config`
- 读取/更新超参数（hyper）和模型配置（models）
- 重置所有超参数到默认值
- 测试各个模型端点连通性

#### 知识图谱 `/api/graph`
| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/graph/data` | GET | 获取当前会话完整图谱（vis-network 格式） |
| `/api/graph/query` | GET | 以某节点为中心获取子图 |
| `/api/graph/search` | GET | 按关键词搜索节点 |
| `/api/graph/stats` | GET | 图谱基本统计（节点数、边数） |
| `/api/graph/force_update` | POST | 手动触发知识图谱提取（调试用） |
| `/api/graph/clear` | POST | 清空当前会话图谱 |

#### Dreaming 主动整合 `/api/dreaming`
| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/dreaming/status` | GET | 查询 Dreaming 守护进程当前状态 |
| `/api/dreaming/trigger` | POST | 手动触发一次 Dreaming 整合循环（调试用） |

#### 其他
- `/api/upload/image`：图片上传（触发视觉模型描述）
- `/api/debug/prompt`：预览当前完整系统提示词
- `/api/debug/raw`：查看最近的模型原始输出
- `/api/topic/end`：通过 HTTP 手动结束话题

---

### 10. 数据库持久层 (Database)

**文件**: `models/database.py`

基于 **aiosqlite** 的异步 SQLite 持久化层，包含以下表：

| 表名 | 用途 |
|------|------|
| `sessions` | 会话元数据（标题、人设提示词、is_group、group_config、时间戳） |
| `chat_messages` | 完整聊天历史（用于 UI 回放），按会话隔离，含 `agent_id` 字段区分群聊发言者 |
| `memories` | STM/LTM 记忆条目，含 embedding BLOB 列 |
| `style_memories` | 风格记忆（AI 输出示例文本+权重） |
| `mid_term_memories` | MTM 热力池条目，含 embedding BLOB 列 |

支持从旧版（无 session_id）到新版（多会话）的自动迁移，以及启动时自动为缺失 embedding 的条目执行回填。

---

### 11. 风格记忆系统 (Style Memory)

风格记忆是一种特殊的记忆类型，存储**理想的 AI 输出示例**文本。这些示例在回复生成时以最高优先级注入系统提示的开头，指导回复模型模仿特定的写作风格、语气和表达习惯。

每条风格记忆包含示例文本和权重，支持 per-session 隔离。

---

### 12. 群聊多智能体 (Group Chat)

**文件**: `services/group_manager.py`

群聊系统支持将两个已有的 1-on-1 会话作为智能体引入，组成多智能体聊天室，每个智能体继承其源会话的人设与记忆。

**核心功能**：

#### 智能体路由
每条用户消息先经过路由判定，确定由哪个智能体（A / B / BOTH）回复：
- 消息明确指名某角色 → 由该角色回复
- 话题契合某角色专长/性格 → 由该角色回复
- 话题具有争议性或两角色都有独特见解 → 进入辩论模式（BOTH）

#### 辩论循环 (Debate Loop)
BOTH 模式下，两个智能体轮流发言，形成多轮辩论/讨论（最多 `group_debate_max_rounds` 轮，每轮间可配置延迟）。用户随时可通过 WebSocket 的 `interrupt_debate` 动作或发送新消息中断辩论。

#### 记忆回写 (Memory Sync-Back)
群聊话题结束后，系统将本次群聊产生的 LTM、MTM 和知识图谱三元组，以 `[群聊]` 前缀回写到每个智能体的源会话，确保群聊信息不会孤立在群聊会话中，而是同步更新各智能体的独立记忆库。

**配置项**（在群聊会话的 `group_config` JSON 中）：

| 字段 | 说明 |
|------|------|
| `agents[].id` | 智能体 ID（"A" 或 "B"） |
| `agents[].name` | 智能体显示名称（来自源会话标题） |
| `agents[].persona` | 人设提示词（来自源会话） |
| `agents[].source_session_id` | 源 1-on-1 会话 ID |
| `agents[].emoji` | 头像 emoji |
| `agents[].color` | 消息气泡颜色 |
| `debate_max_rounds` | 最大辩论轮数 |
| `debate_delay` | 轮间延迟秒数 |

---

### 13. 主动记忆整合 (Dreaming Service)

**文件**: `services/dreaming_service.py`

Dreaming Service 是一个后台守护进程，在用户**空闲一段时间**后自动触发，主动对现有记忆进行整合与优化——模拟人类睡眠中的记忆巩固过程。

**触发条件**：用户无任何交互超过 `dreaming_idle_threshold`（默认 60 秒）时，自动启动。用户重新活跃（发消息、打字）后，若整合正在进行则立即中断。

**整合流程**：

```
1. 收集当前会话的所有 MTM + LTM + STM 条目
2. 调用 memory_summarizer_model 分析三类操作：
   ├─ 合并 (merges)      : 内容重复的条目 → 合并为一条，更新 embedding
   ├─ 矛盾 (contradictions): 内容相互矛盾的条目对 → 通过 WebSocket 通知前端
   └─ 推理 (inferences)  : 基于现有记忆推导出的新信息 → 存入 STM 或 LTM
3. 通过 WebSocket 广播 dreaming_complete 事件，携带统计数据
```

**API 接口**：

- `GET /api/dreaming/status`：查询当前空闲时间、距离触发倒计时、是否正在整合等
- `POST /api/dreaming/trigger`：手动触发一次整合（调试用）

**开关**：通过 `dreaming_enabled` 超参数可随时开启/关闭。

---

## 五大模型角色说明

```
用户输入
  │
  ├─→ [记忆门控模型] 判断是否需要调用记忆？
  │     │ need_memory: true/false
  │     │
  │     ├─ true → 检索 STM + LTM + 语义向量检索 + GraphRAG 图谱关联
  │     └─ false → 仅使用近期 STM top-5 + 对话历史
  │
  ├─→ [话题判定模型] 新消息是否属于当前话题？（后台并行）
  │     │ related: true/false, confidence: 0~1
  │     └─ false → 静默切分话题 → 触发话题结束流程
  │
  ├─→ [视觉模型] 若用户发送图片 → 生成图片描述文本
  │
  └─→ [回复模型] 综合所有上下文生成最终回复
        │ 输入: 人设 + 风格记忆 + LTM + MTM + 语义记忆 + GraphRAG关联
        │       + 近期 STM + 深度 STM + 对话历史 + 表情包列表
        │ 输出: 结构化 JSON（segments + quotes）或流式文本
        │
        └─→ 流式/非流式推送给用户

话题结束时：
  └─→ [记忆总结模型]
        ├─ 提取记忆要点 + 重要度评分 → STM / LTM
        ├─ 生成话题摘要 + 关键词 → MTM 灌溉
        └─ 提取知识图谱三元组 → GraphService

空闲时 (Dreaming)：
  └─→ [记忆总结模型]
        ├─ 合并重复记忆条目
        ├─ 标记矛盾记忆对
        └─ 生成推理型新记忆
```

---

## 数据流与处理管线

### 一次完整的对话回复流程

1. **输入收集**：用户通过 WebSocket 发送消息，TopicManager 进入 COLLECTING 状态，启动等待计时器
2. **计时器到期**：进入 PROCESSING 状态
3. **记忆门控**：调用 Retrieval Gate Model 判断是否需要深度记忆
4. **上下文组装**：
   - 构建人设 prompt（LTM 条目）
   - 注入风格记忆示例
   - 若需要记忆：注入 MTM 摘要、语义检索结果、GraphRAG 图谱关联
   - 注入近期 STM 条目
   - 附加滚动对话历史
   - 附加可用表情包列表
5. **回复生成**：调用 Reply Model，流式推送增量或一次性推送完整回复
6. **回复持久化**：解析结构化 JSON，保存到 chat_messages 表

### 话题结束处理流程

1. **记忆总结**：调用 Memory Summarizer 提取对话要点并评估重要度
2. **记忆存储**：高重要度（≥70）→ LTM，其余 → STM
3. **MTM 灌溉**：生成话题摘要（TopicDigest），与现有 MTM 条目语义匹配合并或新建
4. **MTM 衰退**：所有活跃 MTM 条目热力 -5
5. **MTM 晋升检查**：高热力且高访问次数的条目自动晋升 LTM
6. **知识图谱更新**：提取实体关系三元组，合并入会话图谱
7. **群聊记忆回写**（仅群聊会话）：将 LTM/MTM/图谱同步回源会话

---

## 配置系统

**文件**: `app_config.py`

所有配置通过 JSON 文件 (`data/config.json`) 持久化，运行时可通过 REST API 动态修改，无需重启服务。

### 核心超参数

#### 通用
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input_wait_time` | `30` | 等待用户输入完成的秒数 |
| `max_stm_size` | `50` | STM 最大条目数 |
| `topic_relevancy_threshold` | `0.5` | 话题关联性判定阈值（0-1） |
| `ltm_importance_threshold` | `70` | 自动升入 LTM 的重要度阈值 |
| `topic_context_window` | `4` | 用于话题关联判定的最近 N 条消息数 |
| `conversation_context_max` | `20` | 注入回复模型的最大对话轮数 |
| `conversation_sticker_freq` | `0.15` | 建议模型使用表情包的频率提示 |

#### 中期记忆 (MTM)
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mtm_max_entries` | `50` | MTM 池最大活跃条目数 |
| `mtm_initial_heat` | `50` | 新建 MTM 条目初始热力值 |
| `mtm_heat_on_hit` | `20` | 命中时增加的热力值 |
| `mtm_decay_amount` | `5` | 每个话题结束时热力衰减量 |
| `mtm_promote_heat` | `80` | 触发晋升 LTM 的热力阈值 |
| `mtm_promote_access` | `5` | 触发晋升 LTM 所需的最低访问次数 |
| `mtm_summary_max_length` | `200` | MTM 摘要最大字符数 |
| `mtm_merge_threshold` | `0.25` | Jaccard 关键词重叠合并阈值（回退用） |

#### 向量检索
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `embedding_model_name` | `all-MiniLM-L6-v2` | Sentence Transformers 模型名称 |
| `mtm_vector_merge_threshold` | `0.75` | MTM 向量合并的余弦相似度阈值 |
| `semantic_retrieval_top_k` | `3` | 语义检索返回最大条数 |
| `semantic_retrieval_threshold` | `0.35` | 语义检索最低相似度 |
| `semantic_retrieval_enabled` | `true` | 向量检索总开关 |

#### 知识图谱 / GraphRAG
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `graphrag_enabled` | `true` | GraphRAG 融合检索总开关 |
| `graphrag_entity_min_len` | `2` | 图谱节点标签最短字符数 |
| `graphrag_max_hops` | `1` | 图谱邻域扩展跳数 |
| `graphrag_max_associations` | `8` | 回复时注入的最大关联三元组数 |

#### 群聊多智能体
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `group_debate_max_rounds` | `6` | 辩论最大轮数 |
| `group_debate_delay` | `1.5` | 辩论每轮间延迟秒数 |
| `group_default_agent_a_name` | `Agent A` | 默认智能体 A 名称 |
| `group_default_agent_b_name` | `Agent B` | 默认智能体 B 名称 |

#### 流式输出
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `streaming_enabled` | `true` | 流式输出总开关 |

#### 主动记忆整合 (Dreaming)
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `dreaming_enabled` | `true` | Dreaming Service 总开关 |
| `dreaming_idle_threshold` | `60` | 触发整合所需的空闲秒数 |

#### 人设注入
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `topic_persona_inject_freq` | `15` | 每 N 个话题注入一次人设提示 |

---

## 快速开始

### 环境要求

- Python 3.10+
- 约 300MB 磁盘空间（含 embedding 模型缓存）

### 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install fastapi uvicorn[standard] aiosqlite httpx pydantic \
            numpy sentence-transformers torch networkx
```

> **提示**：首次运行时会自动下载 `all-MiniLM-L6-v2` 模型（约 80MB）。如需离线使用，提前运行：
> ```python
> from sentence_transformers import SentenceTransformer
> SentenceTransformer("all-MiniLM-L6-v2")
> ```

### 启动服务

```bash
python main.py
```

服务默认监听 `http://localhost:8001`，打开浏览器访问即可。

### 配置模型

进入 Web 界面的**设置面板**，分别填写五个模型的：
- **API 端点**（OpenAI 兼容格式，如 `https://api.openai.com/v1`）
- **API Key**
- **模型名称**（如 `gpt-4o`、`gpt-4o-mini` 等）

> 最低配置：仅填写 **回复模型** 即可开始聊天；其他模型未配置时系统自动降级（关闭对应功能）。

### 创建群聊

1. 先创建至少两个普通（1-on-1）会话并与其聊天，建立各自的记忆和人设
2. 点击"新建群聊"，从下拉列表中选择两个已有会话作为智能体 A 和 B
3. 系统自动继承各源会话的人设与记忆，进入群聊模式

### 查看知识图谱

- 在右侧面板选择"知识图谱"标签页，即可查看当前会话的可视化图谱（基于 vis-network）
- 支持按节点名称搜索、点击节点展开邻域子图

### 查看 Dreaming 状态

通过 `GET /api/dreaming/status` 接口（或在开发者工具中调用）可实时查看：
- 当前空闲时间与触发倒计时
- 是否正在执行整合
- 最近一次整合的统计结果（合并数、矛盾数、推理数）

---

## 项目结构

```
.
├── main.py                     # 应用入口，FastAPI 实例与启动逻辑
├── app_config.py               # 全局配置管理（超参数 + 模型配置）
├── requirements.txt            # Python 依赖
│
├── models/
│   ├── schemas.py              # Pydantic 数据模型定义
│   └── database.py             # SQLite 异步持久化层
│
├── services/
│   ├── model_client.py         # 统一 LLM API 调用客户端（5 模型）
│   ├── memory_service.py       # 三层记忆系统 + MTM 热力池
│   ├── embedding_service.py    # 本地 Embedding 模型 + 向量计算
│   ├── graph_service.py        # NetworkX 知识图谱 + GraphRAG 服务
│   ├── topic_manager.py        # 核心状态机（话题管理 + 回复编排）
│   ├── group_manager.py        # 群聊多智能体编排服务
│   └── dreaming_service.py     # 主动记忆整合守护进程
│
├── api/
│   ├── routes.py               # REST API 路由
│   └── websocket.py            # WebSocket 实时通信
│
├── static/
│   ├── index.html              # 前端页面
│   ├── app.js                  # 前端逻辑
│   ├── style.css               # 样式表
│   └── uploads/                # 用户上传的图片
│
├── stickers/                   # 表情包资源目录（支持 png/gif/webp 等格式）
│
└── data/                       # 运行时数据（自动创建）
    ├── config.json             # 运行时配置文件
    ├── memory.db               # SQLite 数据库
    └── graphs/                 # 各会话的 GraphML 图谱文件
        └── {session_id}.graphml
```