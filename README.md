# 保有方｜在线保险商城与智能保险顾问

## 项目介绍

**保有方**是面向个人和家庭的在线保险商城，提供医疗险、重疾险、寿险和意外险等产品。用户可以按险种浏览在售产品、查看保障亮点，也可以向智能保险顾问说明预算和保障需求，获取产品组合建议，确认后保存为个人保险方案。

为家人挑选医疗险时，用户往往需要在多份合同中逐项核对等待期、免赔额和免责情形。保有方将**产品筛选、条款核对和方案确认**放在同一段对话中。用户拿到推荐列表后，可以直接问「第二款的等待期有多长？」再追问「那第一款呢？」。顾问根据推荐顺序定位产品，分别检索对应合同，并在回答中附上可展开的条款原文，方便用户核对差异后再做选择。

智能顾问采用 LangGraph 编排多轮对话，按用户意图分配处理流程。产品推荐查询商城在售数据，保障责任解释通过 RAG 检索条款，方案保存需经用户确认。涉及理赔时，顾问区分办理流程与具体产品的赔付条件，提供申请指引或条款依据。

[个人贡献](#个人贡献) · [系统架构](#系统架构) · [评测结果](#评测结果) · [本地启动](#环境准备) · [接口文档](#主要-api)

## 个人贡献

我主要负责多轮咨询工作流、条款检索与引用校验、前端来源展示及自动化评测。在 **72 个会话、156 轮对话**的合成条款专项评测中，历史证据复用将条款工具调用从 150 次降至 118 次（**减少 21.33%**），两组有效联合通过率均为 **91.67%**。

| 工程问题 | 实现与设计取舍 | 关键代码 |
| --- | --- | --- |
| 用户用「第二款」「刚才那款」追问，容易指向错误产品 | 按会话维护有序推荐列表和当前产品 ID，区分切换产品与切换话题。确定产品后再进入条款检索 | [产品记忆](agent-service/app/agents/memory/products.py) · [意图路由](agent-service/app/agents/workflows/router_e121.py) |
| 连续追问会重复检索，直接沿用上轮答案又可能引用过期条款 | 复用历史原文片段，按产品、文档、文件指纹和主题筛选。用户要求重查、涉及个案赔付或证据不足时重新检索 | [复用策略](agent-service/app/agents/memory/evidence.py) · [E2 工作流](agent-service/app/agents/workflows/graph_e2.py) |
| 模型可能生成不存在的引用，用户也难以核对出处 | 逐条检查回答中的引用 ID 是否属于本次证据集，由后端组装引用。前端展示产品编号、文件指纹、章节和原文，并提示回复流异常中断 | [引用校验](agent-service/app/agents/evidence.py) · [来源详情](frontend/src/AdvisorPage.tsx) · [SSE 客户端](frontend/src/api.ts) |
| 仅看回答文本，难以判断系统是否跳过了必要检索 | 在固定会话上回放不同工作流，用规则检查调用轨迹与引用来源，再由模型评判回答语义，分别统计复用、重查和联合通过情况 | [评测执行器](agent-service/evals/runner.py) · [语义评判](agent-service/evals/judge.py) |

## 系统架构

前端通过 FastAPI 获取产品和会话数据，通过 SSE 接收回答、条款来源和方案确认请求。LangGraph 按意图分流，条款工作流单独处理产品定位、检索和引用校验。

```mermaid
flowchart LR
    UI["React · TypeScript"] <-->|HTTP / SSE| API["FastAPI"]
    API --> DB[("PostgreSQL<br/>产品、会话、方案")]
    API --> G["LangGraph 意图路由"]
    G --> A["产品推荐与方案确认"]
    G --> B["理赔指引、人工服务与闲聊"]
    G --> C["条款问答 · E2.1"]
    C --> M{"历史原文可复用？"}
    M -->|是| V["生成回答并校验引用"]
    M -->|否| R["Milvus 混合检索与重排"]
    R --> V
    V -->|复用证据不足| R
    V -->|新检索后输出为空或校验失败| F["用同一批证据修复一次"]
```

- **知识库构建**：MinerU 解析条款 PDF，按章节切分父子块。Milvus 对子块执行稠密向量与 BM25 混合检索，重排后从 PostgreSQL 取回父块原文。文件 SHA-256 用于识别内容变化。
- **方案确认**：LangGraph 通过 PostgreSQL 保存会话检查点。保存方案前暂停工作流，用户在同一会话确认或取消后继续执行。方案状态仅用于演示，不涉及支付、出单或实际理赔审核。

### 多轮追问示例

假设顾问已推荐两款产品，且第二款的条款已入库。以下示例展示 E2 和 E2.1 如何决定何时重新检索。

| 用户输入 | 系统处理 |
| --- | --- |
| 「第二款的等待期是多久？」 | 从推荐列表解析产品 ID，限定产品和条款文件检索，返回带原文引用的回答。 |
| 「再说一遍刚才的等待期。」 | 核对产品、文件指纹和主题。符合条件时复用上轮原文，重新生成并校验引用。 |
| 「那第一款呢？」 | 切换到第一款产品并重新检索，避免沿用第二款的条款。 |

## 评测结果

在同一组 [合成条款测试用例](agent-service/evals/preview_v2.md) 上，对比 E1.2.1、加入历史证据复用的 E2 和优化回答生成的 E2.1。三组使用相同的业务模型和语义裁判，各运行一次。有效联合通过要求回答语义和执行流程均通过检查。

| 指标 | E1.2.1 基线 | E2 | E2.1 |
| --- | ---: | ---: | ---: |
| 可核验复用轮次 | 0 / 36 | 32 / 36 | 34 / 36 |
| 必要重查轮次 | 42 / 42 | 42 / 42 | 42 / 42 |
| 条款工具调用次数 | 150 | 118 | 116 |
| 总 Token 消耗 | 649,380 | 584,926 | 539,567 |
| 业务模型调用次数 | 315 | 318 | 315 |
| 中位耗时 | 4.403 秒 | 4.728 秒 | 4.380 秒 |
| 有效联合通过轮次 | 143 / 156 | 143 / 156 | 148 / 156 |

E2 在 36 个复用目标中有 4 轮重新检索，其中 2 轮主题重合度低，2 轮在生成阶段发现证据不足。总 Token 消耗下降 9.93%，但业务模型多调用了 3 次，中位耗时增加 0.325 秒。E2.1 的有效联合通过率为 94.87%，总 Token 较 E2 下降 7.75%。结果仅反映本次专项评测，无法据此推断线上延迟或真实业务准确率。

[完整评测记录与复现条件](agent-service/evals/README_v2.md#专项实测结果) · [评测数据集](agent-service/evals/datasets/insurance_v2.jsonl) · [基线与裁判说明](agent-service/evals/README.md)

## 工作流版本

FastAPI 默认加载 D1。要体验上述多轮条款问答，请按[工作流配置](#切换演示工作流)启用 E2.1 并[构建条款知识库](#构建保险条款知识库)。评测执行器通过独立的 `--factory` 参数选择版本。切换演示版本不会修改评测工厂。

| 版本 | 主要改进 |
|---|---|
| B / C | LangChain 单 Agent，先加入产品名称与 ID 解析，再加入按会话隔离的结构化产品记忆 |
| D1 / D2 | LangGraph 分流业务，进一步区分理赔流程与产品责任，独立判断风险并记录意图混淆矩阵 |
| E1 / E1.1 | 独立条款工作流，明确产品后执行检索，再加入查询改写、证据筛选、补检和推荐名单回写 |
| E1.2 / E1.2.1 | 多轮产品回指、区分换产品与换主题、路由输出校验、异常恢复与追踪 |
| E2 | 按产品、文档版本和主题复用历史原文，证据不足时重新检索，并核验最终引用链 |
| [E2.1](agent-service/evals/README_v2.md#e21-条款回答生成) | 明确目录与条款绑定、区分规则咨询和个案判断、映射短引用标签、有限重试无效输出 |

## 技术栈

| 部分 | 技术 |
| --- | --- |
| 前端 | React、TypeScript、Vite、Ant Design、Nginx |
| 后端 | Python 3.10+、FastAPI、SQLAlchemy、Pydantic Settings |
| Agent | LangChain、LangGraph、DeepSeek 兼容模型接口 |
| 数据库 | PostgreSQL、LangGraph Postgres Checkpointer |
| RAG | Milvus、Qwen embedding、MinerU、rerank-proxy |
| 基础设施 | Docker Compose |

## 项目结构

```text
.
├── agent-service/
│   ├── app/
│   │   ├── agents/          # 意图路由、工作流和 Agent 工具
│   │   ├── modules/         # 产品、会话和聊天 API
│   │   ├── rag/             # 条款检索与入库管线
│   │   └── scripts/         # 知识库导入脚本
│   ├── evals/               # 对照评测、数据集和语义裁判
│   ├── tests/               # 接口与工作流回归测试
│   └── data/kb/             # 本地保险条款 PDF（需自行准备）
├── deploy/
│   ├── docker-compose.yml   # PostgreSQL、Milvus、MinIO、etcd、Attu、rerank-proxy
│   ├── postgres/init/       # PostgreSQL 初始化 SQL
│   ├── milvus/              # Milvus 配置说明和示例
│   └── rerank-proxy/        # Rerank API 适配代理
├── frontend/                # React 前端
├── pyproject.toml           # Python 依赖
└── uv.lock                  # Python 依赖锁定文件
```

## 环境准备

需要准备：

- Python 3.10 或更高版本，以及 [uv](https://docs.astral.sh/uv/)。
- Node.js 20 或更高版本，以及 npm。
- Docker 和 Docker Compose。
- 可用的 DeepSeek 兼容聊天模型、Embedding API、MinerU API，以及 reranker API 凭据。

### 配置后端环境变量

后端从 `agent-service/.env` 读取配置。创建该文件并填写你自己的值；不要把含真实凭据的 `agent-service/.env` 提交到公开仓库。

```dotenv
APP_NAME=保有方
JWT_SECRETE=替换为独立生成的随机密钥
APP_HOST=127.0.0.1
APP_PORT=8001
# 演示使用 E2.1，删除此行后默认使用 D1
AGENT_WORKFLOW=e2.1
APP_DEBUG=true

# 聊天模型
DEEPSEEK_API_KEY=替换为你的模型密钥
CHAT_MODEL=DeepSeek-V4.1-Flash
BASE_URL=https://agi.tongji.edu.cn/v1

# RAG 与条款解析
MINERU_TOKEN=替换为你的MinerU令牌
EMBEDDING_API_KEY=替换为你的Embedding密钥
EMBEDDING_MODEL=Qwen3-Embedding
EMBEDDING_BASE_URL=https://agi.tongji.edu.cn/v1
MILVUS_HOST=localhost
MILVUS_PORT=19530
RERANKER_BASE_URL=http://rerank-proxy:8000
RERANKER_MODEL=Qwen3-Reranker
RERANKER_API_KEY=替换为你的Reranker密钥
RERANKER_CREDENTIAL=reranker_apikey

# PostgreSQL；与 Compose 中的数据库配置保持一致
DB_HOST=localhost
DB_PORT=5432
DB_NAME=insurance
DB_USER=insurance
DB_PASSWORD=替换为你的数据库密码
```

`APP_NAME`、`DEEPSEEK_API_KEY`、`MINERU_TOKEN` 和 `EMBEDDING_API_KEY` 需要配置。模型名称、API 地址和其他设置可按实际服务调整。`DB_PASSWORD` 必须与 Compose 的 `POSTGRES_PASSWORD` 一致。请用 `python -c "import secrets; print(secrets.token_hex(32))"` 生成 `JWT_SECRETE`，仅保存在本地。

### 配置 Compose 环境

Compose 使用 `deploy/.env` 配置服务端口、数据库密码和 reranker 凭据。请按需创建该文件，例如：

```dotenv
POSTGRES_DB=insurance
POSTGRES_USER=insurance
POSTGRES_PASSWORD=替换为你的数据库密码
POSTGRES_PORT=5432
MINIO_ROOT_PASSWORD=替换为独立的MinIO强密码

RERANK_UPSTREAM=https://agi.tongji.edu.cn
RERANKER_MODEL=Qwen3-Reranker
RERANKER_API_KEY=替换为你的Reranker密钥
```

`deploy/docker-compose.yml` 会挂载 `deploy/milvus/milvus.yaml`。该文件因可能包含凭据而不纳入版本控制；首次启动前，请参考 [`deploy/milvus/README.md`](deploy/milvus/README.md)，准备本地 Milvus 配置并配置 reranker 凭据。配置中的 reranker 模型凭据名称应与 `RERANKER_CREDENTIAL` 一致。

## 本地开发启动

### 1. 启动依赖服务

在仓库根目录执行：

```powershell
docker compose --env-file deploy/.env -f deploy/docker-compose.yml up -d
```

第一次启动 PostgreSQL 时，Compose 会运行 `deploy/postgres/init/` 中的 SQL，创建业务表、Agent 表和演示产品数据。PostgreSQL 数据保存在 Docker volume 中；已有数据卷时，初始化 SQL 不会再次执行。

### 2. 安装 Python 依赖并启动后端

在仓库根目录执行：

```powershell
uv sync
Set-Location agent-service
uv run --project .. uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

后端 API 文档：<http://127.0.0.1:8001/docs>

健康检查：<http://127.0.0.1:8001/health>

#### 切换演示工作流

修改 `agent-service/.env` 中的 `AGENT_WORKFLOW`，重启后端后访问 [就绪检查](http://127.0.0.1:8001/ready)。例如 `{"status":"ready","workflow":"e2.1"}` 表示服务已加载 E2.1。进程环境变量优先于文件配置。版本名不区分大小写，未知值会阻止启动。

| 配置值 | FastAPI 聊天工作流 |
|---|---|
| `d1` | 默认编排 |
| `e2` | 使用结构化产品记忆和历史条款证据复用 |
| `e2.1` | 在 E2 基础上增加目录绑定提示、短引用和回答修复 |

所有版本都使用现有聊天接口、会话存储和方案确认流程。切换前先完成待确认方案，切换后新建会话，避免旧版本的检查点影响演示。演示 E2.1 时可在同一会话先问“太保福有余2025的等待期是多少？”，再问“请复述刚才的等待期”。符合复用条件时无需重新检索，回答仍带条款引用。就绪检查不验证模型服务或条款索引，需按下文准备知识库。

### 3. 安装前端依赖并启动前端

另开终端，在仓库根目录执行：

```powershell
Set-Location frontend
npm ci
npm run dev
```

打开 <http://localhost:5173>。Vite 默认把 `/api` 请求代理到 `http://127.0.0.1:8001`。如后端地址不同，可在 `frontend/.env.local` 中设置：

```dotenv
VITE_BACKEND_HOST=127.0.0.1
VITE_BACKEND_PORT=8001
```

## 构建保险条款知识库

1. 准备有权使用的保险产品条款 PDF，放入 `agent-service/data/kb/`。
2. 确认 PDF 文件名与 PostgreSQL `products` 表中对应产品的 `clause_name` 完全一致。
3. 启动 PostgreSQL、Milvus、重排服务及 Ollama（qwen3-embedding:0.6b），检查 `agent-service/.env` 中的 MinerU 和模型配置。
   已有数据库先执行 [版本字段迁移](deploy/postgres/migrate-clause-version.sql)，并在 `.env` 中将 `OLLAMA_COLLECTION` 设为新的集合名，例如 `insurance_ollama_v2`。新集合包含文档标识和版本字段。导入会替换对应产品的旧父块，建议先备份数据库并在维护窗口执行。
4. 在仓库根目录运行：

```powershell
Set-Location agent-service
uv run --project .. python -m app.scripts.ingest_rag_ollama
```

导入后重启服务，保留运行环境中的同一批 PDF。查询时会校验产品 ID、文件名和 PDF 的 SHA-256 指纹。指纹标识文件内容，不等同于合同备案版本。旧块缺少版本、文件被替换或无法读取时，系统不会据此作答。更新 PDF 后需要重新导入。当前只提供解析原文和章节，未采集页码。

导入脚本会读取数据库中的产品记录，解析对应条款文件并写入知识库。`data/` 已被 Git 忽略；条款 PDF 和生成的数据需要在本地准备。

## 主要 API

后端默认监听 `http://127.0.0.1:8001`，Swagger 文档可查看完整请求与响应格式。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 进程存活 |
| `GET` | `/ready` | Agent 已初始化，业务库和检查点库可查询，失败返回 503 |
| `POST` | `/api/v1/auth/register` | 注册 |
| `POST` | `/api/v1/auth/login` | 获取 access_token |
| `GET` | `/api/v1/auth/me` | 当前用户 |
| `GET` | `/api/v1/insurance-plans/{plan_id}` | 当前用户的方案和产品明细 |
| `PATCH` | `/api/v1/insurance-plans/{plan_id}/items/{item_id}/insured` | 标记方案明细已投保并返回最新方案 |
| `GET` | `/api/v1/products` | 查询产品，可使用 `category` 筛选 |
| `GET` | `/api/v1/products/candidates` | 按类别和最低保费查询候选产品 |
| `POST` | `/api/v1/chat-threads` | 创建会话 |
| `GET` | `/api/v1/chat-threads` | 查询用户会话 |
| `GET` | `/api/v1/chat-threads/{thread_id}/messages` | 查询会话历史 |
| `PATCH` | `/api/v1/chat-threads/{thread_id}` | 修改会话标题 |
| `DELETE` | `/api/v1/chat-threads/{thread_id}` | 删除会话 |
| `POST` | `/api/v1/chat` | 发送消息并接收 SSE 流式回复 |

## 双用户演示与回归测试

1. 访问 `/health` 和 `/ready`。后者最长等待 3 秒，检查两条数据库连接，不调用外部模型或向量检索。使用 SOCKS 代理时，启动命令可改用 `uv run --project .. --with socksio uvicorn app.main:app --port 8001`。
2. 通过前端注册并登录 A、B 两个账号，分别使用普通窗口和隐私窗口。直接调接口时，创建会话、聊天和操作方案都要传 `Authorization: Bearer <access_token>`，令牌来自登录响应。
3. A 创建会话，从产品列表接口选择两个在售产品 ID。向 `POST /api/v1/chat` 提交 `{"thread_id":"<会话 UUID>","message":"保存方案 1,2"}`，把示例编号换成实际 ID。收到 `interrupt` 后，用同一个会话提交 `{"thread_id":"<会话 UUID>","decision":{"action":"approve"}}`。取消时改用 `{"action":"reject","reject_reason":"稍后再选"}` 作为 decision。
4. 从 `additional_info.plan_items` 对应的事件数据中取得每项的 `plan_id` 和 `id`。用 A 查询方案，再依次 PATCH 两个明细，方案状态应从 uninsured 变为 applying，最后变为 insured。此操作只更新演示记录，不付款、不出单。
5. B 使用 A 的会话 ID 读取历史、发消息、改名或删除，使用 A 的方案 ID 查询或标记明细，均应收到 HTTP 404。A 再次查询确认记录未被修改。

聊天请求的 message 与 decision 必须二选一，格式错误返回 422，确认状态冲突返回 409。建立流前的错误返回 HTTP JSON。流中 message 是文本，additional_info 是结构化信息，interrupt 表示等待确认。成功以 done 结束，空回复会补一条提示。流中失败以 error 结束，读取到 EOF 仍无结束事件时视为连接中断。

在仓库根目录运行以下命令。测试需要后端配置，使用 SQLite 内存库和模拟 Agent，不写入业务库，不验证真实令牌签发、PostgreSQL 行锁或外部模型。

```powershell
Set-Location agent-service
uv run --project .. python -m unittest discover -s tests -v
```

## 常见问题

- **后端启动时报环境变量缺失**：检查 `agent-service/.env`，确认必需的模型、MinerU 和 Embedding 配置已填写。
- **Milvus 容器无法启动**：确认已按 `deploy/milvus/README.md` 准备被 Compose 挂载的 `deploy/milvus/milvus.yaml`。
- **数据库连接失败**：确认 PostgreSQL 容器健康，并检查后端 `DB_*` 与 Compose 的 `POSTGRES_*` 配置一致。
- **条款导入时报文件不存在**：确认 PDF 位于 `agent-service/data/kb/`，且文件名与产品记录的 `clause_name` 一致。
- **条款问答没有检索结果**：确认已运行导入脚本、Milvus 中存在配置的 `OLLAMA_COLLECTION`，并检查产品 ID 与条款数据对应。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
