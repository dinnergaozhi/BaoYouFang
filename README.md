# 保有方｜智能保险顾问与保险商城

一个基于 React、FastAPI 和 LangGraph 的保险商城课程项目。智能客服可以识别保险咨询、理赔、人工服务和闲聊等意图；保险咨询工作流支持查询候选产品，并通过 RAG 检索保险条款。

> 项目按学习和演示场景搭建。运行完整功能需要自行配置模型服务、数据库、Milvus 和对应的密钥；仓库不包含保险条款 PDF、向量数据或服务凭据。

模型都来源于同济大学本地部署的模型，可以换成本地或云模型。

## Agent 实验与评测

FastAPI 默认使用 D1 编排。E2 通过评测执行器显式选择，保留原有服务入口。各版本的工厂、评测方法和结果见 [v2 实验指南](agent-service/evals/README_v2.md) 和 [v1 基线与裁判说明](agent-service/evals/README.md)。

| 版本 | 主要改进 |
|---|---|
| B / C | LangChain 单 Agent，先加入产品名称与 ID 解析，再加入按会话隔离的结构化产品记忆 |
| D1 / D2 | LangGraph 分流业务，进一步区分理赔流程与产品责任，独立判断风险并记录意图混淆矩阵 |
| E1 / E1.1 | 独立条款工作流，明确产品后执行检索，再加入查询改写、证据筛选、补检和推荐名单回写 |
| E1.2 / E1.2.1 | 多轮产品回指、区分换产品与换主题、路由输出校验、异常恢复与追踪 |
| E2 | 按产品、文档版本和主题复用历史原文，证据不足时重新检索，并核验最终引用链 |

在 v2 的 E2 专项单轮对照中，E2 成功复用 32/36 轮，条款工具调用从 150 次降至 118 次，两组有效联合通过率均为 91.67%。[查看完整对照及限制](agent-service/evals/README_v2.md#专项实测结果)。

## 功能概览

- **保险商城前端**：React、TypeScript、Vite 和 Ant Design。
- **智能客服 API**：FastAPI 提供产品查询、会话管理和 SSE 流式对话接口。
- **多工作流客服**：LangGraph 根据意图分发至保险咨询、闲聊、理赔、人工服务或兜底流程。
- **产品与条款检索**：PostgreSQL 保存业务数据和条款父块；Milvus 使用稠密与 BM25 混合检索，再通过 reranker 重排。
- **条款知识库构建**：直接切分 MinerU 解析的 PDF 正文，保留章节与文件版本，写入 Milvus 和 PostgreSQL。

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
│   ├── notes/               # 课程学习笔记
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

保有方基于 Anxin-Insurance（安心保）二次开发，沿用 [MIT 许可证](LICENSE)。原作版权归 Zhiyi Zheng 所有，修改部分由 dinnergaozhi 署名。
