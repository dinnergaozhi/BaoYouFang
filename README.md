# 保有方｜智能保险顾问与保险商城

一个基于 React、FastAPI 和 LangGraph 的保险商城课程项目。智能客服可以识别保险咨询、理赔、人工服务和闲聊等意图；保险咨询工作流支持查询候选产品，并通过 RAG 检索保险条款。

> 项目按学习和演示场景搭建。运行完整功能需要自行配置模型服务、数据库、Milvus 和对应的密钥；仓库不包含保险条款 PDF、向量数据或服务凭据。

模型都来源于同济大学本地部署的模型，可以换成本地或云模型。

## 功能概览

- **保险商城前端**：React、TypeScript、Vite 和 Ant Design。
- **智能客服 API**：FastAPI 提供产品查询、会话管理和 SSE 流式对话接口。
- **多工作流客服**：LangGraph 根据意图分发至保险咨询、闲聊、理赔、人工服务或兜底流程。
- **产品与条款检索**：PostgreSQL 保存业务数据和条款父块；Milvus 使用稠密与 BM25 混合检索，再通过 reranker 重排。
- **条款知识库构建**：MinerU 解析 PDF，模型整理文本，再切分并写入 Milvus 和 PostgreSQL。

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

健康检查：<http://127.0.0.1:8001/healthy>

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
3. 启动 PostgreSQL、Milvus 和 rerank-proxy，并确认后端 `agent-service/.env` 中的 MinerU、聊天模型和 Embedding 配置有效。
4. 在仓库根目录运行：

```powershell
Set-Location agent-service
uv run --project .. python -m app.scripts.ingest_rag
```

导入脚本会读取数据库中的产品记录，解析对应条款文件并写入知识库。`data/` 已被 Git 忽略；条款 PDF 和生成的数据需要在本地准备。

## 主要 API

后端默认监听 `http://127.0.0.1:8001`，Swagger 文档可查看完整请求与响应格式。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthy` | 健康检查 |
| `GET` | `/api/v1/products` | 查询产品，可使用 `category` 筛选 |
| `GET` | `/api/v1/products/candidates` | 按类别和最低保费查询候选产品 |
| `POST` | `/api/v1/chat-threads` | 创建会话 |
| `GET` | `/api/v1/chat-threads` | 查询用户会话 |
| `GET` | `/api/v1/chat-threads/{thread_id}/messages` | 查询会话历史 |
| `PATCH` | `/api/v1/chat-threads/{thread_id}` | 修改会话标题 |
| `DELETE` | `/api/v1/chat-threads/{thread_id}` | 删除会话 |
| `POST` | `/api/v1/chat` | 发送消息并接收 SSE 流式回复 |

会话相关接口需要 `x-user-id` 请求头。聊天请求包含 `thread_id` 和 `message`，具体字段及错误响应以 `/docs` 为准。

## 常见问题

- **后端启动时报环境变量缺失**：检查 `agent-service/.env`，确认必需的模型、MinerU 和 Embedding 配置已填写。
- **Milvus 容器无法启动**：确认已按 `deploy/milvus/README.md` 准备被 Compose 挂载的 `deploy/milvus/milvus.yaml`。
- **数据库连接失败**：确认 PostgreSQL 容器健康，并检查后端 `DB_*` 与 Compose 的 `POSTGRES_*` 配置一致。
- **条款导入时报文件不存在**：确认 PDF 位于 `agent-service/data/kb/`，且文件名与产品记录的 `clause_name` 一致。
- **条款问答没有检索结果**：确认已运行导入脚本、Milvus 中存在 `insurance_collection`，并检查产品 ID 与条款数据对应。

## 许可证

保有方基于 Anxin-Insurance（安心保）二次开发，沿用 [MIT 许可证](LICENSE)。原作版权归 Zhiyi Zheng 所有，修改部分由 dinnergaozhi 署名。
