# Milvus + Reranker 配置说明

当前链路：

```text
agent-service / pymilvus
        │  search(ranker=Function(provider="vllm", endpoint="http://rerank-proxy:8000"))
        ▼
    hm-milvus (v3.0.0)
        │  POST http://rerank-proxy:8000/rerank
        │  body: {"documents": [...], "query": "..."}   ← 没有 model 字段
        ▼
  hm-rerank-proxy (deploy/rerank-proxy)
        │  补 model=Qwen3-Reranker，路径改写为 /v1/rerank
        ▼
  https://agi.tongji.edu.cn/v1/rerank  (Qwen3-Reranker)
```

## 为什么需要 rerank-proxy

Milvus v3.0.0 的 `vllm` provider 与同济网关有三处不兼容（均已实测）：

| 差异点 | Milvus 的行为 | 同济网关的要求 |
|---|---|---|
| 路径 | 请求 `{endpoint}/rerank` | 只认 `/v1/rerank`，`/rerank` 返回 405 |
| `model` 字段 | 请求体**不含** model（传了 `model_name` 也不发） | 必填，缺失返回 400 `model 不能为空` |
| 模型名 | — | 只认 `Qwen3-Reranker`；返回里的 `Qwen3-Reranker-8B` 会报「无效的模型」 |

代理只做两件事：补 `model`、把 `/rerank` 改写成 `/v1/rerank`。上游返回的
`{"results":[{"index","relevance_score","document"}]}` 是 Cohere/vLLM 兼容格式，Milvus 可直接解析。

## milvus.yaml 的改法

Milvus 的配置**不能**通过挂载 `user.yaml` 生效（v2.x/3.x 不认那个格式）。
本项目采用「整份覆盖 `/milvus/configs/milvus.yaml`」：

```yaml
volumes:
  - milvus_data:/var/lib/milvus
  - ./milvus/milvus.yaml:/milvus/configs/milvus.yaml:ro
```

### 为什么不能追加

`milvus.yaml` 里本来就有 `function:` 段（含 `model` / `textEmbedding` / `rerank` / `analyzer`）。
YAML 里重复的顶层键会**后者覆盖前者**，往文件末尾追加一个 `function:` 段会把
`function.model.requestTimeout` 和整个 `textEmbedding` 段**静默干掉**，embedding 也会受影响。

所以：**必须原地修改，改完检查 `grep -c '^function:' milvus.yaml` 必须等于 1。**

### 需要改的两处

```yaml
credential:
  reranker_apikey:
    apikey: sk-xxx          # 你的 reranker API key

function:
  rerank:
    model:
      providers:
        vllm:
          credential: reranker_apikey
          enable: true
```

## milvus.yaml 不入库

`deploy/milvus/milvus.yaml` 是从镜像导出的完整配置（约 114KB），含明文 key，已加入 `.gitignore`。
重建时按下面步骤生成。

## 重建步骤

```bash
cd deploy   # 从仓库根目录进入部署目录

# 1. 从当前容器导出基线（升级镜像后必须重做，基线会变）
docker cp hm-milvus:/milvus/configs/milvus.yaml ./milvus/milvus.yaml

# 2. 原地改上面「需要改的两处」（不要追加到文件末尾）

# 3. 校验：顶层 function 段只能有一个
grep -c '^function:' ./milvus/milvus.yaml   # 必须是 1

# 4. 重建
docker compose up -d --build rerank-proxy milvus
docker exec hm-milvus grep -n reranker_apikey /milvus/configs/milvus.yaml
```

## 其它已验证的 v3.0.0 事实

| 项 | 结论 |
|---|---|
| rerank 可用 provider | `cohere` / `huggingface` / `siliconflow` / `tei` / `vllm` / `voyageai` |
| `ali` / `dashscope` 作为 rerank provider | **不存在**，会报 provider 不支持 |
| `credential` 参数 | 只能填 `milvus.yaml` 里定义的**凭证名**；直接填 key 值会报错。生效后表现为 `Authorization: Bearer <key>` |
| 容器访问宿主机 | `host.docker.internal` 默认不存在，需 `extra_hosts`；WSL 的 `host-gateway`（172.31.192.1）实测不通，要用 docker0 的 `172.17.0.1` |

## 调用示例

```python
from pymilvus import Function, FunctionType
from app.core.config import settings

ranker = Function(
    name="tongji_rerank",
    input_field_names=["content"],          # collection 里的 VARCHAR 字段
    function_type=FunctionType.RERANK,
    params={
        "reranker": "model",
        "provider": "vllm",
        "endpoint": settings.rag.reranker_endpoint,      # http://rerank-proxy:8000
        "queries": [query_text],                          # 数量必须与 data 中向量数一致
        "credential": settings.rag.reranker_credential,   # "reranker_apikey"
        "max_client_batch_size": 32,
    },
)
results = client.search(
    collection_name="my_collection_1",
    data=[query_vector],
    anns_field="dense",
    limit=5,
    output_fields=["content"],
    ranker=ranker,
    consistency_level="Bounded",
)
```
