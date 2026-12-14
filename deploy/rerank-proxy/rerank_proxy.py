"""rerank 适配代理：把 Milvus vllm provider 的请求转成同济网关的格式。

背景（均已实测）：
  - Milvus 请求 {endpoint}/rerank，请求体只有 {"documents": [...], "query": "..."}，没有 model 字段。
  - 同济网关 https://agi.tongji.edu.cn/v1/rerank 要求 model 必填，且只认 "Qwen3-Reranker"，
    缺 model 直接 400；/rerank（不带 /v1）是 405。

本代理做的事：
  1. 接收 POST /rerank（以及 /v1/rerank）
  2. 补上 model 字段（可从上游取 API key 头透传，也可在此注入）
  3. 转发到上游 {UPSTREAM}/v1/rerank
  4. 把上游的 {"results":[{index,relevance_score,document}]} 原样返回
     （Cohere/vLLM 兼容格式，Milvus 可直接解析）

用法：
  RERANK_UPSTREAM=https://agi.tongji.edu.cn RERANK_MODEL=Qwen3-Reranker \
  RERANK_API_KEY=sk-xxx python rerank_proxy.py
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.getenv("RERANK_UPSTREAM", "https://agi.tongji.edu.cn").rstrip("/")
MODEL = os.getenv("RERANK_MODEL", "Qwen3-Reranker")
API_KEY = os.getenv("RERANK_API_KEY", "")
HOST = os.getenv("RERANK_PROXY_HOST", "0.0.0.0")
PORT = int(os.getenv("RERANK_PROXY_PORT", "8000"))
TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "30"))


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, payload: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        # 供健康检查使用
        if self.path.rstrip("/") in ("/healthz", "/health", ""):
            self._send(200, b'{"status":"ok"}')
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self) -> None:
        path = self.path.rstrip("/")
        if not (path.endswith("/rerank")):
            self._send(404, b'{"error":"not found, use /rerank"}')
            return

        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:
            log(f"[proxy] bad request: {e}")
            self._send(400, b'{"error":"invalid json"}')
            return

        # Milvus 发来的 documents 可能是字符串列表，也可能带 text 字段，统一成字符串列表
        docs = body.get("documents") or []
        if docs and isinstance(docs[0], dict):
            docs = [d.get("text", "") for d in docs]

        payload = {"model": MODEL, "query": body.get("query", ""), "documents": docs}
        if "top_n" in body:
            payload["top_n"] = body["top_n"]

        log(f"[proxy] -> {UPSTREAM}/v1/rerank model={MODEL} docs={len(docs)}")

        req = urllib.request.Request(
            f"{UPSTREAM}/v1/rerank",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        req.add_header("Content-Type", "application/json")
        # 优先用调用方透传的 key，其次用环境变量里配置的
        auth = self.headers.get("Authorization")
        if auth:
            req.add_header("Authorization", auth)
        elif API_KEY:
            req.add_header("Authorization", f"Bearer {API_KEY}")

        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
            log(f"[proxy] <- {len(data)} bytes")
            self._send(200, data)
        except urllib.error.HTTPError as e:
            detail = e.read()[:500]
            log(f"[proxy] <- upstream HTTP {e.code}: {detail!r}")
            self._send(e.code, detail)
        except Exception as e:
            log(f"[proxy] <- upstream error: {type(e).__name__} {e}")
            self._send(502, json.dumps({"error": str(e)}).encode())

    def log_message(self, *a) -> None:
        pass


if __name__ == "__main__":
    log(f"[proxy] listening on {HOST}:{PORT} -> {UPSTREAM}/v1/rerank (model={MODEL})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
