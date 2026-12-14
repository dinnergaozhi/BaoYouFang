FROM python:3.12-slim

WORKDIR /app
COPY rerank_proxy.py /app/rerank_proxy.py

ENV PYTHONUNBUFFERED=1 \
    RERANK_UPSTREAM=https://agi.tongji.edu.cn \
    RERANK_MODEL=Qwen3-Reranker \
    RERANK_PROXY_HOST=0.0.0.0 \
    RERANK_PROXY_PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=5s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=3).status==200 else 1)"

CMD ["python", "/app/rerank_proxy.py"]
