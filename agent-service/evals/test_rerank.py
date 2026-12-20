import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from app.infra.rerank import native_rerank_url, rerank_candidates


class TestRerank(unittest.IsolatedAsyncioTestCase):
    def test_endpoint_selection(self):
        url = "https://example.org/api/v1/services/rerank/text-rerank/text-rerank"
        for config in [url, url + "/", "https://example.org/compatible-mode/v1"]:
            self.assertEqual(native_rerank_url(config), url)
        self.assertIsNone(native_rerank_url("http://rerank-proxy:8000"))

    async def test_native_ranking_and_fallback(self):
        docs = [SimpleNamespace(page_content=x) for x in ["汽车", "住院医疗"]]
        cfg = SimpleNamespace(reranker_base_url="https://example.org/compatible-mode/v1",
                              reranker_api_key="test", reranker_model="test-model")
        url = "https://example.org/api/v1/services/rerank/text-rerank/text-rerank"
        request = httpx.Request("POST", url)
        with patch("app.infra.rerank.settings", SimpleNamespace(rag=cfg)), patch.object(
            httpx.AsyncClient, "post"
        ) as post:
            post.return_value = httpx.Response(
                200, request=request, json={"output": {"results": [{"index": 1}]}}
            )
            self.assertEqual(await rerank_candidates("住院", docs, 1), docs[1:])
            self.assertEqual(post.call_args.args[0], url)
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test")
            cfg.reranker_base_url = url
            self.assertEqual(await rerank_candidates("住院", docs, 1), docs[1:])
            self.assertEqual(post.call_args.args[0], url)
            post.return_value = httpx.Response(401, request=request)
            self.assertEqual(await rerank_candidates("住院", docs, 1), docs[:1])
