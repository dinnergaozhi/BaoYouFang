import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from evals.judge import MODEL, ROOT, evaluate


class JudgeTests(unittest.TestCase):
    def test_history_errors_and_resume(self):
        requests = []

        def handler(request):
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": MODEL, "digest": "test"}]})
            payload = json.loads(request.content)
            requests.append(json.loads(payload["messages"][1]["content"]))
            verdict = dict(reason="测试", correct=True, unsupported=False, evidence_ok=True,
                           clarification_ok=True, context_ok=True)
            if len(requests) in (2, 3):
                verdict.pop("correct")
            return httpx.Response(200, json={"message": {"content": json.dumps(verdict)}})

        case = next(c for c in map(json.loads, (ROOT/"datasets/insurance_v1.jsonl")
                    .read_text("utf8").splitlines()) if c["id"] == "multi_turn_008")
        rows = [dict(thread=thread, case=case["id"], category=case["category"], turn=i,
                     user=t["user"], answer=thread, flow_ok=False, error=None)
                for thread in ("first", "second") for i, t in enumerate(case["turns"], 1)]
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client):
            run = Path(tmp)
            (run/"turns.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            self.assertEqual(evaluate(run, client), 1)
            path = next(run.glob("judge/*/summary.json"))
            report = json.loads(path.read_text("utf8"))["overall"]
            self.assertEqual(report["judge_errors"], 1)
            self.assertEqual(report["semantic_ok"], {"n": 3, "rate": 1})
            self.assertEqual(requests[1]["history"][0]["answer"], "first")
            self.assertFalse(requests[3]["history"])
            self.assertNotIn("flow_ok", requests[0])
            self.assertEqual(evaluate(run, client), 0)
            self.assertEqual(evaluate(run, client), 0)
            self.assertEqual(len(requests), 6)
            report = json.loads(path.read_text("utf8"))["overall"]
            self.assertEqual(report["joint_ok"]["rate"], 0)
            self.assertEqual(report["case_semantic_ok"], {"n": 2, "rate": 1})
            self.assertEqual(report["context_ok"]["n"], 2)
            self.assertIsNone(report["clarification_ok"]["rate"])
