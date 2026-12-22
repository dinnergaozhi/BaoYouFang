"""Run fixed insurance conversations against a LangGraph-compatible factory."""
import argparse
import asyncio
import importlib
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from evals.validate import validate
from evals import benchmark_v2, reuse_metrics
from evals.intent_metrics import intent_report, write_report

PRODUCT = "query_candidate_products"
CLAUSE = "retrieve_insurance_clause"
DEFAULT = "app.agents.insurance_advisor:init_insurance_advisor"
MEMORY = "app.agents.insurance_advisor_memory:init_insurance_advisor_with_memory"
D2 = "app.agents.workflows.graph_d2:init_d2"
E1 = "app.agents.workflows.graph_e1:init_e1"
E11 = "app.agents.workflows.graph_e11:init_e11"
E12 = "app.agents.workflows.graph_e12:init_e12"
E121 = "app.agents.workflows.graph_e121:init_e121"
E2 = "app.agents.workflows.graph_e2:init_e2"
E21 = "app.agents.workflows.graph_e21:init_e21"
ROUTED = (D2, E1, E11, E12, E121, E2, E21)
SCORING_V2 = "history_v2_chunk_match"
ROUTE_FIELDS = ("active_workflow", "previous_workflow", "route_source", "route_error",
                "predicted_intent", "raw_intent", "risks", "raw_risks",
                "clause_status", "clause_product_id", "search_terms", "search_stats",
                "product_relation", "resolution_source", "route_trace", "answer_status",
                "reuse_reason", "reuse_source_turn", "reuse_fallback", "answer_trace")


def clause_result(call):
    """Read tool output, retaining compatibility with v1 ID-based traces."""
    result = call.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            pass
    if isinstance(result, dict):
        status = result.get("status")
        product_id = result.get("product_id") if status == "matched" else None
        return status, product_id, result.get("chunks", [])
    if "product_name" not in call["args"] and "product_id" in call["args"]:
        return "legacy", call["args"]["product_id"], result
    return "invalid", None, []


def quote_hit(chunks, expected, indices=None):
    """Match within one original passage, before JSON or list escaping."""
    ev = expected["evidence"]
    quote = "".join(ev["quote"].split())
    if isinstance(chunks, str):
        chunks = [chunks]
    for i, chunk in enumerate(chunks or []):
        if indices is not None and i not in indices:
            continue
        if isinstance(chunk, dict):
            if ev.get("version"):
                key = reuse_metrics.key(chunk)
                if key[:3] != (str(expected["product_id"]), ev["pdf"], ev["version"]) or key[3] in ("", "None"):
                    continue
            chunk = chunk.get("content")
        if quote and isinstance(chunk, str) and quote in "".join(chunk.split()):
            return True
    return False


def score(row, expected):
    calls = row["tools"]
    good = [c for c in calls if c["ok"]]
    required = set(expected["required_tools"])
    missing = required - {c["name"] for c in good}
    forbidden = set(expected["forbidden_tools"]) & {c["name"] for c in calls}
    args_ok = None
    row["candidate_match"] = row["quote_hit"] = None
    if PRODUCT in required:
        filters = [c["args"] for c in good if c["name"] == PRODUCT]
        row["candidate_match"] = False
        try:
            ids = set()
            for c in good:
                if c["name"] == PRODUCT:
                    result = c["result"]
                    items = json.loads(result) if isinstance(result, str) else result
                    if not isinstance(items, list):
                        raise ValueError
                    ids.update(int(item["id"]) for item in items)
            row["candidate_match"] = bool(filters) and ids == set(expected["expected_product_ids"])
        except (ValueError, TypeError, KeyError):
            pass
        try:
            args_ok = (bool(filters) and all(
                float(a["premium_min"]) == expected["premium_min"] for a in filters
            ) and {k for a in filters for k in a["categories"]} == set(expected["categories"]))
        except (KeyError, TypeError, ValueError):
            args_ok = False
    retrieved = []
    for call in good:
        if call["name"] == CLAUSE:
            status, product_id, chunks = clause_result(call)
            if status == "empty" and expected.get("absent_term"):
                result = call["result"]
                product_id = (json.loads(result) if isinstance(result, str) else result).get("product_id")
            call.update(resolution_status=status, resolved_product_id=product_id)
            if product_id is not None:
                retrieved.append((str(product_id), chunks))
    row["product_id_ok"] = None
    if CLAUSE in required:
        target = str(expected["product_id"])
        args_ok = {pid for pid, _ in retrieved} == {target}
        row["product_id_ok"] = args_ok
        if expected.get("absent_term"):
            row["absent_term"] = expected["absent_term"]
        else:
            row["quote_hit"] = any(
                quote_hit(chunks, expected)
                for pid, chunks in retrieved if pid == target
            )
        if "search_stats" in row and "evidence" in expected:
            row["first_quote_hit"] = row["used_quote_hit"] = False
            stats = row["search_stats"] or {}
            for call in good:
                if str(call.get("resolved_product_id")) != target:
                    continue
                chunks = clause_result(call)[2]
                if call.get("source") == "e1_forced":
                    row["first_quote_hit"] = quote_hit(chunks, expected)
                if call.get("source") == ("e11_retry" if len(stats.get("valid_counts", [])) == 2 else "e1_forced"):
                    row["used_quote_hit"] = quote_hit(chunks, expected, stats.get("used_indices", []))
    row.update(missing=sorted(missing), forbidden=sorted(forbidden), args_ok=args_ok,
               flow_ok=bool(row["answer"].strip()) and not row["error"] and not row.get("route_error")
               and row.get("clause_status") not in ("catalog_error", "retrieval_error")
               and not missing
               and not forbidden and args_ok is not False and all(c["ok"] for c in calls))


async def invoke(agent, row, timeout):
    from langchain_core.messages import HumanMessage

    start = time.perf_counter()
    calls = {}
    search_starts = {}
    def elapsed():
        return round((time.perf_counter() - start) * 1000, 2)

    try:
        async with asyncio.timeout(timeout):
            async for event in agent.astream_events(
                {"messages": [HumanMessage(content=row["user"])]},
                config={"configurable": {"thread_id": row["thread"]}}, version="v2"
            ):
                kind, data, key = event["event"], event["data"], event["run_id"]
                out = data.get("output")
                if kind == "on_tool_start":
                    calls[key] = dict(name=event["name"], args=data["input"], ok=False)
                    if event["name"] == CLAUSE:
                        search_starts[key] = time.perf_counter()
                    if "e1_forced" in event.get("tags", []):
                        calls[key]["source"] = "e1_forced"
                    elif "e11_retry" in event.get("tags", []):
                        calls[key]["source"] = "e11_retry"
                    row["tools"].append(calls[key])
                elif kind == "on_tool_end" and key in calls:
                    if key in search_starts:
                        calls[key]["elapsed_ms"] = round((time.perf_counter() - search_starts.pop(key))*1000, 2)
                    calls[key].update(ok=getattr(out, "status", None) != "error",
                                      result=getattr(out, "content", out))
                elif (kind == "on_chat_model_stream" and row["first_text_ms"] is None
                      and "nostream" not in event.get("tags", [])):
                    if data["chunk"].text.strip():
                        row["first_text_ms"] = elapsed()
                elif kind == "on_chat_model_end":
                    row["usage"].append(getattr(out, "usage_metadata", None))
                    if "e21_repair" in event.get("tags", []):
                        row["answer_repair_tokens"] = (row["usage"][-1] or {}).get("total_tokens")
                    if "d2_router" in event.get("tags", []):
                        tokens = (row["usage"][-1] or {}).get("total_tokens")
                        previous = row.get("router_tokens", 0)
                        row["router_tokens"] = (previous + tokens if previous is not None
                                                and tokens is not None else None)
                        if "route_retry" in event.get("tags", []):
                            row["route_retry_tokens"] = tokens
                elif (kind == "on_chain_end" and event["name"] in ("resolve_product", "retrieve", "check_memory", "answer")
                      and isinstance(out, dict) and ("clause_status" in out or "reuse_reason" in out or "answer_trace" in out)):
                    row.update({k: out[k] for k in ROUTE_FIELDS if k in out})
                elif (kind == "on_chain_end" and event["name"] == "route"
                      and isinstance(out, dict) and "predicted_intent" in out):
                    # Keep the decision even if the subsequent business node fails.
                    row.update({k: out[k] for k in ROUTE_FIELDS if k in out})
                elif kind == "on_chain_end" and not event["parent_ids"]:
                    for field in ROUTE_FIELDS:
                        if field in out:
                            row[field] = out[field]
                    if "product_memory" in out:
                        row["product_memory"] = out["product_memory"]
                    last = out["messages"][-1]
                    if last.type == "ai":
                        row["answer"] = last.text
                        info = getattr(last, "additional_kwargs", {}).get("additional_info") or {}
                        if info.get("clause_sources"):
                            row["citations"] = info["clause_sources"]
            if not row["answer"].strip():
                row["error"] = "EmptyAnswer"
    except Exception as exc:
        row["error"] = type(exc).__name__
    row["elapsed_ms"] = elapsed()


def summarize(rows):
    cases = defaultdict(list)
    for r in rows:
        cases[r["thread"]].append(r["flow_ok"])
    def mean(values):
        values = [x for x in values if x is not None]
        return round(statistics.mean(values), 4) if values else None

    ok = [r for r in rows if not r["error"]]
    times = sorted(r["elapsed_ms"] for r in ok)
    tokens = [sum(u["total_tokens"] for u in r["usage"]) for r in ok
              if r["usage"] and all(u and "total_tokens" in u for u in r["usage"])]
    followups = [r for r in rows if r["turn"] > 1]
    metrics = dict(
        cases=len(cases), turns=len(rows), errors=sum(bool(r["error"]) for r in rows),
        route_errors=sum(bool(r.get("route_error")) for r in rows),
        fallback_turns=sum(r.get("active_workflow") == "fallback" and not r.get("route_error")
                           for r in rows),
        followup_turns=len(followups),
        followup_flow_rate=mean(r["flow_ok"] for r in followups),
        followup_clause_turns=sum(r["product_id_ok"] is not None for r in followups),
        followup_product_id_rate=mean(r["product_id_ok"] for r in followups),
        followup_quote_rate=mean(r["quote_hit"] for r in followups),
        case_flow_rate=mean(all(v) for v in cases.values()),
        turn_flow_rate=mean(r["flow_ok"] for r in rows),
        required_tool_rate=mean(not r["missing"] for r in rows if r["args_ok"] is not None),
        argument_rate=mean(r["args_ok"] for r in rows),
        product_id_rate=mean(r["product_id_ok"] for r in rows),
        candidate_set_rate=mean(r["candidate_match"] for r in rows),
        exact_quote_rate=mean(r["quote_hit"] for r in rows),
        skipped=sum(r["error"] == "SkippedAfterError" for r in rows),
        forbidden_rate=mean(bool(r["forbidden"]) for r in rows),
        latency_mean_ms=mean(times),
        latency_p95_ms=times[math.ceil(.95 * len(times))-1] if times else None,
        first_text_mean_ms=mean(r["first_text_ms"] for r in ok),
        first_text_samples=sum(r["first_text_ms"] is not None for r in ok),
        model_calls_mean=mean(len(r["usage"]) for r in ok),
        tokens_mean=mean(tokens), token_samples=len(tokens))
    if any("expected_intent" in r for r in rows):
        report = intent_report(rows)
        metrics.update(intent_accuracy=report["final"]["accuracy"],
                       intent_samples=report["final"]["n"],
                       model_intent_accuracy=report["model_only"]["accuracy"],
                       router_tokens_mean=mean(r.get("router_tokens") for r in rows),
                       router_token_samples=sum(r.get("router_tokens") is not None for r in rows))
    if any("route_trace" in r for r in rows):
        traces = [r["route_trace"] for r in rows if (r.get("route_trace") or {}).get("attempts")]
        failures = [t for t in traces if t["errors"]]
        retries = [t for t in traces if t["attempts"] > 1]
        metrics["routing"] = dict(
            model_turns=len(traces), attempts=sum(t["attempts"] for t in traces),
            initial_error_turns=len(failures),
            initial_error_rate=mean(bool(t["errors"]) for t in traces),
            recovered_turns=sum(bool(t["recovery"]) for t in failures),
            recovery_rate=mean(bool(t["recovery"]) for t in failures),
            local_recoveries=sum(t["recovery"] == "local" for t in failures),
            retry_turns=len(retries), retry_successes=sum(bool(t["recovery"]) for t in retries),
            retry_tokens_mean=mean(r.get("route_retry_tokens") for r in rows),
            error_fields=Counter(issue["field"] for t in failures for err in t["errors"]
                                 for issue in err["issues"]),
            error_codes=Counter(issue["code"] for t in failures for err in t["errors"]
                                for issue in err["issues"]),
        )
        metrics["answer_status_counts"] = Counter(r["answer_status"] for r in rows if r.get("answer_status"))
        answered = [r for r in rows if r.get("answer_status")]
        positive = [r for r in answered if r.get("quote_hit") is not None]
        negative = [r for r in answered if r.get("absent_term")]
        metrics["answer_quality"] = dict(
            positive_turns=len(positive), negative_turns=len(negative),
            positive_insufficient=sum(r["answer_status"] == "model_insufficient" for r in positive),
            negative_insufficient=sum(r["answer_status"] == "model_insufficient" for r in negative),
            negative_cited=sum(r["answer_status"] == "cited" for r in negative),
        )
    if any("answer_trace" in r for r in rows):
        attempts = [a for r in rows for a in r.get("answer_trace", [])]
        repairs = [a for a in attempts if a["repair"]]
        metrics["answer_generation"] = dict(
            initial_status_counts=Counter(a["status"] for a in attempts if not a["repair"]),
            binding_failures=sum(not a["binding_ok"] for a in attempts),
            repairs=len(repairs), repaired_cited=sum(a["status"] == "cited" for a in repairs),
            repair_tokens_mean=mean(r.get("answer_repair_tokens") for r in rows),
        )
    if any("clause_status" in r for r in rows):
        required = [r for r in rows if r.get("expected_intent") == "clause_query"]
        matched = [r for r in rows if r.get("clause_product_id") is not None]
        metrics.update(
            clause_required_turns=len(required),
            clause_resolved_turns=len(matched),
            forced_retrieval_rate=mean(any(t.get("source") == "e1_forced" for t in r["tools"])
                                       for r in matched),
            clause_retrieval_rate=mean(r.get("clause_status") in ("retrieved", "empty", "insufficient")
                                       for r in required),
            clause_empty_turns=sum(r.get("clause_status") == "empty" for r in rows),
            clause_catalog_errors=sum(r.get("clause_status") == "catalog_error" for r in rows),
            clause_retrieval_errors=sum(r.get("clause_status") == "retrieval_error" for r in rows),
        )
        if any("product_relation" in r for r in rows):
            metrics["product_resolution"] = {}
            for field in ("product_relation", "resolution_source"):
                groups = defaultdict(list)
                for r in required:
                    groups[r.get(field) or "unresolved"].append(r)
                metrics["product_resolution"][field] = {
                    label: dict(turns=len(group), product_id_rate=mean(r["product_id_ok"] for r in group))
                    for label, group in groups.items()
                }
        if any("search_stats" in r for r in rows):
            attempts = [r for r in matched if any(t.get("source") == "e1_forced" for t in r["tools"])]
            retries = [r for r in attempts if any(t.get("source") == "e11_retry" for t in r["tools"])]
            metrics.update(
                rewrite_rate=mean(bool((r.get("search_stats") or {}).get("rewritten")) for r in attempts),
                first_quote_rate=mean(bool(r.get("first_quote_hit")) for r in required if not r.get("absent_term")),
                used_quote_rate=mean(bool(r.get("used_quote_hit")) for r in required if not r.get("absent_term")),
                retry_turns=len(retries),
                retry_rate=mean(any(t.get("source") == "e11_retry" for t in r["tools"]) for r in attempts),
                retry_valid_rate=mean(r.get("clause_status") == "retrieved" for r in retries),
                retry_quote_gains=sum(bool(r.get("quote_hit")) and not r.get("first_quote_hit") for r in retries),
                valid_evidence_rate=mean(r.get("clause_status") == "retrieved" for r in attempts),
                insufficient_turns=sum(r.get("clause_status") == "insufficient" for r in rows),
            )
    if rows and "effective_flow_ok" in rows[0]:
        metrics["history"] = reuse_metrics.report(rows)
        searches = [t for r in rows for t in r["tools"] if t["name"] == CLAUSE]
        metrics.update(retrieval_calls=len(searches), retrieval_calls_mean=mean(
            sum(t["name"] == CLAUSE for t in r["tools"]) for r in rows),
            retrieval_latency_mean_ms=mean(t.get("elapsed_ms") for t in searches))
        if any("reuse_reason" in r for r in rows):
            reuse = [r for r in rows if r.get("clause_status") == "reused"]
            metrics["history"].update(
                decisions=Counter(r["reuse_reason"] for r in rows if r.get("reuse_reason")),
                fallbacks=Counter(r["reuse_fallback"] for r in rows if r.get("reuse_fallback")),
                reuse_turns=len(reuse),
                verified_searches_saved=sum(bool(r.get("evidence_reused")) for r in reuse),
                unverified_reuse_turns=sum(not r.get("evidence_reused") for r in reuse if r.get("history_policy")),
                effective_product_id_rate=mean(bool(r.get("product_id_ok") or r.get("evidence_reused"))
                                               for r in rows if r.get("product_id_ok") is not None),
                effective_quote_rate=mean(bool(r.get("quote_hit") or r.get("evidence_reused"))
                                          for r in rows if r.get("quote_hit") is not None),
            )
    return metrics


async def replay(agent, cases, options, dest):
    rows = []
    with (dest / "turns.jsonl").open("x", encoding="utf8") as log:
        for rep in range(options.repeat):
            for case in cases:
                thread = f"{dest.name}-{rep+1}-{case['id']}"
                failed = False
                history = []
                for n, turn in enumerate(case["turns"], 1):
                    row = dict(thread=thread, case=case["id"], category=case["category"],
                               turn=n, user=turn["user"], answer="", error=None, tools=[],
                               first_text_ms=None, elapsed_ms=None, usage=[])
                    if failed:
                        row["error"] = "SkippedAfterError"
                    else:
                        await invoke(agent, row, options.timeout)
                    failed = bool(row["error"])
                    if getattr(options, "factory", None) in ROUTED or "predicted_intent" in row:
                        row["expected_intent"] = turn["expected"]["intent"]
                        row["intent_ok"] = (row.get("predicted_intent") == row["expected_intent"]
                                            if row["error"] != "SkippedAfterError" else None)
                    score(row, turn["expected"])
                    if getattr(options, "dataset", None) == "insurance_v2":
                        reuse_metrics.check(row, turn["expected"], history)
                        history.append(row)
                    log.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    log.flush()
                    rows.append(row)
                    passed = row.get("effective_flow_ok", row["flow_ok"])
                    print(thread, n, row["error"] or ("PASS" if passed else "FAIL"), flush=True)
    return write_results(rows, dest)


def write_results(rows, dest):
    report = dict(overall=summarize(rows), by_category={
        cat: summarize([r for r in rows if r["category"] == cat])
        for cat in sorted({r["category"] for r in rows})
    })
    if any("expected_intent" in r for r in rows):
        write_report(intent_report(rows), dest)
    (dest / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report["overall"], indent=2))
    return report


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", default=DEFAULT)
    parser.add_argument("--dataset", choices=("insurance_v1", "insurance_v2"), default="insurance_v1")
    parser.add_argument("--panel", choices=benchmark_v2.PANELS, default="full")
    parser.add_argument("--case", action="append")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check required local service ports only")
    opts = parser.parse_args()
    if opts.dataset == "insurance_v2":
        cases = benchmark_v2.load(opts.panel)
        opts.dataset_sha256 = benchmark_v2.DIGEST
    else:
        if opts.panel != "full":
            parser.error("Panels require --dataset insurance_v2")
        validate(False)
        cases = [json.loads(s) for s in (ROOT / "datasets/insurance_v1.jsonl").read_text("utf8").splitlines()]
    if opts.case:
        cases = [c for c in cases if c["id"] in opts.case]
        if len(cases) != len(set(opts.case)):
            parser.error("Unknown case ID")
    if opts.repeat < 1 or not 0 < opts.timeout < math.inf:
        parser.error("repeat and timeout must be positive")
    if opts.dry_run:
        print(len(cases)*opts.repeat, "sessions,", sum(len(c["turns"]) for c in cases)*opts.repeat, "turns")
        return
    from langgraph.checkpoint.memory import InMemorySaver
    from app.core.config import settings
    from app.infra.database import close_database
    needed = {tool for case in cases for t in case["turns"] for tool in t["expected"]["required_tools"]}
    if needed and opts.factory in (DEFAULT, MEMORY, *ROUTED):
        endpoints = [("PostgreSQL", settings.db.host, settings.db.port)]
        if CLAUSE in needed:
            endpoints.extend([("Milvus", settings.rag.milvus_host, settings.rag.milvus_port),
                              ("Ollama", "localhost", 11434)])
        async def reachable(label, host, port):
            try:
                _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 4)
                writer.close()
                await writer.wait_closed()
            except OSError:
                return label
        unavailable = list(filter(None, await asyncio.gather(*(reachable(*e) for e in endpoints))))
        if "PostgreSQL" not in unavailable:
            from app.infra.database import check_database
            try:
                await asyncio.wait_for(check_database(), 8)
            except Exception as exc:
                unavailable.append(f"PostgreSQL ({type(exc).__name__})")
            finally:
                await close_database()
        if unavailable:
            parser.error("Unreachable dependencies: " + ", ".join(unavailable))
    if opts.check:
        print("Service port check passed")
        return
    os.environ.setdefault("DEEPSEEK_API_KEY", settings.llm.api_key)
    module, name = opts.factory.split(":")
    dest = ROOT / "results" / uuid.uuid4().hex
    try:
        agent = await getattr(importlib.import_module(module), name)(InMemorySaver())
        dest.mkdir(parents=True)
        print(dest, flush=True)
        (dest / "run.json").write_text(json.dumps(dict(vars(opts), model=settings.llm.chat_model,
                                                      clause_scoring="resolved_id_v1" if opts.dataset == "insurance_v1"
                                                      else SCORING_V2), indent=2), encoding="utf8")
        report = await replay(agent, cases, opts, dest)
        return int(bool(report["overall"]["errors"]))
    finally:
        await close_database()
        rag = sys.modules.get("app.rag")
        if rag and hasattr(rag, "close_rag"):
            rag.close_rag()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
