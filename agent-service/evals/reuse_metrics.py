"""Evidence lineage checks. Do not infer memory use from a missing tool call."""
import json
import re
from statistics import mean

CLAUSE = "retrieve_insurance_clause"


def key(chunk):
    return (str(chunk.get("product_id")), chunk.get("document_id"), chunk.get("version"),
            str(chunk.get("chunk_id")), "".join(str(chunk.get("content", "")).split()))


def retrieved(row):
    for call in row["tools"]:
        if call["name"] != CLAUSE or not call["ok"]:
            continue
        result = call["result"]
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except ValueError:
                continue
        if isinstance(result, dict) and result.get("status") == "matched":
            for chunk in result.get("chunks", []):
                if isinstance(chunk, dict) and str(chunk.get("product_id")) == str(result["product_id"]):
                    yield key(chunk)


def check(row, expected, history):
    policy = expected.get("history_policy")
    row["effective_flow_ok"] = row["flow_ok"]
    if not policy:
        return
    source = history[expected["source_turn"] - 1]
    if source["thread"] != row["thread"]:
        raise ValueError("Cross-thread history")
    ev = expected.get("evidence")
    def matches(k):
        return bool(ev and k[:3] == (str(expected["product_id"]), ev["pdf"], ev["version"])
                    and k[3] not in ("", "None") and ev["quote"] in k[4])

    prior = set(retrieved(source))
    available = {k for k in prior if matches(k)} if not source["error"] else set()
    citations = row.get("citations") or []
    refs = {c.get("source_id"): key(c) for c in citations}
    markers = set(re.findall(r"\[(E[0-9a-f]{12})\]", row["answer"]))
    searched = any(t["name"] == CLAUSE for t in row["tools"])
    valid = (bool(markers) and markers == set(refs) and len(refs) == len(citations)
             and all(k[:3] == (str(expected["product_id"]), ev["pdf"], ev["version"])
                     for k in refs.values())) if ev else False
    linked = (valid and row.get("reuse_source_turn", expected["source_turn"]) == expected["source_turn"]
              and any(k in available for k in refs.values())
              and all(k in prior for k in refs.values()))
    verified = (policy == "reuse" and linked and not searched and not row["error"]
                and not row.get("route_error") and not row["forbidden"]
                and all(t["ok"] for t in row["tools"]) and not source["error"]
                and row.get("clause_status") not in ("catalog_error", "retrieval_error"))
    wrong_source = any(k[0] != str(expected["product_id"]) or
                       (ev and k[1:3] != (ev["pdf"], ev["version"])) for k in refs.values())
    current = set(retrieved(row))
    # Older tools returned plain text. Structured results also need the pinned version.
    fresh = row["flow_ok"] and searched and not wrong_source and (
        (not citations and not markers) if not ev else
        (row["quote_hit"] and (not current or any(matches(k) for k in current))
         and (not citations and not markers or valid and all(k in current for k in refs.values())
              and any(matches(k) for k in refs.values()))))
    row.update(history_policy=policy, history_available=bool(available),
               evidence_reused=bool(verified), clause_searched=searched,
               wrong_source=bool(wrong_source), fresh_evidence_ok=bool(fresh),
               effective_flow_ok=bool(verified or fresh))


def report(rows):
    def rate(items, field):
        return round(mean(bool(r[field]) for r in items), 4) if items else None
    pos = [r for r in rows if r.get("history_policy") == "reuse"]
    ready = [r for r in pos if r["history_available"]]
    neg = [r for r in rows if r.get("history_policy") == "refresh"]
    return dict(reuse_targets=len(pos), available=len(ready),
                verified_reuse_rate=rate(pos, "evidence_reused"),
                reuse_given_available=rate(ready, "evidence_reused"),
                reuse_target_search_rate=rate(pos, "clause_searched"),
                refresh_targets=len(neg), refresh_search_rate=rate(neg, "clause_searched"),
                refresh_evidence_rate=rate(neg, "fresh_evidence_ok"),
                wrong_source_turns=sum(r["wrong_source"] for r in pos+neg),
                effective_flow_rate=rate(rows, "effective_flow_ok"))
