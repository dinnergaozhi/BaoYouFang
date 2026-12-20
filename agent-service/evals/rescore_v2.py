"""Rescore a completed v2 trace and its frozen semantic verdicts without model calls."""
import argparse
from collections import defaultdict
import hashlib
import json
import re
import uuid

if __package__:
    from . import runner, judge, benchmark_v2, reuse_metrics
else:
    import runner, judge, benchmark_v2, reuse_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as log:
        for row in rows:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")


def rescore(run, source):
    meta = json.loads((run / "run.json").read_text("utf8"))
    config = json.loads((source / "config.json").read_text("utf8"))
    if meta["dataset"] != "insurance_v2" or config["source_sha256"] != digest(run / "turns.jsonl"):
        raise ValueError("Expected a v2 run and its matching judge trace")
    if config["cases"]:
        raise ValueError("Use a full judge trace for this panel")
    cases = {c["id"]: c for c in benchmark_v2.load(meta["panel"])}
    grades = list(map(json.loads, (source / "turns.jsonl").read_text("utf8").splitlines()))
    rows = []
    history = defaultdict(list)
    for (row, _, size), grade in zip(judge.samples(run), grades, strict=True):
        if any(row[k] != grade[k] for k in ("case", "thread", "turn", "category")) or size != grade["case_size"]:
            raise ValueError("Judge trace does not match replay order")
        expected = cases[row["case"]]["turns"][row["turn"]-1]["expected"]
        runner.score(row, expected)
        prior = history[row["thread"]]
        reuse_metrics.check(row, expected, prior)
        prior.append(row)
        rows.append(row)
        for field in ("flow_ok", "effective_flow_ok", "history_policy", "evidence_reused", "fresh_evidence_ok"):
            if field in row:
                grade[field] = row[field]
    if len(rows) != json.loads((run / "summary.json").read_text("utf8"))["overall"]["turns"]:
        raise ValueError("Incomplete trace")

    dest = run.parent / uuid.uuid4().hex
    dest.mkdir()
    judge.save(dest / "run.json", dict(meta, clause_scoring=runner.SCORING_V2,
               rescore_of=run.name, original_judge=source.name, original_sha256=config["source_sha256"]))
    write_rows(dest / "turns.jsonl", rows)
    runner.write_results(rows, dest)
    config["source_sha256"] = digest(dest / "turns.jsonl")
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = dest / "judge" / key
    out.mkdir(parents=True)
    judge.save(out / "config.json", config)
    write_rows(out / "turns.jsonl", grades)
    judge.save(out / "summary.json", dict(overall=judge.summarize(grades), by_category={
        cat: judge.summarize([r for r in grades if r["category"] == cat])
        for cat in sorted({r["category"] for r in grades})}))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("judge_id")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{32}", args.run_id) or not re.fullmatch("[0-9a-f]{16}", args.judge_id):
        parser.error("Invalid run or judge identifier")
    run = runner.ROOT / "results" / args.run_id
    print(rescore(run, run / "judge" / args.judge_id))
