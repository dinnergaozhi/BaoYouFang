"""Pair two sets of v2 judge output directories by conversation, without model calls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

if __package__:
    from . import benchmark_v2
else:
    import benchmark_v2


def read_group(paths):
    config = None
    sizes = {c["id"]: len(c["turns"]) for c in benchmark_v2.load()}
    sessions = defaultdict(dict)
    for path in paths:
        meta = json.loads((path.parent.parent / "run.json").read_text("utf8"))
        judge = json.loads((path / "config.json").read_text("utf8"))
        signature = (meta["dataset_sha256"], meta["model"], judge["digest"],
                     judge["options"], judge["judge_sha256"])
        if signature[0] != benchmark_v2.DIGEST or (config and signature != config):
            raise ValueError("Mixed benchmark, model or judge versions")
        config = signature
        for line in (path / "turns.jsonl").read_text("utf8").splitlines():
            r = json.loads(line)
            session = sessions[r["case"], r["thread"]]
            if r["turn"] in session or r["semantic_ok"] is None:
                raise ValueError(f"Duplicate or ungraded turn: {r['case']}")
            session[r["turn"]] = r["semantic_ok"]
    results = defaultdict(list)
    for (case, thread), turns in sessions.items():
        if set(turns) != set(range(1, sizes[case]+1)):
            raise ValueError(f"Incomplete conversation: {thread}")
        results[case].append(all(turns.values()))
    return config, results


def compare(left, right):
    if not left or left.keys() != right.keys() or any(len(left[k]) != len(right[k]) for k in left):
        raise ValueError("Expected identical cases and repeats")
    keys = sorted(left)
    diffs = [mean(right[k])-mean(left[k]) for k in keys]
    rng = random.Random(42)
    samples = sorted(sum(rng.choices(diffs, k=len(keys)))/len(keys) for _ in range(4000))
    return dict(cases=len(keys), left=mean(mean(left[k]) for k in keys),
                right=mean(mean(right[k]) for k in keys), delta=mean(diffs),
                bootstrap_95=[samples[99], samples[3899]],
                wins=sum(x > 0 for x in diffs), losses=sum(x < 0 for x in diffs),
                ties=diffs.count(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument("--"+side, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    a, left = read_group(args.left)
    b, right = read_group(args.right)
    if a != b:
        parser.error("Different benchmark, model or judge versions")
    print(json.dumps(compare(left, right), indent=2))
