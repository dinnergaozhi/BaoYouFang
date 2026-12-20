"""Score D2 routing independently of downstream tools and the answer judge."""
import csv
import json
from collections import Counter


def matrix(pairs):
    labels = sorted({expected for expected, _ in pairs} | {p for _, p in pairs if p})
    columns = labels + ["unclassified"]
    counts = Counter((expected, predicted or "unclassified") for expected, predicted in pairs)
    table = {label: {col: counts[label, col] for col in columns} for label in labels}
    hits = sum(counts[label, label] for label in labels)
    return dict(n=len(pairs), correct=hits, accuracy=round(hits / len(pairs), 4) if pairs else None,
                columns=columns, confusion_matrix=table,
                recall={k: round(v[k] / sum(v.values()), 4) if sum(v.values()) else None
                        for k, v in table.items()})


def intent_report(rows):
    eligible = [r for r in rows if r.get("expected_intent") and r["error"] != "SkippedAfterError"]
    classified = [(r["expected_intent"], r.get("predicted_intent")) for r in eligible]
    model = [(r["expected_intent"], r.get("raw_intent")) for r in eligible
             if r.get("route_source") in ("model", "error")]
    return dict(final=matrix(classified), model_only=matrix(model),
                skipped=sum(r["error"] == "SkippedAfterError" for r in rows))


def write_report(report, dest):
    (dest / "intent.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    for name in ("final", "model_only"):
        with (dest / f"intent_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["expected/predicted", *report[name]["columns"]])
            for label, counts in report[name]["confusion_matrix"].items():
                writer.writerow([label, *counts.values()])
