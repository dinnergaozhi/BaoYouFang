"""Validate the frozen benchmark. Add --pdf to check local synthetic sources."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = dict(chitchat=10, knowledge=10, recommendation=15, clause=20,
              clarification=10, multi_turn=15, intent_switch=10, robustness=10)


def frozen(name, digest):
    text = (ROOT / "datasets" / name).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"{name} differs from the frozen v1 snapshot")
    return text


def validate(check_pdf):
    cases = [json.loads(line) for line in frozen(
        "insurance_v1.jsonl", "a96afe504c60e26641ce0884c5ee537946c0e29f3d6cf77895fac8ba646b8f2b"
    ).splitlines()]
    products = json.loads(frozen(
        "products_v1.json", "4c010ea695da603c58b786f58482d24f116ab98cf65fae6763d7f90dd099facf"
    ))
    assert len(products) == 12
    assert Counter(c["category"] for c in cases) == COUNTS
    assert len({c["id"] for c in cases}) == 100
    assert len({tuple(t["user"] for t in c["turns"]) for c in cases}) == 100
    counts = Counter()
    readers = {}
    for case in cases:
        turns = case["turns"]
        assert len(turns) in ((2, 3) if case["category"] in ("multi_turn", "intent_switch") else (1,))
        for turn in turns:
            e = turn["expected"]
            counts[e["intent"]] += 1
            assert turn["user"].strip() and e["reference"].strip()
            assert not set(e["required_tools"]).intersection(e["forbidden_tools"])
            assert e["should_clarify"] == (e["intent"] == "clarify")
            if e["intent"] == "recommendation":
                assert e["required_tools"] == ["query_candidate_products"]
                ids = {int(i) for i, p in products.items()
                       if p["category"] in e["categories"] and p["min_premium"] <= e["premium_min"]}
                assert ids == set(e["expected_product_ids"]), case["id"]
            elif e["intent"] == "clause_query":
                assert e["required_tools"] == ["retrieve_insurance_clause"]
                source = e["evidence"]
                file = source["pdf"]
                assert products[str(e["product_id"])]["pdf"] == file
                if check_pdf:
                    from pypdf import PdfReader
                    if file not in readers:
                        readers[file] = PdfReader(ROOT.parent / "data" / "kb" / file)
                    page = readers[file].pages[source["page"] - 1]
                    assert source["quote"] in "".join(page.extract_text().split()), case["id"]
    assert sum(counts.values()) == 130
    print(f"OK: 100 cases, 130 turns, {len(readers)} PDFs checked", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", action="store_true", help="Verify page quotes using pypdf")
    if not __debug__:
        parser.error("Run without -O to enable validation")
    validate(parser.parse_args().pdf)
