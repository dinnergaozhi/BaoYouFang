"""Offline validation and deterministic panels for the revised synthetic corpus."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIGEST = "aa2891ec47fd94811d9efde447efa84d5624e638bd68f0d89b17ae317f3aace5"
PANELS = ("full", "core", "extra", "e2", "base", "smoke")


def read(name, digest):
    text = (ROOT / "datasets" / name).read_text("utf8")
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"v2 snapshot mismatch: {name}")
    return text


def load(panel="full", pdf=False):
    cases = list(map(json.loads, read("insurance_v2.jsonl", DIGEST).splitlines()))
    products = json.loads(read("products_v2.json",
        "53a48d35f118c930402822be0973e9509f2e04c051442fa12f73a2ad68b744fa"))
    if len({c["id"] for c in cases}) != 192 or len({tuple(t["user"] for t in c["turns"])
                                                   for c in cases}) != 192:
        raise ValueError("Duplicate or missing conversations")
    documents = {}
    if pdf:
        from pypdf import PdfReader
        for p in products.values():
            path = ROOT.parent / "data/kb" / p["pdf"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != p["version"]:
                raise ValueError(f"Unexpected PDF version: {path}")
            if p["pdf"] not in documents:
                documents[p["pdf"]] = ["".join(page.extract_text().split())
                                       for page in PdfReader(path).pages]
    selected = []
    for case in cases:
        for turn in case["turns"]:
            e = turn["expected"]
            if e["intent"] == "recommendation":
                ids = {int(i) for i, p in products.items() if p["category"] in e["categories"]
                       and p["min_premium"] <= e["premium_min"]}
                if ids != set(e["expected_product_ids"]):
                    raise ValueError(case["id"])
            if e["intent"] != "clause_query":
                continue
            pid = e["product_id"]
            p = products[str(pid)]
            if "absent_term" in e:
                if pdf and any(e["absent_term"] in page for page in documents[p["pdf"]]):
                    raise ValueError(case["id"])
                continue
            ev = e["evidence"]
            if ev["version"] != p["version"] or ev["pdf"] != p["pdf"]:
                raise ValueError(case["id"])
            if pdf:
                page = documents[p["pdf"]][ev["page"]-1]
                if (not re.search(rf"产品编号{pid}(?!\d)", page[:45])
                        or f"第{ev['article']:02}条" not in page or ev["quote"] not in page):
                    raise ValueError(case["id"])
        cat = case["category"]
        n = int(case["id"].split("_")[-1])
        memory = cat.startswith("e2_")
        # Each E2 panel spans all four insurance classes and includes shared PDFs.
        if memory:
            omit = {"e2_detail": 0, "e2_repeat": 1, "e2_delayed": 2,
                    "e2_topic": 1, "e2_product": 0, "e2_absent": 2}
            core = n % 3 != omit[cat]
        else:
            core = n % 4 in (1, 0) if cat == "clause" else n % 2 == 1
        smoke = n == (5 if memory else 1)
        if dict(full=True, core=core, extra=not core, base=not memory, e2=memory, smoke=smoke)[panel]:
            selected.append(case)
    return selected


if __name__ == "__main__":
    import sys
    for panel in PANELS:
        cases = load(panel, panel == "full" and "--pdf" in sys.argv)
        turns = [t for c in cases for t in c["turns"]]
        print(panel, len(cases), len(turns), Counter(t["expected"].get("history_policy") for t in turns))
