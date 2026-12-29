"""Render the archived grade counts. Never promote an old card to current."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "## Results"
END = "## Cold-writing eval (blank mode)"


def render(root=ROOT):
    lines = [
        START, "",
        "No GPU run has verified the current timing method. The archived cards below",
        "used different baselines and an FP16 roof for INT8. Their grades describe",
        "those runs only. The cards also cover different numbers of cases.", "",
        "| Archived card | Rows | A | B | C | F |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in (root / "results/historical.sha256").read_text().splitlines():
        digest, name = entry.split()
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"changed historical card: {name}")
        rows = json.loads(raw)
        keys = {(r["challenge"], r["preset"], r["dtype"]) for r in rows}
        counts = Counter(r["grade"] for r in rows)
        if not rows or len(keys) != len(rows) or counts.keys() - set("ABCF"):
            raise ValueError(f"invalid grade rows: {name}")
        for row in rows:
            if row["grade"] == "F":
                continue  # Legacy failure rows used NaN timings.
            t, b = row["triton_ms"], row["baseline_ms"]
            if not (0 < t < math.inf and 0 < b < math.inf and math.isclose(b / t, row["speedup"])):
                raise ValueError(f"invalid timing ratio: {name}")
        grades = " | ".join(str(counts[g]) for g in "ABCF")
        lines.append(f"| [{Path(name).stem}]({name}) | {len(rows)} | {grades} |")
    lines += ["", "Run `python scripts/historical_cards.py` to reproduce this table.", ""]
    return "\n".join(lines) + "\n"


def check(text):
    if text.count(START) != 1 or text.count(END) != 1 or text[text.index(START):text.index(END)] != render():
        raise ValueError("README results differ from the archived cards")


if __name__ == "__main__":
    print(render(), end="")
