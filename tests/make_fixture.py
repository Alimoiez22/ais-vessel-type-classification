"""Rebuild tests/fixtures/synthetic_sample.csv: the first 300 lines of a synthetic day.

The file shows the DMA column layout without containing any real report.
"""

from pathlib import Path

from aisvtc.synthetic import generate_day

out = Path(__file__).parent / "fixtures" / "synthetic_sample.csv"
tmp = out.with_suffix(".tmp")
generate_day(tmp, "2001-01-01", 0, seed=1, vessels_per_class=1)
with open(tmp, encoding="utf-8", newline="") as f:
    lines = [next(f) for _ in range(301)]
out.write_text("".join(lines), encoding="utf-8", newline="")
tmp.unlink()
print(out, len(lines) - 1, "rows")
