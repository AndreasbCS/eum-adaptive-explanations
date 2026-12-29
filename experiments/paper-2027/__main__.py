"""Verify archived measurements and write derived tables and charts to a fresh directory."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import pandas as pd

from . import quality, scalability
from .quality import check, close

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/studies/paper-2027"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompose", action="store_true",
                        help="Also reconstruct all 96.32 million probability and topic outcomes.")
    parser.add_argument("--output", type=Path, help="A new output directory")
    args = parser.parse_args()
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((DATA/name).read_bytes()).hexdigest() == digest, f"Changed file: {name}")
    print("Checksums passed.")
    runtime, partition, grid = scalability.analyse(DATA/"scalability", args.recompose)
    print("Verified 4,900 runtime measurements, 9,632 factorial cells and 397 ablation settings.")
    summary, curves, effects = quality.analyse(DATA/"quality")
    print("Verified 7,200 Iris dialogues and 148,026 moves across both feedback conditions.")
    tables = {"terminal":summary, "quality_curves":curves, "contrasts":effects, "capacity":partition}
    for name, frame in tables.items():
        ref = pd.read_csv(DATA/"tables"/(name+".csv"))
        check(list(ref) == list(frame) and len(ref) == len(frame), f"Table layout: {name}")
        for col in ref:
            if pd.api.types.is_numeric_dtype(ref[col]):
                close(frame[col], ref[col])
            else:
                check(frame[col].tolist() == ref[col].tolist(), f"Table labels: {name}.{col}")
    print("All four derived tables agree with the archived package.")
    print(summary.round(3).to_string(index=False))
    out = args.output or ROOT/"results"/"paper-2027"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(out/(name+".csv"), index=False, lineterminator="\n")
    from .figures import draw
    draw(out, runtime, partition, grid, curves)
    print("CSV tables, PNG previews and vector PDFs:", out.resolve())


if __name__ == "__main__":
    main()
