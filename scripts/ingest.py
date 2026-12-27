"""Raw data pack -> data/interim/gas_hourly.parquet + validation report (JSON).

Usage (from repo root):
    python scripts/ingest.py "data/raw/Triangle HPC Data Center.xlsx"
    python scripts/ingest.py --synthetic        # no sponsor data needed
Prints only shapes and flags, never values, so the console output is safe to share.
"""

from __future__ import annotations

import argparse
import json

from waste_heat_model.config import REPO_ROOT
from waste_heat_model.data.io import load_gas_figures, save_interim
from waste_heat_model.data.synthetic import make_synthetic_gas
from waste_heat_model.data.validate import validate_hourly


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", help="path to the sponsor data pack")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    if not args.synthetic and not args.xlsx:
        ap.error("give a path or --synthetic")

    df = make_synthetic_gas() if args.synthetic else load_gas_figures(args.xlsx)
    tag = "synthetic" if args.synthetic else "gas"
    out_dir = REPO_ROOT / ("data/synthetic" if args.synthetic else "data/interim")
    parquet_path = save_interim(df, out_dir / f"{tag}_hourly.parquet")
    report = validate_hourly(df)
    (out_dir / f"{tag}_validation.json").write_text(json.dumps(report.to_dict(), indent=2))

    print(f"rows={report.n_rows}  span={report.start} -> {report.end}")
    print("flags:", *(report.flags or ["none"]), sep="\n  - ")
    print(f"wrote {parquet_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
