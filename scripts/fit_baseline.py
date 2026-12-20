"""Fit the change-point baseline to the BMS export and write fit, parameters and plot to outputs/.

Usage (from repo root):
    python scripts/fit_baseline.py "path/to/bms_export.xlsx" --scenario central
    python scripts/fit_baseline.py --synthetic        # no sponsor data needed
The console shows fitted parameters, metrics and counts only, never data values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from waste_heat_model.baseline.model import (
    BaselineDemandModel,
    cv_rmse,
    daily_signature,
    dhw_split,
    nmbe,
    predict_change_point,
    split_by_time,
)
from waste_heat_model.config import REPO_ROOT, load_config, provenance_note, values
from waste_heat_model.data.bms import bms_frame, load_bms
from waste_heat_model.data.synthetic import make_synthetic_bms
from waste_heat_model.data.validate import validate_hourly


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", help="path to the BMS export")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scenario", default="central")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs")
    a = ap.parse_args()
    if not a.synthetic and not a.xlsx:
        ap.error("give a path or --synthetic")

    cfg = load_config(a.scenario, local=not a.synthetic)
    v = values(cfg)
    note = provenance_note(cfg)
    if a.synthetic:
        raw = make_synthetic_bms(rho_kg_m3=v["properties.rho_water_kg_per_m3"],
                                 cp_kj_per_kg_k=v["properties.cp_water_kj_per_kg_k"])
        hourly = bms_frame(raw, cfg)
        note = "SYNTHETIC DATA. " + note
    else:
        hourly = load_bms(a.xlsx, cfg)

    report = validate_hourly(hourly, nonneg_cols=("vdot1_l_s", "vdot2_l_s"))
    daily, n_dropped = daily_signature(hourly, cfg)
    train, test = split_by_time(daily, v["baseline.test_fraction"])
    model = BaselineDemandModel.from_config(cfg).fit(train, train["q_kw"])
    f = model.fit_
    dhw_kw, other_kw = dhw_split(f.q_base_kw, v["baseline.dhw_share_of_q_base"])

    daily["q_pred_kw"] = predict_change_point(f, daily["t_out_c"])
    daily["split"] = "train"
    daily.loc[test.index, "split"] = "test"
    metrics = {}
    for name, part in daily.groupby("split"):
        metrics[f"cv_rmse_{name}"] = cv_rmse(part["q_kw"], part["q_pred_kw"])
        metrics[f"nmbe_{name}"] = nmbe(part["q_kw"], part["q_pred_kw"])
    params = {"q_base_kw": f.q_base_kw, "ua_kw_per_k": f.ua_kw_per_k, "t_bal_c": f.t_bal_c,
              "dhw_kw": dhw_kw, "other_base_kw": other_kw, "n_train_days": f.n_days,
              "n_test_days": len(test), **metrics}

    a.out.mkdir(parents=True, exist_ok=True)
    _write_csv(a.out / "baseline_fit.csv", note,
               daily.rename(columns={"q_kw": "q_measured_kw"})
               [["t_out_c", "q_measured_kw", "q_pred_kw", "split"]])
    _write_csv(a.out / "baseline_params.csv", note,
               pd.Series(params, name="value").rename_axis("parameter").to_frame())
    _plot(daily, f, note, a.out / "baseline_fit.png")

    print(note)
    print(f"rows={report.n_rows}  bad hours={int(hourly['bad_hour'].sum())}  "
          f"days kept={len(daily)}  days dropped={n_dropped}")
    print("validation flags:", *(report.flags or ["none"]), sep="\n  - ")
    for k, val in params.items():
        print(f"{k:>14} = {val:.4g}")
    print(f"wrote {a.out}")
    return 0


def _write_csv(path: Path, note: str, df: pd.DataFrame) -> None:
    with path.open("w", newline="") as fh:
        fh.write(f"# {note}\n")
        df.to_csv(fh)


def _plot(daily: pd.DataFrame, f, note: str, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9))
    for name, part in daily.groupby("split"):
        ax1.scatter(part["t_out_c"], part["q_kw"], s=12, label=name)
    t = pd.Series(sorted(daily["t_out_c"]))
    ax1.plot(t, predict_change_point(f, t), "k-", label="fit")
    ax1.set(xlabel="Daily mean outdoor temperature (°C)", ylabel="Daily mean heat (kW)")
    ax1.legend()
    dates = pd.to_datetime(daily.index)
    ax2.plot(dates, daily["q_kw"], ".", label="measured")
    ax2.plot(dates, daily["q_pred_kw"], "-", label="predicted")
    ax2.set(ylabel="Daily mean heat (kW)")
    ax2.legend()
    fig.suptitle(f"Change-point baseline\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
