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
    daily_signature,
    dhw_split,
    normalised_mean_bias,
    normalised_rmse,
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
    args = ap.parse_args()
    if not args.synthetic and not args.xlsx:
        ap.error("give a path or --synthetic")

    cfg = load_config(args.scenario, local=not args.synthetic)
    params = values(cfg)
    note = provenance_note(cfg)
    if args.synthetic:
        raw = make_synthetic_bms(rho_kg_m3=params["properties.rho_water_kg_per_m3"],
                                 cp_kj_per_kg_k=params["properties.cp_water_kj_per_kg_k"])
        hourly = bms_frame(raw, cfg)
        note = "SYNTHETIC DATA. " + note
    else:
        hourly = load_bms(args.xlsx, cfg)

    report = validate_hourly(hourly, nonneg_cols=("vdot1_l_s", "vdot2_l_s"))
    daily, n_dropped = daily_signature(hourly, cfg)
    train, test = split_by_time(daily, params["baseline.test_fraction"])
    model = BaselineDemandModel.from_config(cfg).fit(train, train["q_kw"])
    fit = model.fit_result
    dhw_kw, other_base_kw = dhw_split(fit.q_base_kw, params["baseline.dhw_share_of_q_base"])

    daily["q_pred_kw"] = predict_change_point(fit, daily["t_out_c"])
    daily["split"] = "train"
    daily.loc[test.index, "split"] = "test"
    metrics = {}
    for name, part in daily.groupby("split"):
        metrics[f"normalised_rmse_{name}"] = normalised_rmse(part["q_kw"], part["q_pred_kw"])
        metrics[f"normalised_mean_bias_{name}"] = normalised_mean_bias(part["q_kw"],
                                                                       part["q_pred_kw"])
    results = {"q_base_kw": fit.q_base_kw, "ua_kw_per_k": fit.ua_kw_per_k,
               "t_bal_c": fit.t_bal_c, "dhw_kw": dhw_kw, "other_base_kw": other_base_kw,
               "n_train_days": fit.n_days, "n_test_days": len(test), **metrics}

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "baseline_fit.csv", note,
               daily.rename(columns={"q_kw": "q_measured_kw"})
               [["t_out_c", "q_measured_kw", "q_pred_kw", "split"]])
    _write_csv(args.out / "baseline_params.csv", note,
               pd.Series(results, name="value").rename_axis("parameter").to_frame())
    _plot(daily, fit, note, args.out / "baseline_fit.png")

    print(note)
    print(f"rows={report.n_rows}  bad hours={int(hourly['bad_hour'].sum())}  "
          f"days kept={len(daily)}  days dropped={n_dropped}")
    print("validation flags:", *(report.flags or ["none"]), sep="\n  - ")
    for name, value in results.items():
        print(f"{name:>30} = {value:.4g}")
    print(f"wrote {args.out}")
    return 0


def _write_csv(path: Path, note: str, df: pd.DataFrame) -> None:
    with path.open("w", newline="") as csv_file:
        csv_file.write(f"# {note}\n")
        df.to_csv(csv_file)


def _plot(daily: pd.DataFrame, fit, note: str, path: Path) -> None:
    fig, (ax_signature, ax_timeline) = plt.subplots(2, 1, figsize=(9, 9))
    for name, part in daily.groupby("split"):
        ax_signature.scatter(part["t_out_c"], part["q_kw"], s=12, label=name)
    t_out_sorted_c = pd.Series(sorted(daily["t_out_c"]))
    ax_signature.plot(t_out_sorted_c, predict_change_point(fit, t_out_sorted_c), "k-",
                      label="fit")
    ax_signature.set(xlabel="Daily mean outdoor temperature (°C)",
                     ylabel="Daily mean heat (kW)")
    ax_signature.legend()
    dates = pd.to_datetime(daily.index)
    ax_timeline.plot(dates, daily["q_kw"], ".", label="measured")
    ax_timeline.plot(dates, daily["q_pred_kw"], "-", label="predicted")
    ax_timeline.set(ylabel="Daily mean heat (kW)")
    ax_timeline.legend()
    fig.suptitle(f"Change-point baseline\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
