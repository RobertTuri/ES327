"""Train and score the hourly demand models M0, M1 and M2 on two splits; results to outputs/.

Usage (from repo root):
    python scripts/fit_ml.py "path/to/bms_export.xlsx" --scenario central
    python scripts/fit_ml.py --synthetic        # no sponsor data needed
Models are trained from scratch in memory on every run and never saved (ML spec R5).
The console shows metrics, counts and chosen settings only, never data values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from waste_heat_model.baseline.model import SITE_TZ, daily_signature, split_blocked_weeks
from waste_heat_model.config import REPO_ROOT, load_config, provenance_note, values
from waste_heat_model.data.bms import bms_frame, load_bms
from waste_heat_model.data.synthetic import DEMO_YEAR, make_synthetic_bms
from waste_heat_model.ml.hourly import (
    FEATURES,
    MODELS,
    evaluate_splits,
    features,
    good_hours,
    holiday_dates,
    physics_kw,
    predict_hourly_kw,
    select_model,
)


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
                                 cp_kj_per_kg_k=params["properties.cp_water_kj_per_kg_k"],
                                 **DEMO_YEAR)
        hourly = bms_frame(raw, cfg)
        note = "SYNTHETIC DATA. " + note
    else:
        hourly = load_bms(args.xlsx, cfg)
    hourly = hourly.sort_index()

    daily, n_dropped = daily_signature(hourly, cfg)
    scores, models = evaluate_splits(hourly, daily, cfg)
    selected = select_model(scores.loc["blocked"], cfg)
    _, blocked_test = split_blocked_weeks(daily, cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "ml_metrics.csv", note, scores)
    feats = features(hourly["t_out_c"], holiday_dates(cfg))
    _plot_week_profile(models["blocked"].week_profile_kw, note, args.out / "ml_week_profile.png")
    test_rows = (good_hours(hourly) & pd.Index(hourly.index.tz_convert(SITE_TZ).date)
                 .isin(blocked_test.index)).to_numpy()
    _plot_importance(models["blocked"], feats[test_rows], hourly["q_kw"][test_rows], note,
                     params["ml.seed"], args.out / "ml_feature_importance.png")
    first_week = blocked_test.index[:7]
    week_rows = pd.Index(hourly.index.tz_convert(SITE_TZ).date).isin(first_week)
    _plot_test_week(models["blocked"], hourly[week_rows], feats[week_rows], note,
                    args.out / "ml_test_week.png")

    print(note)
    print(f"rows={len(hourly)}  good hours={int(good_hours(hourly).sum())}  "
          f"days kept={len(daily)}  days dropped={n_dropped}")
    print(scores.round(4).to_string())
    for split, model in models.items():
        print(f"{split} tree settings: {model.tree_settings}")
    print(f"selected on blocked weeks: {selected}")
    print(f"wrote {args.out}")
    return 0


def _write_csv(path: Path, note: str, df: pd.DataFrame) -> None:
    with path.open("w", newline="") as csv_file:
        csv_file.write(f"# {note}\n")
        df.to_csv(csv_file)


def _plot_week_profile(profile_kw: pd.Series, note: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    by_day = profile_kw.to_numpy().reshape(7, 24)
    ax.plot(by_day[:5].mean(axis=0), label="Mon-Fri (mean of the 5 days)")
    ax.plot(by_day[5], label="Saturday")
    ax.plot(by_day[6], label="Sunday and holidays")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Hour of day (UK time)", ylabel="Mean measured − physics (kW)",
           xticks=range(0, 24, 3), title="M1 hour-of-week profile, blocked-weeks training days")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(note, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_importance(model, feats: pd.DataFrame, measured_kw: pd.Series, note: str, seed: int,
                     path: Path) -> None:
    residual_kw = measured_kw.to_numpy() - physics_kw(model.baseline, feats)
    result = permutation_importance(model.trees, feats[FEATURES], residual_kw,
                                    scoring="neg_root_mean_squared_error", random_state=seed)
    order = np.argsort(result.importances_mean)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(FEATURES)[order], result.importances_mean[order],
            xerr=result.importances_std[order])
    ax.set(xlabel="Increase in RMSE when the input is shuffled (kW)",
           title="M2: which inputs the trees rely on (blocked-weeks test)")
    ax.grid(alpha=0.3)
    fig.suptitle(note, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_week(model, hourly: pd.DataFrame, feats: pd.DataFrame, note: str,
                    path: Path) -> None:
    local = hourly.index.tz_convert(SITE_TZ)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(local, hourly["q_kw"], "k.", ms=3, label="measured")
    for name in MODELS:
        ax.plot(local, predict_hourly_kw(model, name, feats), lw=1, label=name)
    ax.set(ylabel="Hourly heat (kW)", title="First blocked test week: measured vs M0, M1, M2")
    ax.grid(alpha=0.3)
    ax.legend(ncols=4)
    fig.suptitle(note, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
