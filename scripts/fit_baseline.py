"""Fit the change-point baseline to the BMS export and write fit, parameters and plots to outputs/.

Usage (from repo root):
    python scripts/fit_baseline.py "path/to/bms_export.xlsx" --scenario central
    python scripts/fit_baseline.py --synthetic        # no sponsor data needed
The console shows fitted parameters, metrics and counts only, never data values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from waste_heat_model.baseline.model import (
    SITE_TZ,
    BaselineDemandModel,
    daily_signature,
    dhw_split,
    hourly_residual_kw,
    normalised_mean_bias,
    normalised_rmse,
    predict_change_point,
    split_blocked_weeks,
    split_by_time,
)
from waste_heat_model.config import REPO_ROOT, load_config, provenance_note, values
from waste_heat_model.data.bms import bms_frame, load_bms
from waste_heat_model.data.synthetic import make_synthetic_bms
from waste_heat_model.data.validate import validate_hourly

MEASURED_VARIABLES = {
    "t_out_c": "Outdoor temperature (°C)",
    "t_flow1_c": "Circuit 1 flow temperature (°C)",
    "t_ret1_c": "Circuit 1 return temperature (°C)",
    "t_flow2_c": "Circuit 2 flow temperature (°C)",
    "t_ret2_c": "Circuit 2 return temperature (°C)",
    "vdot1_l_s": "Circuit 1 volume flow (L/s)",
    "vdot2_l_s": "Circuit 2 volume flow (L/s)",
}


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
    # Two independent fits (decision 0002): blocked weeks is the main score; the forecast
    # stress test trains on the first block only, because the blocked fit has seen its days.
    splits = {"blocked": split_blocked_weeks(daily, cfg),
              "forecast": split_by_time(daily, params["baseline.test_fraction"])}
    fits = {name: BaselineDemandModel.from_config(cfg).fit(train, train["q_kw"]).fit_result
            for name, (train, _) in splits.items()}
    fit = fits["blocked"]
    train, test = splits["blocked"]
    dhw_kw, other_base_kw = dhw_split(fit.q_base_kw, params["baseline.dhw_share_of_q_base"])

    daily["q_pred_kw"] = predict_change_point(fit, daily["t_out_c"])
    daily["split"] = "buffer"
    daily.loc[train.index, "split"] = "train"
    daily.loc[test.index, "split"] = "test"
    metrics = {}
    for name, (split_train, split_test) in splits.items():
        for part_name, part in (("train", split_train), ("test", split_test)):
            q_pred_kw = predict_change_point(fits[name], part["t_out_c"])
            metrics[f"normalised_rmse_{name}_{part_name}"] = normalised_rmse(part["q_kw"],
                                                                             q_pred_kw)
            metrics[f"normalised_mean_bias_{name}_{part_name}"] = normalised_mean_bias(
                part["q_kw"], q_pred_kw)
    forecast_fit = fits["forecast"]
    results = {"q_base_kw": fit.q_base_kw, "ua_kw_per_k": fit.ua_kw_per_k,
               "t_bal_c": fit.t_bal_c, "dhw_kw": dhw_kw, "other_base_kw": other_base_kw,
               "n_train_days": fit.n_days, "n_test_days": len(test),
               "forecast_q_base_kw": forecast_fit.q_base_kw,
               "forecast_ua_kw_per_k": forecast_fit.ua_kw_per_k,
               "forecast_t_bal_c": forecast_fit.t_bal_c,
               "forecast_n_test_days": len(splits["forecast"][1]), **metrics}

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "baseline_fit.csv", note,
               daily.rename(columns={"q_kw": "q_measured_kw"})
               [["t_out_c", "q_measured_kw", "q_pred_kw", "split"]])
    _write_csv(args.out / "baseline_params.csv", note,
               pd.Series(results, name="value").rename_axis("parameter").to_frame())
    _plot(daily, fit, note, args.out / "baseline_fit.png")
    residual_kw = hourly_residual_kw(hourly, fit)
    _plot_diagnostics(hourly, residual_kw[np.isin(residual_kw.index.date, train.index)], train,
                      fit, cfg["data_centre.it_heat_kw"], note,
                      args.out / "baseline_diagnostics.png")
    _plot_correlations(hourly, note, args.out)

    print(note)
    print(f"rows={report.n_rows}  bad hours={int(hourly['bad_hour'].sum())}  "
          f"days kept={len(daily)}  days dropped={n_dropped}")
    print("validation flags:", *(report.flags or ["none"]), sep="\n  - ")
    for name, value in results.items():
        print(f"{name:>36} = {value:.4g}")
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
    ax_timeline.grid(alpha=0.3)
    ax_temperature = ax_timeline.twinx()
    ax_temperature.plot(dates, daily["t_out_c"], "r:", lw=1, label="outdoor temperature")
    ax_temperature.set_ylabel("Daily mean outdoor temperature (°C)")
    lines = ax_timeline.get_lines() + ax_temperature.get_lines()
    ax_timeline.legend(lines, [line.get_label() for line in lines], ncols=3,
                       loc="lower center", bbox_to_anchor=(0.5, 1))
    fig.suptitle(f"Change-point baseline\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_diagnostics(hourly: pd.DataFrame, residual_kw: pd.Series, train: pd.DataFrame, fit,
                      data_centre_heat: dict, note: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (ax_schedule, ax_lag), (ax_bad, ax_duration) = axes

    is_weekend = residual_kw.index.day_of_week >= 5
    for label, part in (("Mon-Fri", residual_kw[~is_weekend]),
                        ("Sat-Sun", residual_kw[is_weekend])):
        ax_schedule.plot(part.groupby(part.index.hour).mean(), label=label)
    ax_schedule.axhline(0, color="k", lw=0.8)
    ax_schedule.set(title="Schedule the baseline misses", xlabel="Hour of day (UK time)",
                    ylabel="Mean measured − predicted (kW)", xticks=range(0, 24, 3))
    ax_schedule.legend()

    t_out_by_day_c = train["t_out_c"].set_axis(pd.to_datetime(train.index)).asfreq("D")
    warmer_yesterday_k = (t_out_by_day_c.shift(1) - t_out_by_day_c).dropna()
    residual_by_day_kw = train["q_kw"] - predict_change_point(fit, train["t_out_c"])
    residual_by_day_kw = residual_by_day_kw.set_axis(pd.to_datetime(train.index))
    is_weekend = warmer_yesterday_k.index.day_of_week >= 5
    for label, part in (("Mon-Fri", warmer_yesterday_k[~is_weekend]),
                        ("Sat-Sun", warmer_yesterday_k[is_weekend])):
        ax_lag.scatter(part, residual_by_day_kw[part.index], s=12, label=label)
    ax_lag.legend()
    ax_lag.axhline(0, color="k", lw=0.8)
    ax_lag.set(title="Heat stored in the building from the day before",
               xlabel="Yesterday minus today, mean outdoor temperature (K)",
               ylabel="Daily measured − predicted (kW)")

    bad_hour = hourly["bad_hour"].tz_convert(SITE_TZ)
    bad_share = bad_hour.groupby([bad_hour.index.strftime("%Y-%m"), bad_hour.index.hour]).mean()
    bad_share = bad_share.unstack()
    image = ax_bad.imshow(100 * bad_share, aspect="auto", cmap="Blues", vmin=0)
    ax_bad.set(title="When bad hours happen", xlabel="Hour of day (UK time)",
               xticks=range(0, 24, 3), yticks=range(len(bad_share)), yticklabels=bad_share.index)
    fig.colorbar(image, ax=ax_bad, label="Hours flagged bad (%)")

    heat_sorted_kw = np.sort(hourly.loc[~hourly["bad_hour"], "q_kw"])[::-1]
    ax_duration.plot(heat_sorted_kw, label="measured heat")
    data_centre_kw, status = data_centre_heat["value"], data_centre_heat["status"]
    ax_duration.axhline(data_centre_kw, color="k", ls="--", lw=1,
                        label=f"data-centre heat ({status}), {data_centre_kw:g} kW")
    ax_duration.set(title="Load duration curve", xlabel="Good hours at or above this load",
                    ylabel="Hourly heat (kW)", ylim=(0, None))
    ax_duration.legend()

    for ax in (ax_schedule, ax_lag, ax_duration):
        ax.grid(alpha=0.3)
    fig.suptitle(f"Baseline diagnostics\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_correlations(hourly: pd.DataFrame, note: str, out: Path) -> None:
    good = hourly[~hourly["bad_hour"]]
    for column, label in MEASURED_VARIABLES.items():
        pearson_r = good[column].corr(good["q_kw"])
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(good[column], good["q_kw"], s=5, alpha=0.3)
        ax.grid(alpha=0.3)
        ax.set(xlabel=label, ylabel="Hourly heat, both circuits (kW)")
        ax.set_title(f"Heat demand against {label.partition(' (')[0].lower()}, "
                     f"Pearson r = {pearson_r:.2f}")
        fig.suptitle(note, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"correlation_{column}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
