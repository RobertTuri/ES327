"""Monte Carlo of the status-quo gas case between the three scenario files; results to outputs/.

Usage (from repo root):
    python scripts/run_monte_carlo.py "path/to/bms_export.xlsx"
    python scripts/run_monte_carlo.py --synthetic        # no sponsor data needed
There is no --scenario: every run samples between all three scenario files.
The hourly demand model is trained once, in memory (scripts/fit_ml.py explains the models):
M0-M2 are scored on blocked weeks, the selected one is refitted on all days, and every run
turns its predicted heat over the data period into boiler gas, cost and CO2e. None of the
sampled parameters changes the training, and a check stops the run if one ever does (R7).
The console shows counts and timing only, never data or KPI values.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from waste_heat_model.baseline.model import daily_signature
from waste_heat_model.config import REPO_ROOT, load_config, provenance_note, values
from waste_heat_model.data.bms import bms_frame, load_bms
from waste_heat_model.data.synthetic import DEMO_YEAR, make_synthetic_bms
from waste_heat_model.ml.hourly import (
    check_training_keys_fixed,
    evaluate_splits,
    hourly_demand,
    select_model,
    train_hourly_model,
)
from waste_heat_model.scenarios.monte_carlo import (
    kpi_summary,
    parameter_ranges,
    rank_sensitivity,
    run_monte_carlo,
)
from waste_heat_model.scenarios.runner import SCENARIOS, status_quo_gas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", help="path to the BMS export")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--samples", type=int, help="override mc.n_samples")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs")
    args = ap.parse_args()
    if not args.synthetic and not args.xlsx:
        ap.error("give a path or --synthetic")

    configs = {name: load_config(name, local=not args.synthetic) for name in SCENARIOS}
    central = values(configs["central"])
    note = provenance_note(configs["central"])
    if args.synthetic:
        raw = make_synthetic_bms(rho_kg_m3=central["properties.rho_water_kg_per_m3"],
                                 cp_kj_per_kg_k=central["properties.cp_water_kj_per_kg_k"],
                                 **DEMO_YEAR)
        hourly = bms_frame(raw, configs["central"])
        note = "SYNTHETIC DATA. " + note
    else:
        hourly = load_bms(args.xlsx, configs["central"])

    input_names = list(parameter_ranges(configs).index)
    check_training_keys_fixed(input_names)
    start_s = time.perf_counter()
    daily, _ = daily_signature(hourly, configs["central"])
    scores, _ = evaluate_splits(hourly, daily, configs["central"])
    selected = select_model(scores.loc["blocked"], configs["central"])
    model = train_hourly_model(hourly, daily, daily.index.min(), configs["central"],
                               "week_groups")
    weather = hourly.loc[hourly["t_out_c"].notna(), ["t_out_c"]]
    # Hourly kW summed over the hours is kWh; the period is the data period, not a design year.
    heat_kwh = hourly_demand(model, selected, weather, configs["central"]).heat_demand_kw.sum()
    training_s = time.perf_counter() - start_s

    def kpi_fn(cfg: dict) -> dict[str, float]:
        return status_quo_gas(heat_kwh, cfg)

    n_samples = args.samples or central["mc.n_samples"]
    start_s = time.perf_counter()
    results = run_monte_carlo(kpi_fn, configs, n_samples, central["mc.seed"])
    seconds_per_run = (time.perf_counter() - start_s) / n_samples

    kpi_names = [c for c in results.columns if c not in input_names]
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "mc_samples.csv", note, results.rename_axis("run"))
    _write_csv(args.out / "mc_summary.csv", note,
               kpi_summary(results, kpi_names, central["mc.summary_quantiles"]))
    sensitivity = rank_sensitivity(results, input_names, kpi_names)
    _write_csv(args.out / "mc_sensitivity.csv", note, sensitivity)
    _plot_histograms(results, kpi_names, note, args.out / "mc_histograms.png")
    _plot_tornado(sensitivity, note, args.out / "mc_tornado.png")

    print(note)
    print(f"demand model={selected}  training seconds={training_s:.3g}")
    print(f"runs={n_samples}  sampled inputs={len(input_names)}  KPIs={len(kpi_names)}  "
          f"seconds per run={seconds_per_run:.3g}")
    print(f"wrote {args.out}")
    return 0


def _write_csv(path: Path, note: str, df: pd.DataFrame) -> None:
    with path.open("w", newline="") as csv_file:
        csv_file.write(f"# {note}\n")
        df.to_csv(csv_file)


def _plot_histograms(results: pd.DataFrame, kpi_names: list[str], note: str,
                     path: Path) -> None:
    fig, axes = plt.subplots(1, len(kpi_names), figsize=(4 * len(kpi_names), 4), squeeze=False)
    for ax, name in zip(axes[0], kpi_names, strict=True):
        ax.hist(results[name], bins=30)
        ax.set(xlabel=name, ylabel="Runs")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Monte Carlo, status-quo gas over the data period\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_tornado(sensitivity: pd.DataFrame, note: str, path: Path) -> None:
    fig, axes = plt.subplots(1, sensitivity.shape[1], figsize=(4 * sensitivity.shape[1], 4),
                             squeeze=False)
    for ax, name in zip(axes[0], sensitivity.columns, strict=True):
        ranked = sensitivity[name].sort_values(key=abs)
        ax.barh(ranked.index, ranked)
        ax.axvline(0, color="k", lw=0.8)
        ax.set(title=name, xlabel="Spearman rank correlation", xlim=(-1, 1))
        ax.grid(alpha=0.3)
    fig.suptitle(f"Which inputs drive each KPI\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
