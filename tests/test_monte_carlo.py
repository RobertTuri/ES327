"""Box 5: Monte Carlo between the scenario files and the status-quo gas KPI. Synthetic only."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from waste_heat_model.config import REPO_ROOT, load_config, provenance_note
from waste_heat_model.scenarios.monte_carlo import (
    config_for_sample,
    kpi_summary,
    parameter_ranges,
    rank_sensitivity,
    run_monte_carlo,
    sample_inputs,
)
from waste_heat_model.scenarios.runner import SCENARIOS, status_quo_gas

CONFIGS = {name: load_config(name) for name in SCENARIOS}

# Worked example, B1 DHW share: conservative 1.0, central 0.5, optimistic 0.25
# -> triangular(0.25, 0.5, 1.0), mean (0.25 + 0.5 + 1.0) / 3 = 0.5833.
B1_RANGE = pd.DataFrame({"low": [0.25], "mode": [0.5], "high": [1.0]},
                        index=["baseline.dhw_share_of_q_base"])


def _param(value):
    return {"value": value, "unit": "-", "source": "test", "status": "placeholder"}


def _toy_configs():
    return {name: {"x": _param(x), "y": _param(y), "fixed": _param(3.0), "label": _param("a")}
            for name, x, y in (("conservative", 0.0, 10.0), ("central", 1.0, 20.0),
                               ("optimistic", 2.0, 30.0))}


def test_ranges_come_from_the_three_scenario_files():
    ranges = parameter_ranges(CONFIGS)
    assert ranges.loc["baseline.dhw_share_of_q_base"].tolist() == [0.25, 0.5, 1.0]


def test_only_numbers_that_differ_between_scenarios_are_sampled():
    assert parameter_ranges(_toy_configs()).index.tolist() == ["x", "y"]


def test_triangular_mean_matches_worked_example():
    samples = sample_inputs(B1_RANGE, 10_000, seed=0)["baseline.dhw_share_of_q_base"]
    assert samples.mean() == pytest.approx(0.5833, abs=0.005)
    assert samples.min() >= 0.25 and samples.max() <= 1.0


def test_latin_hypercube_puts_one_sample_in_each_quarter():
    samples = sample_inputs(B1_RANGE, 4, seed=0)["baseline.dhw_share_of_q_base"]
    cdf = stats.triang.cdf(samples, (0.5 - 0.25) / 0.75, loc=0.25, scale=0.75)
    assert sorted(np.floor(4 * cdf).astype(int)) == [0, 1, 2, 3]


def test_same_seed_repeats_and_different_seed_differs():
    ranges = parameter_ranges(CONFIGS)
    a, b = sample_inputs(ranges, 50, seed=1), sample_inputs(ranges, 50, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert not sample_inputs(ranges, 50, seed=2).equals(a)


def test_sampled_value_replaces_only_the_value():
    central = CONFIGS["central"]
    cfg = config_for_sample(central, pd.Series({"baseline.dhw_share_of_q_base": 0.7}))
    key = "baseline.dhw_share_of_q_base"
    assert cfg[key] == {**central[key], "value": 0.7}
    assert cfg["mc.seed"] == central["mc.seed"]


def test_rank_sensitivity_finds_the_input_that_drives_the_kpi():
    results = run_monte_carlo(lambda cfg: {"k": 2 * cfg["x"]["value"]}, _toy_configs(),
                              n_samples=200, seed=0)
    sensitivity = rank_sensitivity(results, ["x", "y"], ["k"])
    assert sensitivity.loc["x", "k"] == pytest.approx(1.0)
    assert abs(sensitivity.loc["y", "k"]) < 0.15


def test_summary_quantiles_by_hand():
    results = pd.DataFrame({"k": np.arange(1.0, 102.0)})   # 1, 2, ..., 101
    summary = kpi_summary(results, ["k"], [0.05, 0.5, 0.95])
    assert summary.loc["k"].tolist() == pytest.approx([6.0, 51.0, 96.0])


def test_status_quo_gas_worked_example():
    # 1,000,000 kWh heat / 0.85 = 1,176,471 kWh gas; x 0.06 GBP = 70,588; x 0.18 kg = 211,765 kg
    cfg = {"heating_system.boiler_efficiency": _param(0.85),
           "economics.gas_price_gbp_per_kwh": _param(0.06),
           "carbon.gas_kgco2e_per_kwh": _param(0.18)}
    kpis = status_quo_gas(1_000_000, cfg)
    assert kpis["gas_kwh"] == pytest.approx(1_176_470.6, rel=1e-6)
    assert kpis["gas_cost_gbp"] == pytest.approx(70_588.2, rel=1e-6)
    assert kpis["gas_co2e_kg"] == pytest.approx(211_764.7, rel=1e-6)


def test_synthetic_run_writes_provenance_tagged_outputs(tmp_path):
    script = REPO_ROOT / "scripts" / "run_monte_carlo.py"
    subprocess.run([sys.executable, str(script), "--synthetic", "--samples", "20",
                    "--out", str(tmp_path)], check=True, capture_output=True)
    note = "SYNTHETIC DATA. " + provenance_note(CONFIGS["central"])
    for name in ("mc_samples.csv", "mc_summary.csv", "mc_sensitivity.csv"):
        assert (tmp_path / name).read_text().splitlines()[0] == f"# {note}"
    assert {path.name for path in tmp_path.glob("*.png")} == {"mc_histograms.png",
                                                               "mc_tornado.png"}
    samples = pd.read_csv(tmp_path / "mc_samples.csv", comment="#", index_col=0)
    assert len(samples) == 20
