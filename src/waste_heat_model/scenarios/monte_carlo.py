"""Monte Carlo over the three scenario files (box 5, Evaluation). Gate 1 stretch, decision 0007.

Every numeric parameter whose value differs between the conservative, central and optimistic
files is sampled from a triangular distribution: low and high are the smallest and largest of
its three values, the most likely value is the central one (S1, S2). Samples are drawn by Latin
hypercube (S3), each parameter independently of the others (S4). Parameters that are the same
in all three files stay fixed.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from scipy import stats
from scipy.stats import qmc

from waste_heat_model.config import values


def parameter_ranges(configs: dict[str, dict]) -> pd.DataFrame:
    """{scenario name: flat config} -> low, mode, high per sampled key (dotted key index)."""
    scenario_values = [values(cfg) for cfg in configs.values()]
    central = values(configs["central"])
    rows = {}
    for key, mode in central.items():
        if isinstance(mode, bool) or not isinstance(mode, int | float):
            continue
        candidates = [v[key] for v in scenario_values]
        if min(candidates) != max(candidates):
            rows[key] = {"low": min(candidates), "mode": mode, "high": max(candidates)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["low", "mode", "high"])


def sample_inputs(ranges: pd.DataFrame, n_samples: int, seed: int) -> pd.DataFrame:
    """Latin hypercube samples, one column per key, pushed through the triangular inverse CDF."""
    u = qmc.LatinHypercube(d=len(ranges), seed=seed).random(n_samples)
    width = ranges["high"] - ranges["low"]
    shape = (ranges["mode"] - ranges["low"]) / width
    sampled = stats.triang.ppf(u, shape.to_numpy(), loc=ranges["low"].to_numpy(),
                               scale=width.to_numpy())
    return pd.DataFrame(sampled, columns=ranges.index)


def config_for_sample(central_cfg: dict, sample: pd.Series) -> dict:
    """The central config with the sampled values swapped in; unit, source and status kept."""
    return {key: {**param, "value": float(sample[key])} if key in sample.index else param
            for key, param in central_cfg.items()}


def run_monte_carlo(kpi_fn: Callable[[dict], dict[str, float]], configs: dict[str, dict],
                    n_samples: int, seed: int) -> pd.DataFrame:
    """Run kpi_fn once per sample. One row per run: the sampled inputs, then the KPIs."""
    samples = sample_inputs(parameter_ranges(configs), n_samples, seed)
    kpis = pd.DataFrame([kpi_fn(config_for_sample(configs["central"], row))
                         for _, row in samples.iterrows()])
    return samples.join(kpis)


def kpi_summary(results: pd.DataFrame, kpi_names: list[str],
                quantiles: list[float]) -> pd.DataFrame:
    """Quantiles of each KPI over the runs: one row per KPI, one column per quantile."""
    return results[kpi_names].quantile(quantiles).T


def rank_sensitivity(results: pd.DataFrame, input_names: list[str],
                     kpi_names: list[str]) -> pd.DataFrame:
    """Spearman rank correlation of each sampled input (rows) with each KPI (columns).

    +1: the KPI always rises when the input rises; 0: no consistent link. A KPI that does not
    vary gives NaN.
    """
    return results[input_names + kpi_names].corr(method="spearman").loc[input_names, kpi_names]
