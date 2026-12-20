"""Baseline host-building heat-demand model (box 2, Demand). Milestone: validated 18 Dec.

v0 model form (decision 0002): a change-point energy signature on DAILY means,

    Q = Q_base + UA * max(T_bal - T_out, 0)

In words: a flat base load Q_base (kW) on warm days, plus a heat loss that grows by UA (kW/K)
for every degree the outdoor temperature falls below the balance temperature T_bal (degC).
T_bal is found by grid search; Q_base and UA by least squares at each grid point.

Q_base holds the hot-water (DHW) load as well as losses and any other constant load
(assumption B1); `dhw_split` reports the DHW share of it. The fit is calibrated on measured
LTHW heat from the two metered circuits, which are assumed to cover all the heating (B2), over
one heating season (decision 0004).

Acceptance: ASHRAE Guideline 14 CV(RMSE)/NMBE limits are commonly used; verify the current
thresholds and the degrees-of-freedom convention from the guideline itself before quoting them.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from waste_heat_model.config import values
from waste_heat_model.interfaces import DemandResult

SITE_TZ = "Europe/London"  # days are UK local days (assumption: occupancy follows local days)


def cv_rmse(measured, predicted) -> float:
    m, p = np.asarray(measured, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((m - p) ** 2)) / np.mean(m))


def nmbe(measured, predicted) -> float:
    m, p = np.asarray(measured, float), np.asarray(predicted, float)
    return float(np.sum(m - p) / (len(m) * np.mean(m)))


@dataclass(frozen=True)
class ChangePointFit:
    q_base_kw: float
    ua_kw_per_k: float
    t_bal_c: float
    sse: float      # sum of squared errors at the best T_bal, kW^2
    n_days: int


def t_bal_grid(cfg: dict) -> np.ndarray:
    """Balance-temperature grid from the YAML (min, max, step), endpoints included."""
    v = values(cfg)
    lo, hi = v["baseline.t_bal_grid_min_c"], v["baseline.t_bal_grid_max_c"]
    step = v["baseline.t_bal_grid_step_k"]
    return np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)


def daily_signature(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, int]:
    """Hourly BMS frame -> daily means of q_kw and t_out_c over good hours only.

    Days are UK local days. A day with fewer than baseline.min_good_hours_per_day good hours
    is dropped. Returns (daily frame indexed by local date, number of days dropped).
    """
    min_hours = values(cfg)["baseline.min_good_hours_per_day"]
    good = ~df["bad_hour"] & df["q_kw"].notna() & df["t_out_c"].notna()
    day = pd.Index(df.index.tz_convert(SITE_TZ).date, name="date")
    g = df.loc[good.to_numpy(), ["t_out_c", "q_kw"]].groupby(day[good.to_numpy()])
    daily = g.mean()
    daily["n_good_hours"] = g.size()
    n_days_total = day.nunique()
    daily = daily[daily["n_good_hours"] >= min_hours]
    return daily, int(n_days_total - len(daily))


def fit_change_point(t_out_c, q_kw, grid_c) -> ChangePointFit:
    """Grid search over T_bal; least squares Q = a + b * max(T_bal - T_out, 0) at each point.

    Keeps the T_bal with the lowest SSE (the first one on a tie). Warns if that T_bal is on an
    edge of the grid (widen the grid) or if UA comes out negative (no physical meaning).
    """
    t, q = np.asarray(t_out_c, float), np.asarray(q_kw, float)
    grid = np.asarray(grid_c, float)
    if len(t) < 3:
        raise ValueError("need at least 3 days to fit 3 parameters")
    best = None
    for i, tb in enumerate(grid):
        a_mat = np.column_stack([np.ones_like(t), np.clip(tb - t, 0, None)])
        coef, *_ = np.linalg.lstsq(a_mat, q, rcond=None)
        sse = float(np.sum((q - a_mat @ coef) ** 2))
        if best is None or sse < best[0]:
            best = (sse, i, coef)
    sse, i, (a, b) = best
    if i in (0, len(grid) - 1):
        warnings.warn("best T_bal is on the edge of the search grid; widen the grid",
                      stacklevel=2)
    if b < -1e-9:  # tolerance for round-off when the true slope is zero
        warnings.warn("fitted UA is negative; check the data and the model form", stacklevel=2)
    return ChangePointFit(float(a), float(b), float(grid[i]), sse, len(t))


def predict_change_point(fit: ChangePointFit, t_out_c) -> np.ndarray:
    """Q = Q_base + UA * max(T_bal - T_out, 0), kW."""
    return fit.q_base_kw + fit.ua_kw_per_k * np.clip(fit.t_bal_c - np.asarray(t_out_c, float),
                                                     0, None)


def split_by_time(daily: pd.DataFrame, test_fraction: float):
    """First block trains, last block tests. Never shuffled (decision 0002)."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    daily = daily.sort_index()
    n_test = max(1, math.ceil(len(daily) * test_fraction))
    return daily.iloc[:-n_test], daily.iloc[-n_test:]


def dhw_split(q_base_kw: float, dhw_share: float) -> tuple[float, float]:
    """Split the fitted base load into (DHW kW, other base load kW). Assumption B1."""
    if not 0 <= dhw_share <= 1:
        raise ValueError("dhw_share must be between 0 and 1")
    dhw = dhw_share * q_base_kw
    return dhw, q_base_kw - dhw


class BaselineDemandModel:
    """Change-point baseline behind the DemandModel interface. Works on DAILY data in v0."""

    def __init__(self, grid_c):
        self.grid_c = np.asarray(grid_c, float)
        self.fit_: ChangePointFit | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> BaselineDemandModel:
        return cls(t_bal_grid(cfg))

    def fit(self, weather: pd.DataFrame, heat_kw: pd.Series) -> BaselineDemandModel:
        self.fit_ = fit_change_point(weather["t_out_c"], heat_kw, self.grid_c)
        return self

    def predict(self, weather: pd.DataFrame) -> DemandResult:
        q = predict_change_point(self.fit_, weather["t_out_c"])
        return DemandResult(heat_demand_kw=pd.Series(q, index=weather.index, name="q_kw"))
