"""Baseline host-building heat-demand model (box 2, Demand).

v0 model form (decision 0002): a change-point energy signature on DAILY means,

    Q = Q_base + UA * max(T_bal - T_out, 0)

In words: a flat base load Q_base (kW) on warm days, plus a heat loss that grows by UA (kW/K)
for every degree the outdoor temperature falls below the balance temperature T_bal (degC).
T_bal is found by grid search; Q_base and UA by least squares at each grid point.

Q_base holds the hot-water (DHW) load as well as losses and any other constant load
(assumption B1); `dhw_split` reports the DHW share of it. The fit is calibrated on measured
LTHW heat from the two metered circuits, which are assumed to cover all the heating (B2), over
one year of data (decision 0004). It is scored twice (decision 0002): on blocked weeks spread
through the year (main score) and on the last block of days (forecast stress test).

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


def normalised_rmse(measured, predicted) -> float:
    """Root-mean-square error divided by the mean measured value ("CV(RMSE)" in Guideline 14)."""
    measured, predicted = np.asarray(measured, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((measured - predicted) ** 2)) / np.mean(measured))


def normalised_mean_bias(measured, predicted) -> float:
    """Sum of (measured - predicted) over n * mean measured ("NMBE" in Guideline 14).

    Positive means the model under-predicts on average.
    """
    measured, predicted = np.asarray(measured, float), np.asarray(predicted, float)
    return float(np.sum(measured - predicted) / (len(measured) * np.mean(measured)))


@dataclass(frozen=True)
class ChangePointFit:
    q_base_kw: float
    ua_kw_per_k: float
    t_bal_c: float
    sum_squared_error_kw2: float  # at the best T_bal
    n_days: int


def t_bal_grid(cfg: dict) -> np.ndarray:
    """Balance-temperature grid from the YAML (min, max, step), endpoints included."""
    params = values(cfg)
    min_c, max_c = params["baseline.t_bal_grid_min_c"], params["baseline.t_bal_grid_max_c"]
    step_k = params["baseline.t_bal_grid_step_k"]
    return np.linspace(min_c, max_c, int(round((max_c - min_c) / step_k)) + 1)


def daily_signature(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, int]:
    """Hourly BMS frame -> daily means of q_kw and t_out_c over good hours only.

    Days are UK local days. A day with fewer than baseline.min_good_hours_per_day good hours
    is dropped. Returns (daily frame indexed by local date, number of days dropped).
    """
    min_hours = values(cfg)["baseline.min_good_hours_per_day"]
    is_good = (~df["bad_hour"] & df["q_kw"].notna() & df["t_out_c"].notna()).to_numpy()
    local_date = pd.Index(df.index.tz_convert(SITE_TZ).date, name="date")
    good_hours_by_day = df.loc[is_good, ["t_out_c", "q_kw"]].groupby(local_date[is_good])
    daily = good_hours_by_day.mean()
    daily["n_good_hours"] = good_hours_by_day.size()
    n_days_total = local_date.nunique()
    daily = daily[daily["n_good_hours"] >= min_hours]
    return daily, int(n_days_total - len(daily))


def fit_change_point(t_out_c, q_kw, grid_c) -> ChangePointFit:
    """Grid search over T_bal; least squares Q = a + b * max(T_bal - T_out, 0) at each point.

    Keeps the T_bal with the lowest sum of squared errors (the first one on a tie). Warns if
    that T_bal is on an edge of the grid or if UA comes out negative (no physical meaning).
    """
    t_out_c, q_kw = np.asarray(t_out_c, float), np.asarray(q_kw, float)
    grid_c = np.asarray(grid_c, float)
    if len(t_out_c) < 3:
        raise ValueError("need at least 3 days to fit 3 parameters")
    best = None
    for grid_index, t_bal_c in enumerate(grid_c):
        degrees_below_bal_k = np.clip(t_bal_c - t_out_c, 0, None)
        design = np.column_stack([np.ones_like(t_out_c), degrees_below_bal_k])
        coefficients, *_ = np.linalg.lstsq(design, q_kw, rcond=None)
        sum_squared_error = float(np.sum((q_kw - design @ coefficients) ** 2))
        if best is None or sum_squared_error < best[0]:
            best = (sum_squared_error, grid_index, coefficients)
    sum_squared_error, grid_index, (q_base_kw, ua_kw_per_k) = best
    if grid_index in (0, len(grid_c) - 1):
        warnings.warn("best T_bal is on the edge of the search grid; widen the grid",
                      stacklevel=2)
    if ua_kw_per_k < -1e-9:  # tolerance for round-off when the true slope is zero
        warnings.warn("fitted UA is negative; check the data and the model form", stacklevel=2)
    return ChangePointFit(float(q_base_kw), float(ua_kw_per_k), float(grid_c[grid_index]),
                          sum_squared_error, len(t_out_c))


def predict_change_point(fit: ChangePointFit, t_out_c) -> np.ndarray:
    """Q = Q_base + UA * max(T_bal - T_out, 0), kW."""
    return fit.q_base_kw + fit.ua_kw_per_k * np.clip(fit.t_bal_c - np.asarray(t_out_c, float),
                                                     0, None)


def hourly_residual_kw(hourly: pd.DataFrame, fit: ChangePointFit) -> pd.Series:
    """Measured minus predicted heat for every good hour, on a UK-local index.

    The prediction uses the local day's mean outdoor temperature over good hours, so each day's
    residuals average to that day's residual in the daily fit.
    """
    good = hourly.loc[~hourly["bad_hour"], ["t_out_c", "q_kw"]].dropna().tz_convert(SITE_TZ)
    t_out_day_c = good.groupby(good.index.date)["t_out_c"].transform("mean")
    return good["q_kw"] - predict_change_point(fit, t_out_day_c)


def split_by_time(daily: pd.DataFrame, test_fraction: float):
    """First block trains, last block tests. Never shuffled (decision 0002)."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    daily = daily.sort_index()
    n_test = max(1, math.ceil(len(daily) * test_fraction))
    return daily.iloc[:-n_test], daily.iloc[-n_test:]


def day_numbers(dates, first_day) -> np.ndarray:
    """Whole days since first_day, for local dates (the daily index) or local timestamps."""
    return (pd.to_datetime(dates).normalize() - pd.Timestamp(first_day)).days.to_numpy()


def near_days(day_no, target_day_no, buffer_days: int) -> np.ndarray:
    """True where a day is within buffer_days of any target day (the targets themselves too)."""
    offsets = np.arange(-buffer_days, buffer_days + 1)
    return np.isin(np.asarray(day_no)[:, None] + offsets, target_day_no).any(axis=1)


def split_blocked_weeks(daily: pd.DataFrame, cfg: dict):
    """Every n-th week tests, the rest trains, buffer days dropped (B6, B7; decision 0002).

    Weeks are counted in 7-day blocks from the first day of data. A train day within
    holdout_buffer_days of a test day is in neither set, so heat stored in the building
    doesn't carry a training day's conditions into a test day.
    """
    v = values(cfg)
    daily = daily.sort_index()
    day_no = day_numbers(daily.index, daily.index[0])
    is_test = (day_no // 7) % v["baseline.holdout_every_n_weeks"] == v["baseline.holdout_offset"]
    is_train = ~near_days(day_no, day_no[is_test], v["baseline.holdout_buffer_days"])
    return daily[is_train], daily[is_test]


def dhw_split(q_base_kw: float, dhw_share: float) -> tuple[float, float]:
    """Split the fitted base load into (DHW kW, other base load kW). Assumption B1."""
    if not 0 <= dhw_share <= 1:
        raise ValueError("dhw_share must be between 0 and 1")
    dhw_kw = dhw_share * q_base_kw
    return dhw_kw, q_base_kw - dhw_kw


class BaselineDemandModel:
    """Change-point baseline behind the DemandModel interface. Works on DAILY data in v0."""

    def __init__(self, grid_c):
        self.grid_c = np.asarray(grid_c, float)
        self.fit_result: ChangePointFit | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> BaselineDemandModel:
        return cls(t_bal_grid(cfg))

    def fit(self, weather: pd.DataFrame, heat_kw: pd.Series) -> BaselineDemandModel:
        self.fit_result = fit_change_point(weather["t_out_c"], heat_kw, self.grid_c)
        return self

    def predict(self, weather: pd.DataFrame) -> DemandResult:
        q_kw = predict_change_point(self.fit_result, weather["t_out_c"])
        return DemandResult(heat_demand_kw=pd.Series(q_kw, index=weather.index, name="q_kw"))
