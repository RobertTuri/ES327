"""Hourly heat demand: change-point physics plus a learned residual (box 2). Spec: ML R1-R7.

    Q(h) = max(Q_phys(h) + r_hat(h), 0)

Q_phys(h) is the change-point law at the mean outdoor temperature of the hour's UK-local day,
so the physics term keeps the daily baseline's energy (M2). r_hat(h) is one of
    M0  zero: physics only, the benchmark
    M1  the mean training residual of the hour's (weekday, hour) slot; holidays use Sunday
    M2  gradient-boosted trees on calendar and weather inputs, never rising with outdoor
        temperature (monotonic constraint)
Inputs are weather and calendar only (M1), so the model can run on a design weather year.
Fitted state stays in memory: nothing here saves a model, because it is learned from sponsor
data (R5).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterGrid

from waste_heat_model.baseline.model import (
    SITE_TZ,
    ChangePointFit,
    day_numbers,
    fit_change_point,
    near_days,
    normalised_mean_bias,
    normalised_rmse,
    predict_change_point,
    split_blocked_weeks,
    split_by_time,
    t_bal_grid,
)
from waste_heat_model.config import values
from waste_heat_model.interfaces import DemandResult

FEATURES = ["hour", "weekday", "holiday", "t_out_c", "t_out_day_mean_c", "t_out_prev_24h_mean_c"]
TEMPERATURE_FEATURES = FEATURES[3:]
MODELS = ("M0", "M1", "M2")
SUNDAY = 6
HOURS_PER_WEEK = 168
# Keys the training reads. Monte Carlo trains once per script run, so these must not be sampled.
TRAINING_KEY_PREFIXES = ("ml.", "baseline.t_bal_grid", "baseline.min_good_hours_per_day",
                         "baseline.test_fraction", "baseline.holdout")


@dataclass(frozen=True)
class HourlyModel:
    baseline: ChangePointFit
    week_profile_kw: pd.Series     # M1: 168 slot means, index weekday * 24 + hour
    trees: HistGradientBoostingRegressor
    tree_settings: dict


def holiday_dates(cfg: dict) -> set[date]:
    return {date.fromisoformat(d) for d in values(cfg)["ml.holiday_dates"]}


def features(t_out_c: pd.Series, holidays: set[date]) -> pd.DataFrame:
    """Calendar and weather inputs for each hour of an hourly series on a UTC index.

    The day mean covers the hour's whole local day, like the physics term: weather is known for
    a whole design year, and no measured heat is used, so this is not leakage (R3.3). The
    previous-24 h mean uses earlier hours only (thermal mass).
    """
    t_out_c = t_out_c.sort_index()
    local = t_out_c.index.tz_convert(SITE_TZ)
    day = pd.Index(local.date)
    return pd.DataFrame({
        "hour": local.hour,
        "weekday": local.dayofweek,
        "holiday": day.isin(list(holidays)).astype(int),
        "t_out_c": t_out_c.to_numpy(),
        "t_out_day_mean_c": t_out_c.groupby(day).transform("mean").to_numpy(),
        "t_out_prev_24h_mean_c": t_out_c.rolling("24h", closed="left").mean().to_numpy(),
    }, index=t_out_c.index)


def physics_kw(fit: ChangePointFit, feats: pd.DataFrame) -> np.ndarray:
    """Q_phys(h): the change-point law at the hour's local-day mean temperature (M2)."""
    return predict_change_point(fit, feats["t_out_day_mean_c"])


def week_slot(feats: pd.DataFrame) -> np.ndarray:
    weekday = np.where(feats["holiday"] == 1, SUNDAY, feats["weekday"])
    return weekday * 24 + feats["hour"].to_numpy()


def fit_week_profile(feats: pd.DataFrame, residual_kw) -> pd.Series:
    """M1: mean residual per (weekday, hour) slot, 168 values."""
    profile = pd.Series(np.asarray(residual_kw, float)).groupby(week_slot(feats)).mean()
    if len(profile) != HOURS_PER_WEEK:
        raise ValueError(f"training hours cover {len(profile)} of {HOURS_PER_WEEK} "
                         "hour-of-week slots")
    return profile


def expanding_window_folds(n_rows: int, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rows in time order cut into n_folds + 1 pieces; fold k trains on pieces 0..k and
    validates on piece k + 1, so validation is always later than training."""
    pieces = np.array_split(np.arange(n_rows), n_folds + 1)
    return [(np.concatenate(pieces[:k + 1]), pieces[k + 1]) for k in range(n_folds)]


def week_group_folds(day_no, cfg: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """One fold per week group in the blocked split's training days: validate on that group,
    train on the others minus the buffer days next to it (B6, B7)."""
    v = values(cfg)
    day_no = np.asarray(day_no)
    group = (day_no // 7) % v["baseline.holdout_every_n_weeks"]
    folds = []
    for g in np.unique(group):
        is_val = group == g
        near_val = near_days(day_no, np.unique(day_no[is_val]), v["baseline.holdout_buffer_days"])
        folds.append((np.flatnonzero(~near_val), np.flatnonzero(is_val)))
    return folds


def _trees(settings: dict, seed: int) -> HistGradientBoostingRegressor:
    # Early stopping would hold out a random share of rows, breaking the never-shuffled rule.
    return HistGradientBoostingRegressor(
        **settings, monotonic_cst={name: -1 for name in TEMPERATURE_FEATURES},
        early_stopping=False, random_state=seed)


def fit_trees(feats: pd.DataFrame, residual_kw, folds, cfg: dict):
    """M2: pick the grid point with the lowest mean validation RMSE, then refit on all rows."""
    v = values(cfg)
    y = np.asarray(residual_kw, float)
    grid = list(ParameterGrid(v["ml.hgb_grid"]))
    mean_rmse_kw = [
        np.mean([np.sqrt(np.mean((_trees(settings, v["ml.seed"]).fit(feats.iloc[train], y[train])
                                  .predict(feats.iloc[val]) - y[val]) ** 2))
                 for train, val in folds])
        for settings in grid]
    best = grid[int(np.argmin(mean_rmse_kw))]
    return _trees(best, v["ml.seed"]).fit(feats, y), best


def good_hours(hourly: pd.DataFrame) -> pd.Series:
    return ~hourly["bad_hour"] & hourly["q_kw"].notna() & hourly["t_out_c"].notna()


def train_hourly_model(hourly: pd.DataFrame, daily_train: pd.DataFrame, first_day, cfg: dict,
                       inner_cv: str) -> HourlyModel:
    """Fit physics, M1 and M2 on the good hours of the training days only (R3.1).

    first_day anchors the week numbering of the blocked split. inner_cv picks the M2 settings
    search: "week_groups" (blocked split) or "expanding" (forecast split).
    """
    fit = fit_change_point(daily_train["t_out_c"], daily_train["q_kw"], t_bal_grid(cfg))
    hourly = hourly.sort_index()
    feats = features(hourly["t_out_c"], holiday_dates(cfg))
    local_day = pd.Index(hourly.index.tz_convert(SITE_TZ).date)
    rows = (good_hours(hourly) & local_day.isin(daily_train.index)).to_numpy()
    train_feats = feats[rows]
    # The physics term stays fixed across the inner folds, so every fold scores the same target.
    residual_kw = hourly["q_kw"].to_numpy()[rows] - physics_kw(fit, train_feats)
    if inner_cv == "week_groups":
        folds = week_group_folds(day_numbers(local_day[rows], first_day), cfg)
    elif inner_cv == "expanding":
        folds = expanding_window_folds(int(rows.sum()), values(cfg)["ml.cv_folds"])
    else:
        raise ValueError(f"unknown inner_cv {inner_cv!r}")
    trees, settings = fit_trees(train_feats, residual_kw, folds, cfg)
    return HourlyModel(fit, fit_week_profile(train_feats, residual_kw), trees, settings)


def predict_hourly_kw(model: HourlyModel, name: str, feats: pd.DataFrame) -> np.ndarray:
    """Q(h) = max(Q_phys(h) + r_hat(h), 0) for model M0, M1 or M2."""
    if name == "M0":
        residual_kw = 0.0
    elif name == "M1":
        residual_kw = model.week_profile_kw.reindex(week_slot(feats)).to_numpy()
    elif name == "M2":
        residual_kw = model.trees.predict(feats[FEATURES])
    else:
        raise ValueError(f"unknown model {name!r}")
    return np.clip(physics_kw(model.baseline, feats) + residual_kw, 0, None)


def score_models(model: HourlyModel, hourly: pd.DataFrame, test_days, cfg: dict) -> pd.DataFrame:
    """CV(RMSE) and NMBE of M0, M1 and M2 on the good hours of the test days, hourly."""
    hourly = hourly.sort_index()
    feats = features(hourly["t_out_c"], holiday_dates(cfg))
    local_day = pd.Index(hourly.index.tz_convert(SITE_TZ).date)
    rows = (good_hours(hourly) & local_day.isin(test_days)).to_numpy()
    measured_kw = hourly["q_kw"].to_numpy()[rows]
    scores = {}
    for name in MODELS:
        predicted_kw = predict_hourly_kw(model, name, feats[rows])
        scores[name] = {"normalised_rmse": normalised_rmse(measured_kw, predicted_kw),
                        "normalised_mean_bias": normalised_mean_bias(measured_kw, predicted_kw)}
    return pd.DataFrame.from_dict(scores, orient="index")


def evaluate_splits(hourly: pd.DataFrame, daily: pd.DataFrame, cfg: dict):
    """Train and score M0-M2 twice, sharing nothing (R3.1): on blocked weeks (main score) and
    as a forecast stress test (first block trains, last block tests).

    The blocked split's training days include most of the forecast test block, so each split
    gets its own physics fit, settings search and models. Returns (scores with a
    (split, model) index, {split: HourlyModel}).
    """
    v = values(cfg)
    splits = {"blocked": (split_blocked_weeks(daily, cfg), "week_groups"),
              "forecast": (split_by_time(daily, v["baseline.test_fraction"]), "expanding")}
    first_day = daily.index.min()
    models, scores = {}, {}
    for name, ((train, test), inner_cv) in splits.items():
        models[name] = train_hourly_model(hourly, train, first_day, cfg, inner_cv)
        scores[name] = score_models(models[name], hourly, test.index, cfg)
    return pd.concat(scores, names=["split", "model"]), models


def select_model(scores: pd.DataFrame, cfg: dict) -> str:
    """Acceptance rule (M5): M2 only if its CV(RMSE) beats the better of M0 and M1 by
    ml.min_rel_improvement and its |NMBE| is no worse; otherwise the better simple model."""
    simple = scores.loc[["M0", "M1"], "normalised_rmse"].idxmin()
    margin = 1 - values(cfg)["ml.min_rel_improvement"]
    beats = scores.loc["M2", "normalised_rmse"] <= margin * scores.loc[simple, "normalised_rmse"]
    no_worse_bias = (abs(scores.loc["M2", "normalised_mean_bias"])
                     <= abs(scores.loc[simple, "normalised_mean_bias"]))
    return "M2" if beats and no_worse_bias else simple


def hourly_demand(model: HourlyModel, name: str, weather: pd.DataFrame,
                  cfg: dict) -> DemandResult:
    """Hourly heat demand for boxes 3 and 4, on the index of weather (UTC, hourly)."""
    weather = weather.sort_index()
    feats = features(weather["t_out_c"], holiday_dates(cfg))
    return DemandResult(heat_demand_kw=pd.Series(predict_hourly_kw(model, name, feats),
                                                 index=weather.index, name="q_kw"))


def check_training_keys_fixed(sampled_keys) -> None:
    """Monte Carlo reuses one trained model, so a sampled training setting would go stale (R7.2)."""
    sampled = [k for k in sampled_keys if k.startswith(TRAINING_KEY_PREFIXES)]
    if sampled:
        raise ValueError("Monte Carlo samples keys the hourly model is trained with: "
                         + ", ".join(sampled))
