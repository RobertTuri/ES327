"""Box 2, hourly ML: worked examples by hand, the rest on synthetic data. Spec: ML R1-R7."""

import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from waste_heat_model.baseline.model import (
    ChangePointFit,
    daily_signature,
    normalised_mean_bias,
    normalised_rmse,
    split_by_time,
)
from waste_heat_model.config import REPO_ROOT, load_config, provenance_note, values
from waste_heat_model.data.bms import bms_frame
from waste_heat_model.data.synthetic import make_synthetic_bms
from waste_heat_model.ml.hourly import (
    FEATURES,
    HourlyModel,
    check_training_keys_fixed,
    evaluate_splits,
    expanding_window_folds,
    features,
    fit_trees,
    fit_week_profile,
    hourly_demand,
    predict_hourly_kw,
    select_model,
    train_hourly_model,
    week_group_folds,
)

CFG = load_config("central")
V = values(CFG)
PROPS = dict(rho_kg_m3=V["properties.rho_water_kg_per_m3"],
             cp_kj_per_kg_k=V["properties.cp_water_kj_per_kg_k"])
SCHEDULE_KW = 30.0   # synthetic: +30 kW Monday-Friday 08:00-18:00


def synthetic_year(schedule_kw, noise_frac=0.05):
    raw = make_synthetic_bms(**PROPS, start="2025-01-01", days=365, schedule_kw=schedule_kw,
                             noise_frac=noise_frac)
    hourly = bms_frame(raw, CFG)
    daily, _ = daily_signature(hourly, CFG)
    return hourly, daily


@pytest.fixture(scope="module")
def with_schedule():
    hourly, daily = synthetic_year(SCHEDULE_KW)
    return hourly, daily, *evaluate_splits(hourly, daily, CFG)


def week_of_hours(weeks, holidays=()):
    """Features for whole weeks from Monday 6 Jan 2025 00:00 UTC (GMT, so local = UTC)."""
    index = pd.date_range("2025-01-06", periods=168 * weeks, freq="h", tz="UTC")
    return features(pd.Series(5.0, index=index), set(holidays))


# R5: no fitted state in the repo

def test_no_code_saves_a_model():
    saving = re.compile(r"pickle\.dump|joblib\.dump|skops\.io\.dump|\.save_model\(")
    offenders = [str(p.relative_to(REPO_ROOT))
                 for folder in ("src", "scripts") for p in (REPO_ROOT / folder).rglob("*.py")
                 if saving.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_gitignore_covers_model_files():
    ignored = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert {"*.pkl", "*.pickle", "*.joblib", "*.skops", "*.onnx", "models/"} <= set(ignored)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_pre_commit_hook_blocks_model_files(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "fit.joblib").write_bytes(b"x")
    (tmp_path / "notes.md").write_text("ok")
    subprocess.run(["git", "add", "notes.md"], cwd=tmp_path, check=True)
    hook = ["sh", str(REPO_ROOT / ".githooks" / "pre-commit")]
    assert subprocess.run(hook, cwd=tmp_path).returncode == 0
    subprocess.run(["git", "add", "fit.joblib"], cwd=tmp_path, check=True)
    assert subprocess.run(hook, cwd=tmp_path, capture_output=True).returncode == 1


# Features (R1.3, R3.3)

def test_local_hour_follows_the_clock_change():
    # 00:30 UTC on 26 Oct 2025 is 01:30 BST; 01:30 UTC is 01:30 GMT (the hour repeats).
    index = pd.DatetimeIndex(["2025-10-26 00:30", "2025-10-26 01:30"], tz="UTC")
    assert features(pd.Series([5.0, 5.0], index=index), set())["hour"].tolist() == [1, 1]


def test_previous_24h_mean_uses_only_earlier_hours():
    index = pd.date_range("2025-01-06", periods=48, freq="h", tz="UTC")
    t_out_c = pd.Series(np.arange(48.0), index=index)
    changed = t_out_c.copy()
    changed.iloc[-1] = 1000.0
    prev = features(t_out_c, set())["t_out_prev_24h_mean_c"]
    assert prev.iloc[30] == pytest.approx(np.mean(np.arange(6.0, 30.0)))
    pd.testing.assert_series_equal(prev, features(changed, set())["t_out_prev_24h_mean_c"])


def test_holiday_flag():
    feats = week_of_hours(1, holidays={pd.Timestamp("2025-01-06").date()})
    assert feats["holiday"].iloc[:24].eq(1).all() and feats["holiday"].iloc[24:].eq(0).all()


# M1 and the hybrid sum, worked example (design section 8)

def test_worked_example_week_profile_and_hybrid_sum():
    # Three Mondays; the 09:00 residuals are +30, +40, +20 kW, every other hour 0.
    feats = week_of_hours(3)
    residual_kw = np.zeros(len(feats))
    monday_9 = np.flatnonzero((feats["weekday"] == 0) & (feats["hour"] == 9))
    residual_kw[monday_9] = [30.0, 40.0, 20.0]
    profile = fit_week_profile(feats, residual_kw)
    assert profile[9] == pytest.approx(30.0)          # slot = weekday 0 * 24 + hour 9
    # Q_phys = 50 + 10 * (15 - 5) = 150 kW, so 150 + 30 = 180 kW at Monday 09:00.
    model = HourlyModel(ChangePointFit(50, 10, 15, 0, 1), profile, None, {})
    assert predict_hourly_kw(model, "M1", feats.iloc[monday_9[:1]])[0] == pytest.approx(180.0)
    assert predict_hourly_kw(model, "M0", feats.iloc[monday_9[:1]])[0] == pytest.approx(150.0)


def test_holidays_use_the_sunday_profile():
    feats = week_of_hours(2, holidays={pd.Timestamp("2025-01-13").date()})   # second Monday
    residual_kw = np.where((feats["weekday"] == 6) | (feats["holiday"] == 1), 7.0, 0.0)
    profile = fit_week_profile(feats, residual_kw)
    model = HourlyModel(ChangePointFit(50, 10, 15, 0, 1), profile, None, {})
    assert predict_hourly_kw(model, "M1", feats.iloc[[168 + 9]])[0] == pytest.approx(157.0)


def test_profile_needs_every_slot():
    with pytest.raises(ValueError, match="of 168"):
        fit_week_profile(week_of_hours(1).iloc[:100], np.zeros(100))


def test_output_is_never_negative():
    feats = week_of_hours(1)
    profile = pd.Series(-1000.0, index=range(168))
    model = HourlyModel(ChangePointFit(50, 10, 15, 0, 1), profile, None, {})
    assert (predict_hourly_kw(model, "M1", feats) == 0).all()


def test_worked_example_metrics():
    # Measured (190, 130, 150, 170), predicted (180, 130, 150, 180): mean 160,
    # RMSE sqrt(200 / 4) = 7.07 -> 4.42 %; NMBE (10 - 10) / (4 * 160) = 0.
    measured, predicted = [190, 130, 150, 170], [180, 130, 150, 180]
    assert normalised_rmse(measured, predicted) == pytest.approx(0.0442, abs=1e-4)
    assert normalised_mean_bias(measured, predicted) == pytest.approx(0.0)


# Folds (R3.2, R3.4)

def test_expanding_window_validates_later_than_it_trains():
    folds = expanding_window_folds(100, 3)
    assert len(folds) == 3
    for train, val in folds:
        assert train.max() < val.min()


def test_week_group_folds_keep_validation_away_from_training():
    day_no = np.repeat(np.arange(84), 24)
    day_no = day_no[(day_no // 7) % 4 != 0]           # the outer test weeks are already gone
    folds = week_group_folds(day_no, CFG)
    assert len(folds) == 3
    for train, val in folds:
        gap = np.abs(day_no[train][:, None] - np.unique(day_no[val])[None, :]).min()
        assert gap > V["baseline.holdout_buffer_days"]


# M2, selection and the two splits (R2, R3.1, R4.1, R6.1)

def test_trees_beat_physics_when_there_is_a_schedule(with_schedule):
    _, _, scores, _ = with_schedule
    blocked = scores.loc["blocked"]
    assert blocked.loc["M2", "normalised_rmse"] < blocked.loc["M0", "normalised_rmse"]
    assert blocked.loc["M1", "normalised_rmse"] < blocked.loc["M0", "normalised_rmse"]


def test_week_profile_recovers_the_schedule():
    hourly, daily = synthetic_year(SCHEDULE_KW, noise_frac=0.0)
    train, _ = split_by_time(daily, V["baseline.test_fraction"])
    profile = train_hourly_model(hourly, train, daily.index.min(), CFG, "expanding").week_profile_kw
    slot = profile.index.to_numpy()
    occupied = (slot // 24 < 5) & (slot % 24 >= 8) & (slot % 24 < 18)
    assert profile[occupied].mean() - profile[~occupied].mean() == pytest.approx(SCHEDULE_KW,
                                                                                 abs=1.0)


def test_trees_are_not_picked_without_a_schedule():
    hourly, daily = synthetic_year(0.0)
    scores, _ = evaluate_splits(hourly, daily, CFG)
    assert select_model(scores.loc["blocked"], CFG) in ("M0", "M1")


def test_colder_never_means_less_heat(with_schedule):
    _, _, _, models = with_schedule
    feats = week_of_hours(1).iloc[[9] * 31].reset_index(drop=True)   # Monday 09:00
    sweep_c = np.linspace(-5, 25, 31)
    for name in ("t_out_c", "t_out_day_mean_c", "t_out_prev_24h_mean_c"):
        feats[name] = sweep_c
    q_kw = predict_hourly_kw(models["blocked"], "M2", feats[FEATURES])
    assert np.all(np.diff(q_kw) <= 1e-9)


def test_trees_refuse_to_learn_heat_rising_with_temperature():
    # Residual that RISES with outdoor temperature: unconstrained trees would follow it.
    feats = week_of_hours(4)
    rng = np.random.default_rng(0)
    t_out_c = rng.uniform(-5, 25, len(feats))
    for name in ("t_out_c", "t_out_day_mean_c", "t_out_prev_24h_mean_c"):
        feats[name] = t_out_c
    trees, _ = fit_trees(feats[FEATURES], 2.0 * t_out_c, expanding_window_folds(len(feats), 2),
                         CFG)
    sweep = feats.iloc[[0] * 31].copy()
    for name in ("t_out_c", "t_out_day_mean_c", "t_out_prev_24h_mean_c"):
        sweep[name] = np.linspace(-5, 25, 31)
    assert np.all(np.diff(trees.predict(sweep[FEATURES])) <= 1e-9)


def test_forecast_model_never_sees_the_test_block():
    hourly, daily = synthetic_year(SCHEDULE_KW)
    train, test = split_by_time(daily, V["baseline.test_fraction"])
    corrupted = hourly.copy()
    test_hours = pd.Index(hourly.index.tz_convert("Europe/London").date).isin(test.index)
    corrupted.loc[test_hours, "q_kw"] = 1e6
    clean = train_hourly_model(hourly, train, daily.index.min(), CFG, "expanding")
    dirty = train_hourly_model(corrupted, train, daily.index.min(), CFG, "expanding")
    pd.testing.assert_series_equal(clean.week_profile_kw, dirty.week_profile_kw)
    assert clean.baseline == dirty.baseline


def test_same_seed_same_predictions(with_schedule):
    hourly, daily, _, models = with_schedule
    again, _ = evaluate_splits(hourly, daily, CFG)[1], None
    feats = features(hourly["t_out_c"], set())
    np.testing.assert_array_equal(predict_hourly_kw(models["blocked"], "M2", feats),
                                  predict_hourly_kw(again["blocked"], "M2", feats))


def test_acceptance_rule_by_hand():
    scores = pd.DataFrame({"normalised_rmse": [0.20, 0.10, 0.089],
                           "normalised_mean_bias": [0.01, 0.02, 0.02]},
                          index=["M0", "M1", "M2"])
    assert select_model(scores, CFG) == "M2"            # 0.089 <= 0.9 * 0.10
    scores.loc["M2", "normalised_rmse"] = 0.091
    assert select_model(scores, CFG) == "M1"            # not 10 % better
    scores.loc["M2", ["normalised_rmse", "normalised_mean_bias"]] = [0.05, 0.03]
    assert select_model(scores, CFG) == "M1"            # bias got worse


def test_hourly_demand_keeps_the_weather_index(with_schedule):
    hourly, _, _, models = with_schedule
    weather = hourly[["t_out_c"]].iloc[:48]
    demand = hourly_demand(models["blocked"], "M1", weather, CFG).heat_demand_kw
    assert demand.index.equals(weather.index) and (demand >= 0).all()


# R7.2

def test_monte_carlo_may_not_sample_training_settings():
    check_training_keys_fixed(["economics.gas_price_gbp_per_kwh", "baseline.dhw_share_of_q_base"])
    with pytest.raises(ValueError, match="baseline.holdout_every_n_weeks"):
        check_training_keys_fixed(["baseline.holdout_every_n_weeks"])


def test_fit_ml_script_writes_only_tagged_csv_and_png(tmp_path):
    script = REPO_ROOT / "scripts" / "fit_ml.py"
    subprocess.run([sys.executable, str(script), "--synthetic", "--out", str(tmp_path)],
                   check=True, capture_output=True)
    note = "SYNTHETIC DATA. " + provenance_note(CFG)
    assert (tmp_path / "ml_metrics.csv").read_text().splitlines()[0] == f"# {note}"
    assert {p.name for p in tmp_path.iterdir()} == {
        "ml_metrics.csv", "ml_week_profile.png", "ml_feature_importance.png", "ml_test_week.png"}
    scores = pd.read_csv(tmp_path / "ml_metrics.csv", comment="#", index_col=[0, 1])
    assert set(scores.index) == {(split, model) for split in ("blocked", "forecast")
                                 for model in ("M0", "M1", "M2")}
