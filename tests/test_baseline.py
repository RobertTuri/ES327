"""Box 2: change-point baseline. Worked examples by hand; the rest uses synthetic data."""

import numpy as np
import pandas as pd
import pytest

from waste_heat_model.baseline.model import (
    BaselineDemandModel,
    ChangePointFit,
    daily_signature,
    dhw_split,
    fit_change_point,
    hourly_residual_kw,
    normalised_mean_bias,
    normalised_rmse,
    predict_change_point,
    split_blocked_weeks,
    split_by_time,
    t_bal_grid,
)
from waste_heat_model.config import load_config, values
from waste_heat_model.data.bms import bms_frame
from waste_heat_model.data.synthetic import make_synthetic_bms

CFG = load_config("central")
V = values(CFG)
PROPS = dict(rho_kg_m3=V["properties.rho_water_kg_per_m3"],
             cp_kj_per_kg_k=V["properties.cp_water_kj_per_kg_k"])
GRID = t_bal_grid(CFG)

# Worked example: Q_base = 50 kW, UA = 20 kW/K, T_bal = 15 degC.
# Days at 5, 10, 15, 20 degC -> 50 + 20*10 = 250, 50 + 20*5 = 150, 50, 50 kW.
T_EX = [5.0, 10.0, 15.0, 20.0]
Q_EX = [250.0, 150.0, 50.0, 50.0]


def test_grid_from_config():
    assert GRID[0] == 10 and GRID[-1] == 20 and len(GRID) == 101


def test_worked_example_fit_is_exact():
    fit = fit_change_point(T_EX, Q_EX, GRID)
    assert fit.q_base_kw == pytest.approx(50)
    assert fit.ua_kw_per_k == pytest.approx(20)
    assert fit.t_bal_c == pytest.approx(15)
    assert fit.sum_squared_error_kw2 == pytest.approx(0, abs=1e-9) and fit.n_days == 4


def test_worked_example_predict_at_zero():
    # 50 + 20 * (15 - 0) = 350 kW
    assert predict_change_point(ChangePointFit(50, 20, 15, 0, 4), [0.0])[0] == pytest.approx(350)


def test_flat_data_gives_no_heating_slope():
    fit = fit_change_point(T_EX, [80.0] * 4, GRID)
    assert fit.ua_kw_per_k == pytest.approx(0, abs=1e-9) and fit.q_base_kw == pytest.approx(80)


def test_best_on_grid_edge_warns():
    with pytest.warns(UserWarning, match="edge"):
        fit_change_point(T_EX, Q_EX, np.linspace(10, 12, 21))   # true T_bal 15 is off-grid


def test_metrics_worked_example():
    # measured [100, 200], predicted [90, 190]: RMSE 10, mean 150 -> 0.0667; bias 20/300
    assert normalised_rmse([100, 200], [90, 190]) == pytest.approx(10 / 150)
    assert normalised_mean_bias([100, 200], [90, 190]) == pytest.approx(20 / 300)


def test_dhw_split_worked_example():
    assert dhw_split(50, 0.5) == pytest.approx((25, 25))
    assert dhw_split(50, 1.0) == pytest.approx((50, 0))
    with pytest.raises(ValueError):
        dhw_split(50, 1.5)


def test_dhw_share_range_in_scenarios():
    shares = {s: values(load_config(s))["baseline.dhw_share_of_q_base"]
              for s in ("optimistic", "central", "conservative")}
    assert shares == {"optimistic": 0.25, "central": 0.5, "conservative": 1.0}


def test_split_is_a_time_block():
    daily = pd.DataFrame({"x": range(20)}, index=pd.date_range("2025-01-01", periods=20))
    train, test = split_by_time(daily, 0.25)
    assert len(train) == 15 and len(test) == 5
    assert train.index.max() < test.index.min()


def test_daily_signature_drops_short_days():
    df = bms_frame(make_synthetic_bms(**PROPS, days=10), CFG)
    df.loc[df.index[:6], "bad_hour"] = True          # day 1 keeps 18 good hours < 20
    daily, n_dropped = daily_signature(df, CFG)
    assert n_dropped == 1 and len(daily) == 9


def test_recovers_known_law_from_synthetic_bms():
    # Synthetic export -> loader -> daily means -> fit recovers the generating law.
    df = bms_frame(make_synthetic_bms(**PROPS, days=60, noise_frac=0.05, seed=1), CFG)
    daily, _ = daily_signature(df, CFG)
    model = BaselineDemandModel.from_config(CFG).fit(daily, daily["q_kw"])
    fit = model.fit_result
    assert fit.q_base_kw == pytest.approx(50, rel=0.05)
    assert fit.ua_kw_per_k == pytest.approx(20, rel=0.05)
    assert fit.t_bal_c == pytest.approx(15, abs=0.3)
    pred = model.predict(daily).heat_demand_kw
    assert normalised_rmse(daily["q_kw"], pred) < 0.05


def test_hourly_residual_worked_example():
    # Day mean 5 degC -> 50 + 10 * (15 - 5) = 150 kW; measured 180 kW at 09:00 -> +30 kW.
    hours = pd.date_range("2026-01-05", periods=24, freq="h", tz="Europe/London")
    hourly = pd.DataFrame({"t_out_c": [4.0, 6.0] * 12, "q_kw": 150.0, "bad_hour": False},
                          index=hours.tz_convert("UTC"))
    hourly.loc[hours[9], "q_kw"] = 180.0
    hourly.loc[hours[2:4], ["t_out_c", "q_kw", "bad_hour"]] = [40.0, 0.0, True]
    fit = ChangePointFit(q_base_kw=50, ua_kw_per_k=10, t_bal_c=15, sum_squared_error_kw2=0,
                         n_days=1)
    residual_kw = hourly_residual_kw(hourly, fit)
    assert len(residual_kw) == 22
    assert residual_kw[hours[9]] == pytest.approx(30)
    assert residual_kw.drop(hours[9]).to_numpy() == pytest.approx(0)


def test_blocked_weeks_by_hand():
    # 12 weeks (84 days), every 4th week held out: test weeks 0, 4, 8 = days 0-6, 28-34, 56-62.
    # A 1-day buffer drops days 7, 27, 35, 55 and 63 from both sets, leaving 58 train days.
    daily = pd.DataFrame({"day": range(84)},
                         index=pd.Index(pd.date_range("2025-01-06", periods=84).date))
    train, test = split_blocked_weeks(daily, CFG)
    assert sorted(test["day"]) == [*range(0, 7), *range(28, 35), *range(56, 63)]
    assert set(range(84)) - set(train["day"]) - set(test["day"]) == {7, 27, 35, 55, 63}
    assert len(train) == 58


def test_blocked_weeks_never_put_a_test_day_next_to_a_train_day():
    daily = pd.DataFrame({"day": range(365)},
                         index=pd.Index(pd.date_range("2025-01-01", periods=365).date))
    train, test = split_blocked_weeks(daily, CFG)
    gap = np.abs(train["day"].to_numpy()[:, None] - test["day"].to_numpy()[None, :]).min()
    assert gap > V["baseline.holdout_buffer_days"]
