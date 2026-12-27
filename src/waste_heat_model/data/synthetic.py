"""Synthetic stand-in for the sponsor gas data.

Used for tests, CI and demos, so real JLR data never needs to leave approved storage.
Shape and column names match `load_gas_figures`. The numbers are invented and must never
appear in the report as results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_gas(start: str = "2025-03-01", periods: int = 8760, seed: int = 0,
                       ua_kw_per_k: float = 40.0, t_base_c: float = 16.0,
                       base_load_kw: float = 60.0, boiler_eff: float = 0.85,
                       noise_frac: float = 0.10) -> pd.DataFrame:
    """Hourly gas kWh from a toy degree-hour model plus noise, with UK-ish temperatures."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq="h")
    day_of_year = idx.day_of_year.to_numpy()
    hour_of_day = idx.hour.to_numpy()
    t_out = (10.5 - 6.5 * np.cos(2 * np.pi * (day_of_year - 20) / 365)
             + 3.0 * np.sin(2 * np.pi * (hour_of_day - 9) / 24)
             + rng.normal(0, 1.5, periods))
    occupied = (idx.day_of_week < 5) & (hour_of_day >= 6) & (hour_of_day < 19)
    heat_kw = ua_kw_per_k * np.clip(t_base_c - t_out, 0, None) * np.where(occupied, 1.0, 0.4)
    gas = (heat_kw + base_load_kw) / boiler_eff
    gas *= 1 + rng.normal(0, noise_frac, periods)
    return pd.DataFrame({"gas_kwh": np.clip(gas, 0, None).round(1), "t_out_c": t_out.round(1)},
                        index=pd.Index(idx, name="timestamp"))


def write_synthetic_xlsx(path, **kwargs) -> None:
    """Write synthetic data in the same sheet layout as the data pack (for loader tests)."""
    df = make_synthetic_gas(**kwargs).reset_index()
    df.columns = ["Timestamp", "Gas kWh", "Outside Temp"]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame([["SYNTHETIC data pack"], ["Hot water system gas usage figures"]]).to_excel(
            xw, sheet_name="Gas Figures", header=False, index=False)
        df.to_excel(xw, sheet_name="Gas Figures", startrow=3, index=False)


# Same garbled degree sign as the real export, so the header check is exercised.
BMS_HEADERS = ["Timestamp", "CKT_1_Flow_Temp(Â°C)", "CKT_1_Return_Temp(Â°C)",
               "CKT_2_Flow_Temp(Â°C)", "CKT_2_Return_Temp(Â°C)", "Outside Temperature - (Â°C)",
               "CKT_1_Vol_Flow (L/s)", "CKT_2_Vol_Flow (L/s)"]


def _bms_text(ts_local: pd.DatetimeIndex) -> list[str]:
    # Built by hand because strftime's unpadded hour (%-I) does not work on Windows.
    texts = []
    for t in ts_local:
        zone = "BST" if t.utcoffset() == pd.Timedelta(hours=1) else "GMT"
        texts.append(f"{t:%d-%b-%y} {t.hour % 12 or 12}:{t:%M:%S} {t:%p} {zone}")
    return texts


# Invented demo year for scripts run with --synthetic: a full year with a weekday occupancy
# block, so the blocked-weeks and forecast splits both have data.
DEMO_YEAR = dict(start="2025-01-01", days=365, schedule_kw=30.0, noise_frac=0.05)


def make_synthetic_bms(*, rho_kg_m3: float, cp_kj_per_kg_k: float, start: str = "2025-10-01",
                       days: int = 60, seed: int = 0, q_base_kw: float = 50.0,
                       ua_kw_per_k: float = 20.0, t_bal_c: float = 15.0,
                       noise_frac: float = 0.0, bad_hours: bool = True,
                       schedule_kw: float = 0.0) -> pd.DataFrame:
    """Raw BMS-layout table whose heat follows a known change-point law (invented numbers).

    Each UK-local day gets a mean outdoor temperature (uniform 0-20 degC) plus a daily swing.
    Hourly heat = q_base + UA * max(T_bal - T_day, 0), times (1 + noise), so the daily mean of
    good hours recovers the law. The heat is split 60/40 over two circuits at fixed flow and
    return temperatures, and the volume flow is solved from Q = rho * V_dot/1000 * cp * dT.
    rho and cp are passed in (from the YAML) so loader and generator use the same values.
    The index spans the 26 Oct 2025 clock change by default. A few deliberate bad hours are
    added if `bad_hours`. `schedule_kw` is added Monday to Friday 08:00-18:00 UK time: a known
    occupancy shape for the hourly ML tests. With it, daily means no longer follow the law exactly.
    """
    rng = np.random.default_rng(seed)
    start_local = pd.Timestamp(start, tz="Europe/London")
    hours_utc = pd.date_range(start_local.tz_convert("UTC"),
                              (start_local + pd.DateOffset(days=days)).tz_convert("UTC"),
                              freq="h", inclusive="left")
    hours_local = hours_utc.tz_convert("Europe/London")
    day_number = (hours_local.normalize() - start_local).days.to_numpy()
    t_out_daily_c = rng.uniform(0.0, 20.0, days)[day_number]
    t_out_c = t_out_daily_c + 3.0 * np.sin(2 * np.pi * (hours_local.hour.to_numpy() - 9) / 24)
    occupied = (hours_local.dayofweek < 5) & (hours_local.hour >= 8) & (hours_local.hour < 18)
    q_kw = (q_base_kw + ua_kw_per_k * np.clip(t_bal_c - t_out_daily_c, 0, None)
            + schedule_kw * occupied) * (1 + rng.normal(0, noise_frac, len(hours_local)))

    circuit_columns = []
    for share, t_flow_c, t_ret_c in ((0.6, 70.0, 60.0), (0.4, 65.0, 57.0)):
        vdot_l_s = share * q_kw / (rho_kg_m3 * cp_kj_per_kg_k * (t_flow_c - t_ret_c)) * 1000.0
        circuit_columns.append((np.full(len(hours_local), t_flow_c),
                                np.full(len(hours_local), t_ret_c), vdot_l_s))
    (t_flow1_c, t_ret1_c, vdot1_l_s), (t_flow2_c, t_ret2_c, vdot2_l_s) = circuit_columns
    df = pd.DataFrame(dict(zip(BMS_HEADERS, [
        _bms_text(hours_local), t_flow1_c, t_ret1_c, t_flow2_c, t_ret2_c, t_out_c.round(2),
        vdot1_l_s, vdot2_l_s], strict=True)))
    if bad_hours:
        df.iloc[10, 6] = 0.0                       # circuit 1: no flow
        df.iloc[20, 2] = df.iloc[20, 1] + 1.0      # circuit 1: return hotter than flow
        df.iloc[30, 3] = np.nan                    # circuit 2: missing flow temperature
    return df


def write_synthetic_bms_xlsx(path, **kwargs) -> None:
    """Write `make_synthetic_bms` to xlsx: one sheet, header on row 1, like the real export."""
    make_synthetic_bms(**kwargs).to_excel(path, index=False, engine="openpyxl")
