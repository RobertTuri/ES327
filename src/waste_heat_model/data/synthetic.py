"""Synthetic stand-in for the sponsor gas data.

Use this for tests, CI, demos, and any AI-assisted debugging, so real JLR data never
needs to leave approved storage. Shape and column names match `load_gas_figures`.
The numbers are invented and must never appear in the report as results.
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
    doy = idx.day_of_year.to_numpy()
    hod = idx.hour.to_numpy()
    t_out = (10.5 - 6.5 * np.cos(2 * np.pi * (doy - 20) / 365)
             + 3.0 * np.sin(2 * np.pi * (hod - 9) / 24)
             + rng.normal(0, 1.5, periods))
    occupied = (idx.day_of_week < 5) & (hod >= 6) & (hod < 19)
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
    out = []
    for t in ts_local:
        tz = "BST" if t.utcoffset() == pd.Timedelta(hours=1) else "GMT"
        out.append(f"{t:%d-%b-%y} {t.hour % 12 or 12}:{t:%M:%S} {t:%p} {tz}")
    return out


def make_synthetic_bms(*, rho_kg_m3: float, cp_kj_per_kg_k: float, start: str = "2025-10-01",
                       days: int = 60, seed: int = 0, q_base_kw: float = 50.0,
                       ua_kw_per_k: float = 20.0, t_bal_c: float = 15.0,
                       noise_frac: float = 0.0, bad_hours: bool = True) -> pd.DataFrame:
    """Raw BMS-layout table whose heat follows a known change-point law (invented numbers).

    Each UK-local day gets a mean outdoor temperature (uniform 0-20 degC) plus a daily swing.
    Hourly heat = q_base + UA * max(T_bal - T_day, 0), times (1 + noise), so the daily mean of
    good hours recovers the law. The heat is split 60/40 over two circuits at fixed flow and
    return temperatures, and the volume flow is solved from Q = rho * V_dot/1000 * cp * dT.
    rho and cp are passed in (from the YAML) so loader and generator use the same values.
    The index spans the 26 Oct 2025 clock change by default. A few deliberate bad hours are
    added if `bad_hours`.
    """
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="Europe/London")
    idx_utc = pd.date_range(t0.tz_convert("UTC"), (t0 + pd.DateOffset(days=days))
                            .tz_convert("UTC"), freq="h", inclusive="left")
    local = idx_utc.tz_convert("Europe/London")
    day_no = (local.normalize() - t0).days.to_numpy()
    t_day = rng.uniform(0.0, 20.0, days)[day_no]
    t_out = t_day + 3.0 * np.sin(2 * np.pi * (local.hour.to_numpy() - 9) / 24)
    q = (q_base_kw + ua_kw_per_k * np.clip(t_bal_c - t_day, 0, None)) \
        * (1 + rng.normal(0, noise_frac, len(local)))

    out = {}
    for k, share, (tf, tr) in ((1, 0.6, (70.0, 60.0)), (2, 0.4, (65.0, 57.0))):
        out[f"tf{k}"] = np.full(len(local), tf)
        out[f"tr{k}"] = np.full(len(local), tr)
        out[f"v{k}"] = share * q / (rho_kg_m3 * cp_kj_per_kg_k * (tf - tr)) * 1000.0
    df = pd.DataFrame({
        BMS_HEADERS[0]: _bms_text(local),
        BMS_HEADERS[1]: out["tf1"], BMS_HEADERS[2]: out["tr1"],
        BMS_HEADERS[3]: out["tf2"], BMS_HEADERS[4]: out["tr2"],
        BMS_HEADERS[5]: t_out.round(2),
        BMS_HEADERS[6]: out["v1"], BMS_HEADERS[7]: out["v2"],
    })
    if bad_hours:
        df.iloc[10, 6] = 0.0                       # circuit 1: no flow
        df.iloc[20, 2] = df.iloc[20, 1] + 1.0      # circuit 1: return hotter than flow
        df.iloc[30, 3] = np.nan                    # circuit 2: missing flow temperature
    return df


def write_synthetic_bms_xlsx(path, **kwargs) -> None:
    """Write `make_synthetic_bms` to xlsx: one sheet, header on row 1, like the real export."""
    make_synthetic_bms(**kwargs).to_excel(path, index=False, engine="openpyxl")
