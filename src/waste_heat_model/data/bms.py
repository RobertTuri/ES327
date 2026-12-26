"""Loader for the hourly BMS export of the two secondary LTHW circuits (box 1, Inputs).

Layout of the export (zero-indexed). Columns are read by POSITION, because the header text has
an unreliable encoding (the degree sign arrives garbled):

  0  timestamp, text "DD-Mon-YY H:MM:SS AM/PM TZ", TZ = BST or GMT (UK local time)
  1  circuit 1 flow temperature, degC        2  circuit 1 return temperature, degC
  3  circuit 2 flow temperature, degC        4  circuit 2 return temperature, degC
  5  outdoor air temperature, degC
  6  circuit 1 volume flow, L/s              7  circuit 2 volume flow, L/s

Reading by position fails silently if the layout ever changes, so `check_bms_layout` checks the
content of every column before any heat is calculated.

Privacy: nothing here prints or logs data values. Errors and warnings name the column, the
check and the share of cells that failed, so they can be pasted back safely.
"""

from __future__ import annotations

import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from waste_heat_model.config import values
from waste_heat_model.physics.thermo import water_heat_flow_kw

N_COLUMNS = 8
NAMES = ("timestamp", "t_flow1_c", "t_ret1_c", "t_flow2_c", "t_ret2_c", "t_out_c",
         "vdot1_l_s", "vdot2_l_s")
WATER_TEMP_COLS = (1, 2, 3, 4)
T_OUT_COL = 5
FLOW_COLS = (6, 7)
CIRCUITS = {1: (1, 2, 6), 2: (3, 4, 7)}  # circuit -> (flow temp col, return temp col, flow col)
HEADER_HINTS = {1: "flow", 2: "return", 3: "flow", 4: "return", 5: "outside", 6: "flow",
                7: "flow"}
TZ_OFFSETS = {"BST": "+0100", "GMT": "+0000"}
TIMESTAMP_FORMAT = "%d-%b-%y %I:%M:%S %p %z"
OUTPUT_COLUMNS = ["t_out_c", "t_flow1_c", "t_ret1_c", "t_flow2_c", "t_ret2_c", "vdot1_l_s",
                  "vdot2_l_s", "q1_kw", "q2_kw", "q_kw", "bad1", "bad2", "bad_hour"]


class BmsLayoutError(ValueError):
    """The export does not look like the expected 8-column BMS layout."""


def parse_bms_timestamp(text, errors: str = "raise") -> pd.DatetimeIndex:
    """BMS text timestamps -> UTC. BST means UTC+1, GMT means UTC+0.

    The suffix matters: "26-Oct-25 1:30:00 AM BST" is 00:30 UTC but the same clock time with
    "GMT" is 01:30 UTC (the hour repeats when the clocks go back).
    errors="raise": any unknown suffix or bad format raises ValueError.
    errors="coerce": such rows become NaT (used by the layout check).
    """
    text = pd.Series(text, dtype="object").astype(str).str.strip()
    offset = text.str[-3:].map(TZ_OFFSETS)
    if errors == "raise" and offset.isna().any():
        raise ValueError(f"{int(offset.isna().sum())} timestamps without a BST/GMT suffix")
    with_offset = text.str[:-4] + " " + offset
    return pd.DatetimeIndex(pd.to_datetime(with_offset, format=TIMESTAMP_FORMAT, utc=True,
                                           errors=errors))


def circuit_heat_kw(vdot_l_s, t_flow_c, t_ret_c, rho_kg_m3, cp_kj_per_kg_k):
    """Heat delivered by one circuit, kW.

    mass flow  m_dot = rho * V_dot / 1000   (L/s -> m3/s, so kg/s)
    heat       Q = m_dot * cp * (T_flow - T_ret)
    """
    m_dot_kg_s = rho_kg_m3 * np.asarray(vdot_l_s, float) / 1000.0
    return water_heat_flow_kw(m_dot_kg_s, t_flow_c, t_ret_c, cp=cp_kj_per_kg_k)


def _plain_ascii(text) -> str:
    # Plain lower-case ASCII, so the garbled degree sign cannot break the header match.
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def _layout_error(col: int, check: str, share: float | None = None) -> BmsLayoutError:
    passed = "" if share is None else f" ({share:.0%} of cells passed)"
    return BmsLayoutError(f"col {col} ({NAMES[col]}): {check}{passed}")


def check_bms_layout(raw: pd.DataFrame, cfg: dict) -> None:
    """Raise BmsLayoutError unless `raw` looks like the 8-column BMS export.

    Checks, in order: column count; col 0 parses as timestamps; cols 1-7 are numeric;
    values sit inside plausible physical limits; flow is hotter than return on each circuit
    (catches swapped columns). Each share test needs >= bms_checks.min_valid_share of the
    non-empty cells to pass. A header mismatch only warns: the headers are the unreliable part.
    """
    params = values(cfg)
    min_share = params["bms_checks.min_valid_share"]
    if raw.shape[1] != N_COLUMNS:
        raise BmsLayoutError(f"expected {N_COLUMNS} columns, found {raw.shape[1]}")

    timestamps = parse_bms_timestamp(raw.iloc[:, 0], errors="coerce")
    share = float(timestamps.notna().mean()) if len(timestamps) else 0.0
    if share < min_share:
        raise _layout_error(0, "timestamps do not parse", share)

    limits = {col: (params["bms_checks.t_water_min_c"], params["bms_checks.t_water_max_c"])
              for col in WATER_TEMP_COLS}
    limits[T_OUT_COL] = (params["bms_checks.t_out_min_c"], params["bms_checks.t_out_max_c"])
    limits.update({col: (0.0, params["bms_checks.vdot_max_l_s"]) for col in FLOW_COLS})

    numeric_by_col = {}
    for col in range(1, N_COLUMNS):
        cells = raw.iloc[:, col].dropna()
        if cells.empty:
            raise _layout_error(col, "column is empty")
        numeric = pd.to_numeric(cells, errors="coerce")
        share = float(numeric.notna().mean())
        if share < min_share:
            raise _layout_error(col, "not numeric", share)
        numeric = numeric.dropna()
        low, high = limits[col]
        share = float(numeric.between(low, high).mean())
        if share < min_share:
            raise _layout_error(col, f"outside plausible range [{low}, {high}]", share)
        numeric_by_col[col] = numeric

    for circuit, (flow_col, return_col, _) in CIRCUITS.items():
        if not numeric_by_col[flow_col].median() > numeric_by_col[return_col].median():
            raise BmsLayoutError(f"circuit {circuit}: flow/return look swapped "
                                 f"(col {flow_col} vs {return_col})")

    for col, hint in HEADER_HINTS.items():
        if hint not in _plain_ascii(raw.columns[col]):
            warnings.warn(f"col {col} header does not mention '{hint}'; check the export layout",
                          stacklevel=2)


def bms_frame(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Checked raw export -> tidy hourly frame (UTC index) with heat and bad-hour flags.

    A circuit-hour is bad if dT <= 0, V_dot <= 0 or any input is NaN. Bad hours are flagged,
    never dropped: what to do with them is decision 0003.
    """
    check_bms_layout(raw, cfg)
    params = values(cfg)
    rho_kg_m3 = params["properties.rho_water_kg_per_m3"]
    cp_kj_per_kg_k = params["properties.cp_water_kj_per_kg_k"]
    index = parse_bms_timestamp(raw.iloc[:, 0]).rename("timestamp_utc")
    df = pd.DataFrame({NAMES[col]: pd.to_numeric(raw.iloc[:, col], errors="coerce").to_numpy(float)
                       for col in range(1, N_COLUMNS)}, index=index)
    for circuit in CIRCUITS:
        t_flow_c, t_ret_c = df[f"t_flow{circuit}_c"], df[f"t_ret{circuit}_c"]
        vdot_l_s = df[f"vdot{circuit}_l_s"]
        df[f"q{circuit}_kw"] = circuit_heat_kw(vdot_l_s, t_flow_c, t_ret_c, rho_kg_m3,
                                               cp_kj_per_kg_k)
        missing = t_flow_c.isna() | t_ret_c.isna() | vdot_l_s.isna()
        df[f"bad{circuit}"] = missing | (t_flow_c - t_ret_c <= 0) | (vdot_l_s <= 0)
    df["q_kw"] = df["q1_kw"] + df["q2_kw"]
    df["bad_hour"] = df["bad1"] | df["bad2"]
    return df[OUTPUT_COLUMNS].sort_index()


def load_bms(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Read the BMS xlsx (first sheet, header on row 1) and return `bms_frame` of it."""
    raw = pd.read_excel(path, header=0, engine="openpyxl")
    return bms_frame(raw, cfg)
