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


def parse_bms_timestamp(s, errors: str = "raise") -> pd.DatetimeIndex:
    """BMS text timestamps -> UTC. BST means UTC+1, GMT means UTC+0.

    The suffix matters: "26-Oct-25 1:30:00 AM BST" is 00:30 UTC but the same clock time with
    "GMT" is 01:30 UTC (the hour repeats when the clocks go back).
    errors="raise": any unknown suffix or bad format raises ValueError.
    errors="coerce": such rows become NaT (used by the layout check).
    """
    s = pd.Series(s, dtype="object").astype(str).str.strip()
    offset = s.str[-3:].map(TZ_OFFSETS)
    if errors == "raise" and offset.isna().any():
        raise ValueError(f"{int(offset.isna().sum())} timestamps without a BST/GMT suffix")
    text = s.str[:-4] + " " + offset
    return pd.DatetimeIndex(pd.to_datetime(text, format=TIMESTAMP_FORMAT, utc=True,
                                           errors=errors))


def circuit_heat_kw(vdot_l_s, t_flow_c, t_ret_c, rho_kg_m3, cp_kj_per_kg_k):
    """Heat delivered by one circuit, kW.

    mass flow  m_dot = rho * V_dot / 1000   (L/s -> m3/s, so kg/s)
    heat       Q = m_dot * cp * (T_flow - T_ret)
    """
    m_dot_kg_s = rho_kg_m3 * np.asarray(vdot_l_s, float) / 1000.0
    return water_heat_flow_kw(m_dot_kg_s, t_flow_c, t_ret_c, cp=cp_kj_per_kg_k)


def _norm(text) -> str:
    # Plain lower-case ASCII, so the garbled degree sign cannot break the header match.
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def _fail(col: int, check: str, share: float | None = None) -> BmsLayoutError:
    tail = "" if share is None else f" ({share:.0%} of cells passed)"
    return BmsLayoutError(f"col {col} ({NAMES[col]}): {check}{tail}")


def check_bms_layout(raw: pd.DataFrame, cfg: dict) -> None:
    """Raise BmsLayoutError unless `raw` looks like the 8-column BMS export.

    Checks, in order: column count; col 0 parses as timestamps; cols 1-7 are numeric;
    values sit inside plausible physical limits; flow is hotter than return on each circuit
    (catches swapped columns). Each share test needs >= bms_checks.min_valid_share of the
    non-empty cells to pass. A header mismatch only warns: the headers are the unreliable part.
    """
    v = values(cfg)
    share_min = v["bms_checks.min_valid_share"]
    if raw.shape[1] != N_COLUMNS:
        raise BmsLayoutError(f"expected {N_COLUMNS} columns, found {raw.shape[1]}")

    ts = parse_bms_timestamp(raw.iloc[:, 0], errors="coerce")
    share = float(ts.notna().mean()) if len(ts) else 0.0
    if share < share_min:
        raise _fail(0, "timestamps do not parse", share)

    limits = {c: (v["bms_checks.t_water_min_c"], v["bms_checks.t_water_max_c"])
              for c in WATER_TEMP_COLS}
    limits[T_OUT_COL] = (v["bms_checks.t_out_min_c"], v["bms_checks.t_out_max_c"])
    limits.update({c: (0.0, v["bms_checks.vdot_max_l_s"]) for c in FLOW_COLS})

    num = {}
    for c in range(1, N_COLUMNS):
        cells = raw.iloc[:, c].dropna()
        if cells.empty:
            raise _fail(c, "column is empty")
        x = pd.to_numeric(cells, errors="coerce")
        share = float(x.notna().mean())
        if share < share_min:
            raise _fail(c, "not numeric", share)
        x = x.dropna()
        lo, hi = limits[c]
        share = float(x.between(lo, hi).mean())
        if share < share_min:
            raise _fail(c, f"outside plausible range [{lo}, {hi}]", share)
        num[c] = x

    for k, (cf, cr, _) in CIRCUITS.items():
        if not num[cf].median() > num[cr].median():
            raise BmsLayoutError(f"circuit {k}: flow/return look swapped (col {cf} vs {cr})")

    for c, hint in HEADER_HINTS.items():
        if hint not in _norm(raw.columns[c]):
            warnings.warn(f"col {c} header does not mention '{hint}'; check the export layout",
                          stacklevel=2)


def bms_frame(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Checked raw export -> tidy hourly frame (UTC index) with heat and bad-hour flags.

    A circuit-hour is bad if dT <= 0, V_dot <= 0 or any input is NaN. Bad hours are flagged,
    never dropped: what to do with them is decision 0003.
    """
    check_bms_layout(raw, cfg)
    v = values(cfg)
    rho, cp = v["properties.rho_water_kg_per_m3"], v["properties.cp_water_kj_per_kg_k"]
    idx = parse_bms_timestamp(raw.iloc[:, 0]).rename("timestamp_utc")
    df = pd.DataFrame({NAMES[c]: pd.to_numeric(raw.iloc[:, c], errors="coerce").to_numpy(float)
                       for c in range(1, N_COLUMNS)}, index=idx)
    for k in CIRCUITS:
        tf, tr, vd = df[f"t_flow{k}_c"], df[f"t_ret{k}_c"], df[f"vdot{k}_l_s"]
        df[f"q{k}_kw"] = circuit_heat_kw(vd, tf, tr, rho, cp)
        nan = tf.isna() | tr.isna() | vd.isna()
        df[f"bad{k}"] = nan | (tf - tr <= 0) | (vd <= 0)
    df["q_kw"] = df["q1_kw"] + df["q2_kw"]
    df["bad_hour"] = df["bad1"] | df["bad2"]
    return df[OUTPUT_COLUMNS].sort_index()


def load_bms(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Read the BMS xlsx (first sheet, header on row 1) and return `bms_frame` of it."""
    raw = pd.read_excel(path, header=0, engine="openpyxl")
    return bms_frame(raw, cfg)
