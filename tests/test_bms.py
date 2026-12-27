"""Box 1: BMS loader, circuit heat and the column-layout safeguard (all synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from waste_heat_model.config import load_config, values
from waste_heat_model.data.bms import (
    OUTPUT_COLUMNS,
    BmsLayoutError,
    bms_frame,
    check_bms_layout,
    circuit_heat_kw,
    load_bms,
    parse_bms_timestamp,
)
from waste_heat_model.data.synthetic import make_synthetic_bms, write_synthetic_bms_xlsx

CFG = load_config("central")
V = values(CFG)
PROPS = dict(rho_kg_m3=V["properties.rho_water_kg_per_m3"],
             cp_kj_per_kg_k=V["properties.cp_water_kj_per_kg_k"])


def raw(**kw):
    return make_synthetic_bms(**PROPS, **kw)


def test_worked_example_circuit_heat():
    # 10 L/s, rho 980, cp 4.18, 70 -> 60 degC: m_dot = 9.8 kg/s, Q = 9.8 * 4.18 * 10 = 409.64 kW
    assert circuit_heat_kw(10, 70, 60, 980, 4.18) == pytest.approx(409.64)


def test_bst_and_gmt_give_different_utc_hours():
    utc = parse_bms_timestamp(["26-Oct-25 1:30:00 AM BST", "26-Oct-25 1:30:00 AM GMT"])
    assert utc[0] == pd.Timestamp("2025-10-26 00:30", tz="UTC")
    assert utc[1] == pd.Timestamp("2025-10-26 01:30", tz="UTC")


def test_unknown_timezone_suffix_raises():
    with pytest.raises(ValueError):
        parse_bms_timestamp(["26-Oct-25 1:30:00 AM CET"])


def test_bad_hour_flags():
    r = raw(days=2, bad_hours=False)
    r.iloc[0, 2] = r.iloc[0, 1]          # dT = 0
    r.iloc[1, 2] = r.iloc[1, 1] + 2.0    # dT < 0
    r.iloc[2, 6] = 0.0                   # no flow
    r.iloc[3, 1] = np.nan                # missing value
    df = bms_frame(r, CFG)
    assert df["bad1"].iloc[:4].all() and not df["bad2"].iloc[:4].any()
    assert df["bad_hour"].sum() == 4


def test_fixture_round_trip_through_xlsx(tmp_path):
    p = tmp_path / "bms.xlsx"
    write_synthetic_bms_xlsx(p, **PROPS, days=40)   # spans the 26 Oct clock change
    df = load_bms(p, CFG)
    assert list(df.columns) == OUTPUT_COLUMNS and len(OUTPUT_COLUMNS) == 13
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert df["bad_hour"].sum() == 3


def test_clean_fixture_passes_layout_check():
    check_bms_layout(raw(days=5), CFG)


def test_wrong_column_count_raises():
    with pytest.raises(BmsLayoutError, match="expected 8 columns"):
        check_bms_layout(raw(days=5).iloc[:, :7], CFG)


def test_non_timestamp_first_column_raises():
    r = raw(days=5)
    r.iloc[:, 0] = "not a date"
    with pytest.raises(BmsLayoutError, match="col 0"):
        check_bms_layout(r, CFG)


def test_text_in_numeric_column_raises():
    r = raw(days=5)
    r[r.columns[4]] = "n/a"
    with pytest.raises(BmsLayoutError, match="col 4.*not numeric"):
        check_bms_layout(r, CFG)


def test_out_of_range_column_raises():
    r = raw(days=5)
    r[r.columns[3]] = 120.0              # water above 100 degC
    with pytest.raises(BmsLayoutError, match="col 3.*range"):
        check_bms_layout(r, CFG)


def test_water_temperature_in_outdoor_column_raises():
    # A shifted layout that puts a 70 degC flow temperature where the outdoor temperature goes.
    r = raw(days=5)
    r[r.columns[5]] = r[r.columns[1]]
    with pytest.raises(BmsLayoutError, match="col 5.*range"):
        check_bms_layout(r, CFG)


def test_swapped_flow_and_return_raises():
    # Worked example: circuit 1 flow 70 / return 60, swapped -> median flow 60 < return 70.
    r = raw(days=5)
    cols = list(r.columns)
    cols[1], cols[2] = cols[2], cols[1]
    with pytest.raises(BmsLayoutError, match="circuit 1: flow/return look swapped"):
        check_bms_layout(r[cols], CFG)


def test_header_mismatch_only_warns():
    r = raw(days=5)
    r = r.rename(columns={r.columns[5]: "Tmp"})
    with pytest.warns(UserWarning, match="col 5"):
        check_bms_layout(r, CFG)


def test_errors_do_not_print_values():
    r = raw(days=5)
    r[r.columns[3]] = 123.456
    with pytest.raises(BmsLayoutError) as e:
        check_bms_layout(r, CFG)
    assert "123" not in str(e.value)
