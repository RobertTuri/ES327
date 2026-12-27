import subprocess
import sys

import pandas as pd
import pytest

from waste_heat_model.config import REPO_ROOT, load_config, provenance_note
from waste_heat_model.data.bms import NAMES as BMS_COLUMNS


def test_synthetic_run_writes_outputs_and_recovers_the_law(tmp_path):
    script = REPO_ROOT / "scripts" / "fit_baseline.py"
    subprocess.run([sys.executable, str(script), "--synthetic", "--out", str(tmp_path)],
                   check=True, capture_output=True)
    note = "SYNTHETIC DATA. " + provenance_note(load_config("central"))
    for name in ("baseline_fit.csv", "baseline_params.csv"):
        assert (tmp_path / name).read_text().splitlines()[0] == f"# {note}"
    correlation_plots = {f"correlation_{column}.png" for column in BMS_COLUMNS[1:]}
    assert {path.name for path in tmp_path.glob("*.png")} == {
        "baseline_fit.png", "baseline_diagnostics.png", *correlation_plots}

    params = pd.read_csv(tmp_path / "baseline_params.csv", comment="#", index_col=0)["value"]
    # The synthetic export is generated from Q_base 50 kW, UA 20 kW/K, T_bal 15 degC.
    assert params["q_base_kw"] == pytest.approx(50, rel=0.02)
    assert params["ua_kw_per_k"] == pytest.approx(20, rel=0.02)
    assert params["t_bal_c"] == pytest.approx(15, abs=0.2)
    assert params["dhw_kw"] + params["other_base_kw"] == pytest.approx(params["q_base_kw"])
