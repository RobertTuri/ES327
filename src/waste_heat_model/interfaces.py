"""Contracts between the boxes, so each one can be developed and verified independently."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass
class DemandResult:
    """Host-building heat demand (kW), indexed like the input weather: daily from the
    change-point baseline, hourly from `ml.hourly.hourly_demand`."""
    heat_demand_kw: pd.Series


@dataclass
class OptionResult:
    """Hourly flows for one waste-heat option. All kW, same index as demand."""
    heat_supplied_kw: pd.Series      # to LTHW from recovered heat
    residual_gas_kw: pd.Series       # boiler top-up, as gas input
    elec_kw: pd.Series               # heat pumps, pumps, fans
    rejected_heat_kw: pd.Series      # DC heat not used (dry coolers etc.)
    capex_gbp: float


class DemandModel(Protocol):
    # Calibrated on measured LTHW heat (BMS circuits, kW), not gas: see decision 0002.
    def fit(self, weather: pd.DataFrame, heat_kw: pd.Series) -> DemandModel: ...
    def predict(self, weather: pd.DataFrame) -> DemandResult: ...


class RecoveryOption(Protocol):
    name: str
    def simulate(self, demand: DemandResult, weather: pd.DataFrame,
                 params: dict) -> OptionResult: ...
