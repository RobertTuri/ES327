"""Runs options across conservative/central/optimistic scenarios and collects KPIs
(primary energy, CO2e, CAPEX, payback, break-even). Monte Carlo sampling between the three
scenarios lives in `monte_carlo.py` (Gate 1 stretch).
"""

from __future__ import annotations

from waste_heat_model.config import values

SCENARIOS = ("conservative", "central", "optimistic")


def status_quo_gas(heat_kwh: float, cfg: dict) -> dict[str, float]:
    """Gas, cost and CO2e of meeting heat_kwh with the existing boilers (the do-nothing case).

    gas in = heat / boiler efficiency;  cost = gas * price;  CO2e = gas * emission factor.
    """
    v = values(cfg)
    gas_kwh = heat_kwh / v["heating_system.boiler_efficiency"]
    return {"gas_kwh": gas_kwh,
            "gas_cost_gbp": gas_kwh * v["economics.gas_price_gbp_per_kwh"],
            "gas_co2e_kg": gas_kwh * v["carbon.gas_kgco2e_per_kwh"]}


def run_all(options, demand_model, weather, scenarios=SCENARIOS, strict=True):
    raise NotImplementedError("Wire up once baseline and one option are verified.")
