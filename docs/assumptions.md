# Assumptions register

One row per assumption. Every YAML `source` string starts with the ID of its row here.
ID prefixes: `P` properties and data checks, `B` baseline/demand, `S` scenarios and Monte
Carlo (more prefixes come with the
full register: `D` data centre, `E` emitters, `H` heating system, `HP` heat pump, `C` carbon,
`F` finance). P1 and P2 are reserved for cp of water and air when the existing YAML rows are
moved onto IDs.

Status follows `configs/base.yaml`: placeholder, mock, sponsor, literature, derived.
"Rob to check" means it is not verified yet.

| ID | YAML key(s) | Value | Unit | Status | Used in | Basis / candidate source | Rob to check |
|----|-------------|-------|------|--------|---------|--------------------------|--------------|
| P3 | `properties.rho_water_kg_per_m3` | 980 | kg/m³ | placeholder | `data/bms.py` (mass flow from volume flow) | Water density at ~60–70 °C; candidate: CIBSE Guide C property tables | Value at the circuits' operating temperature |
| P4 | `bms_checks.*` | 0.95; 0–100 °C; −30–45 °C; 0–50 L/s | mixed | placeholder | `data/bms.py` (`check_bms_layout`) | Generic physical plausibility limits for the column-layout safeguard; engineering judgement, not from measured data | Limits wide enough for real data; Rob reports pass/fail only |
| B1 | `baseline.dhw_share_of_q_base` | 0.5 (range 0.25 / 0.5 / 1.0) | – | placeholder | `baseline/model.py` (`dhw_split`), later box 4 | The DHW calorifier feed is inside the metered circuit 1 and 2 flows, and its load is roughly constant and weather-independent, so it sits in Q_base. Basis: Rob's qualitative look at the data, 20 Dec 2026 (no values recorded). Share and range are invented round numbers | Confirm with facilities/BMS team, Jan 2027. **Main risk:** if the calorifier feed is not metered, Q_base under-counts DHW |
| B2 | – (scope, no number) | two circuits = all space heating | – | placeholder | `baseline/model.py`, `data/bms.py` | LTHW circuits 1 and 2 together carry all of the building's heating. Basis: nothing else is apparent in the data and the sponsor has mentioned no other circuit (Rob, 20 Dec 2026) | Confirm with facilities, Jan 2027. If wrong, the baseline is a partial load |
| B3 | `baseline.t_bal_grid_min_c`, `_max_c`, `_step_k` | 10, 20, 0.1 | °C, °C, K | placeholder | `baseline/model.py` (`t_bal_grid`) | Search range for the balance temperature; fit warns if the best value sits on an edge | Range against typical UK office balance points (decision 0002) |
| B4 | `baseline.min_good_hours_per_day` | 20 | h | placeholder | `baseline/model.py` (`daily_signature`) | A day with fewer good hours is dropped from the daily signature | Decision 0003 (bad-hour rule) |
| B5 | `baseline.test_fraction` | 0.25 | – | placeholder | `baseline/model.py` (`split_by_time`) | Last 25 % of days held out as the test block, never shuffled; one heating season of data (decision 0004) | Decisions 0002, 0004 |
| S1 | scenario files (`configs/scenarios/*.yaml`) | low = smallest, mode = central, high = largest of the three values | – | placeholder | `scenarios/monte_carlo.py` (`parameter_ranges`) | The three scenario files are the only range information available, so they define each sampled parameter's range. The conservative/optimistic values for boiler efficiency, gas price and gas emission factor are invented round numbers so the mechanics have something to sample | Replace the invented ends from the lit review; check which direction is "conservative" for each parameter |
| S2 | – (method) | triangular distribution | – | placeholder | `scenarios/monte_carlo.py` (`sample_inputs`) | Three-point estimates map directly onto a triangular distribution; uniform is the alternative (decision 0007) | Decision 0007 |
| S3 | `mc.n_samples`, `mc.seed` | 1000, 0 | – | placeholder | `scripts/run_monte_carlo.py` | Latin hypercube sampling; fixed seed so runs repeat exactly | Convergence: do P5/P50/P95 settle by 1000 runs? |
| S4 | – (method) | inputs sampled independently | – | placeholder | `scenarios/monte_carlo.py` (`sample_inputs`) | No correlation data. Known weakness: gas and electricity prices move together | Decision 0007 |
| S5 | `mc.summary_quantiles` | 0.05, 0.5, 0.95 | – | placeholder | `scripts/run_monte_carlo.py` (`mc_summary.csv`) | Reporting choice: P5 / P50 / P95 per KPI | Agree the reported band with the supervisor |
