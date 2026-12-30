# ES327: Data-Centre Waste-Heat Reuse

Techno-economic model for reusing waste heat from an HPC data centre to replace
gas-fired heating in its host building. BEng Systems Engineering individual project,
University of Warwick, industry-sponsored.

**Status:** the baseline demand model runs on synthetic data. Heat recovery and evaluation are
still stubs, so the repo produces no techno-economic results yet. Most parameters are
placeholders.

## Architecture

Five boxes. Data flows one way, from inputs to evaluation.

```mermaid
flowchart TD
    BMS[(BMS export<br/>local only)] --> IN
    SYN[(Synthetic data)] --> IN
    CFG[(configs/<br/>base + scenarios)] --> IN
    IN[1 Inputs<br/>load, check layout, flag bad hours] --> DEM[2 Demand<br/>building heat load, kW]
    DEM --> HEAT[3 Heating system<br/>lowest flow temperature the emitters accept]
    HEAT --> REC[4 Recovery options<br/>heat pump or direct use]
    DC[(Data-centre heat<br/>mock values)] --> REC
    REC --> EVAL[5 Evaluation<br/>primary energy, CO2e, CAPEX, payback, break-even]
    ML[Hourly ML<br/>within-day shape on top of the physics] -.-> DEM

    classDef partial stroke-dasharray: 6 4
    classDef stub stroke-dasharray: 2 4
    class HEAT partial
    class REC,EVAL stub
```

Solid outline: works. Dashed: partly built. Dotted: stub.

| Box | Code (`src/waste_heat_model/`) | State |
|---|---|---|
| 1 Inputs | `config.py`, `data/` | Works: assumptions loader, BMS and gas loaders, hourly validation, synthetic data |
| 2 Demand | `baseline/model.py` | v0 works on synthetic data: change-point energy signature on daily means. Real-data run to do |
| 3 Heating system | `physics/emitters.py` | Emitter output works for four types. Return temperature, minimum flow temperature and mixed circuits to do |
| 4 Recovery options | `recovery/options.py`, `physics/thermo.py` | COP equations exist; the heat-pump option is a stub |
| 5 Evaluation | `scenarios/runner.py`, `scenarios/monte_carlo.py` | Status-quo gas KPI and Monte Carlo sampling between the three scenarios work (Gate 1 stretch). `run_all` is a stub; NPV and payback functions are parked in `legacy/economics/` |
| ML | `ml/hourly.py` | Works on synthetic data: hourly demand = physics + learned residual (hour-of-week profile or boosted trees), scored on blocked weeks and a forecast stress test. Real-data run to do |

`interfaces.py` holds the data contracts between boxes.

## Assumptions and traceability

- **Numbers** live in `configs/base.yaml`, each with a value, unit, source and status.
  `configs/scenarios/` overrides them for the conservative, central and optimistic cases.
- **Status** is `placeholder`, `mock`, `sponsor`, `literature` or `derived`. While any
  `placeholder` or `mock` value is loaded, the outputs of `fit_baseline.py` carry a warning line.
  Strict mode refuses to load placeholders.
- **Reasons** behind the assumptions are in `docs/assumptions.md`, linked by ID (e.g. `B1`).
  So far it covers the baseline, the BMS loader and the Monte Carlo method; the other
  parameters have no ID yet.
- **Ranges** for Monte Carlo come straight from the three scenario files: a parameter is
  sampled only if its value differs between them.
- **Design choices** are in `docs/decisions/`, and requirements in `docs/requirements.md`.

## Sponsor data

Sponsor data never enters this repo. Spreadsheets, everything in `data/` except
`data/synthetic/`, and `outputs/` are gitignored. Sponsor-derived parameter values go in
`configs/local.yaml`, also gitignored. A pre-commit hook refuses staged spreadsheets, CSVs,
`configs/local.yaml` and anything in `data/` outside `data/synthetic/`. Tests and CI use synthetic data only.

## Repository layout

```
configs/      parameters (base.yaml) and scenario overrides
data/         synthetic data; anything else here is local only
docs/         assumptions, decisions, requirements, data register, emitter design note, AI-use log
legacy/       archived code: economics functions, original scaffold, Monte Carlo placeholder
scripts/      entry points; also matlab/ and notebooks/
src/          the waste_heat_model package
tests/        pytest suite
```

## Quick start (Windows)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
git config core.hooksPath .githooks      # once per clone: turns on the sponsor-data check
pytest
python scripts\fit_baseline.py --synthetic
```

The last command writes the fitted parameters, daily predictions and a plot to `outputs/`.

| Script | What it does |
|---|---|
| `fit_baseline.py` | Fits the baseline to a BMS export, or to synthetic data with `--synthetic` |
| `fit_ml.py` | Trains and scores the hourly models on a BMS export, or on synthetic data with `--synthetic`; never saves a model |
| `run_monte_carlo.py` | Samples between the three scenario files and writes KPI ranges and a sensitivity (tornado) chart; also has `--synthetic` |
| `ingest.py` | Checks the sponsor gas data and saves it as Parquet; also has `--synthetic` |
| `explore_bms.py` | Exploratory plots of the BMS export; needs the sponsor file |

Python 3.11 or later. For MATLAB, run `scripts/matlab/startup.m` to add the project paths.
