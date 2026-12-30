# CLAUDE.md: ES327 working agreement

Read this file in full at the start of every session. It is the contract for how we work.

## The project in one paragraph

BEng Systems Engineering final-year project (Warwick, module ES327), industry-sponsored by JLR.
Question: can waste heat from a ~700 kW HPC data centre in the basement of an office building
replace the building's gas-fired LTHW heating, and is it economically viable? The deliverable is a
traceable, physics-based **techno-economic model** in Python, evaluated across conservative /
central / optimistic scenarios against primary energy, CO2e, CAPEX, payback and break-even.
The report is marked on methodology (30 %) and results/analysis (50 %), so **traceability and
verification matter as much as the code**.

## Who you're working with

Rob: fluent in Python, controls/embedded background, new to industrial energy systems. He
wants to understand and be able to defend every line in a viva. Keep explanations short, plain
and concrete. At most one clarifying question at a time; otherwise make a sensible assumption
and say so.

## Hard rules (never break these)

1. **No report writing.** The Warwick brief forbids AI writing or rewriting any part of the
   report, PFS or SLDR. You may write code, docstrings, code comments, tests and technical docs
   in `docs/` *when asked*. Decision records (`docs/decisions/`) are written by Rob: you may
   list options, trade-offs and questions, but not the reasoning text.
2. **Sponsor data never enters this session.** Do not open, read, grep, print or summarise
   any sponsor data: `*.xlsx`, `data/raw/`, `data/interim/`, or folders outside the repo
   (e.g. `../Triangle_Building_Data_Centre_*`). Do not run scripts on real data
   (`explore_bms.py`, `ingest.py <xlsx>`, `fit_*` scripts with a real path). Build and test against
   **synthetic data with the identical layout**. Rob runs real-data scripts himself and reports
   back only pass/fail, shapes or errors.
3. **The repo is public.** Nothing sponsor-derived goes into code, comments, tests, docs or
   commit messages: no measured values, no statistics from real data, no names of JLR staff.
4. **Git:** never commit, push, rebase, reset, stash or delete files unless Rob says so
   explicitly. Finish each task by proposing a commit message; Rob commits.
5. **Spec before code.** No implementation until Rob has said OK to a written spec.
6. **Every number lives in `configs/base.yaml`** with `{value, unit, source, status}`. Code
   constants that duplicate a YAML value must have a test that fails if they drift.

## The loop for every task

1. **Spec (≤ 15 lines), then stop and wait for OK.** Cover:
   - the question it answers and which of the 5 boxes it sits in
   - inputs → function → outputs, with units
   - the equations, in plain words as well as symbols
   - assumptions, with register IDs, and any new YAML keys
   - tests, including **one worked example with numbers that Rob can check on paper**
   - the files that will change, and what is out of scope
2. **Implement** the smallest change that meets the spec.
3. **Verify:** `ruff check src` and `pytest` must pass. Also check that the new test fails when
   it should (break one input on purpose, then restore it).
4. **Report back:**
   - a table of *file → what → why → how*
   - **"Viva version"**: 3 sentences Rob could say aloud to explain it
   - what Rob should re-check by hand
5. **Paperwork**, in the same change:
   - YAML entries
   - `docs/assumptions.md` rows
   - a new decision-record stub if there was a real choice between alternatives
   - one row in `docs/ai_use_log.md`, labelled **"Spec-driven development"**: Rob's spec, what
     you implemented, how it was checked, and "Rob to review"
6. **Propose a commit message** that says exactly what changed. Then stop.

## Code style

Write the smallest change that correctly solves the task. Match the existing code's
style, naming, structure and error-handling patterns; read neighbouring files first
and reuse existing helpers rather than writing new ones.

Comments: only explain *why* something non-obvious is done. Never restate what the
code does, and never narrate changes ("updated", "fixed", "new") — that goes in the
commit message. No banner comments. Docstrings only on public functions, and don't
repeat type hints in them.

Errors: let unexpected errors propagate. Only catch exceptions you can actually handle,
and catch the specific type. No silent fallbacks, default return values, or mock data
to paper over failures. Don't validate states that can't occur.

Design: prefer plain functions over classes; no abstractions, interfaces, config
options or parameters that the current task doesn't need. No backwards-compatibility
shims unless asked — just update the call sites.

Hygiene: delete dead code, unused imports and debug prints; don't comment code out.
Don't create new files (docs, examples, scripts, _v2 copies) unless asked. Don't
touch code unrelated to the task. No emoji in code or logs.

Honesty: never hardcode values or special-case inputs to make tests pass. If something
can't be done properly, stop and say so instead of stubbing it.

Before finishing, review your own diff and remove anything a senior engineer would
flag as unnecessary.

## Architecture: five boxes, data flows top to bottom only

```
1 Inputs ──► 2 Demand (baseline) ──► 3 Heating system (emitters) ──► 4 Recovery options ──► 5 Evaluation
weather,      hourly building          lowest flow temp the            heat pump / direct use:    PE, CO2e,
BMS, config   heat load, kW            emitters accept, °C/hour        gas, elec, rejected, CAPEX  CAPEX, payback
                                                                   ▲
                                         data centre: 700 kW at ~32.5 °C (MOCK values)
```

| Box | Code | Status (11 Dec) |
|---|---|---|
| 1 Inputs | `config.py` (`load_config`, strict mode, `unverified`, `provenance_note`), `data/` (gas loader, validation, synthetic), `scripts/explore_bms.py` (Rob only) | works; `data/bms.py` BMS loader with column-layout safeguard (20 Dec, Rob to review) |
| 2 Demand | `baseline/model.py`: change-point fit, daily signature, blocked-weeks and forecast splits, DHW split; `normalised_rmse` (CV(RMSE)), `normalised_mean_bias` (NMBE). `ml/hourly.py`: hourly demand = physics + learned residual (M0/M1/M2) | v0 built on synthetic data, `scripts/fit_baseline.py` (20 Dec), `scripts/fit_ml.py` (27 Dec, Rob to review); need Rob's real-data runs |
| 3 Heating | `physics/emitters.py`: eq. 1–3, `emitter_output_kw`, `load_emitters` (4 types, AHU ε derived from its rating point) | eq. 4–6 stubs; no box 3 → 4 interface yet |
| 4 Recovery | `recovery/options.py`: `HeatPumpToLTHW` stub; `physics/thermo.py` has COP helpers | stub |
| 5 Evaluation | `scenarios/runner.py`: `status_quo_gas`, `run_all` stub; `scenarios/monte_carlo.py`: sampling between the three scenarios (Gate 1 stretch, 27 Dec, Rob to review); economics archived in `legacy/` | Monte Carlo mechanics built early; `run_all` stub |
| Contracts | `interfaces.py`: `DemandResult`, `OptionResult` | needs `HeatingSystemResult` |

Emitter design note: `docs/emitters_design.md` (equations 1–6, tests, later extensions).

## Conventions

- **Steady state, hourly, lumped.** No transients. Each emitter type is one lumped emitter.
- **Code style:** stateless functions (arrays in, arrays out), numpy-vectorised over 8,760 hours.
  Units go in names (`_c`, `_k`, `_kw`, `_kg_s`). Heat is in kW; cp is in kJ/(kg·K).
- **Status values in YAML:** `placeholder` (blocks strict mode), `mock` (runs, but is flagged),
  `sponsor`, `literature` (a reference Rob has read), `derived`.
- **Every output** (plot title, CSV header, KPI table) carries `provenance_note(load_config(...))`.
- **Register IDs** go at the start of the YAML `source` string, e.g. `"T3: ..."`.
- **Outputs** go to `outputs/` (gitignored). Scripts live in `scripts/`, with
  `argparse --scenario` (default `central`).
- **Tests:** every equation gets a hand-calculable test. Use `pytest.approx` for floats.
- **Style and tooling:** ruff with line length 100. Python ≥ 3.11. No new dependencies without
  asking (numpy, scipy, pandas and matplotlib are already there).
- Rob works on Windows/PowerShell; give commands in that form.

## Decisions made so far

- Python is the core model language; MATLAB/Simulink only behind a gate.
- Citations use IEEE numbered style (agreed with the supervisor).
- Baseline is calibrated on one heating season of data, a constraint agreed with stakeholders
  (decision record 0004, 20 Dec).
- AHU coils: a v1 constant-effectiveness model, with ε derived from the coil's rating point
  (decision record 0001: still to write).
- Mock values are allowed to run but must be flagged on every output.
- Stretch goals:
  - Gate 1 (22 Jan): Monte Carlo uncertainty
  - Gate 2 (19 Feb): simulation app
  - Default until then is calcs plus plots/CSV, no UI (proposed: confirm with supervisor).
- ML role: (A) hourly residual correction, chosen by Rob on 27 Dec (decision 0005); the PFS
  described a surrogate, so this is a recorded scope change. Both the baseline and the ML are scored on blocked weeks (main) and a forecast
  stress test (Rob, 27 Dec).
- ML options as first framed:
  - (A) residual correction on top of the physics baseline: must beat physics alone on a
    held-out time block, measured by CV(RMSE)/NMBE
  - (B) a surrogate model for Monte Carlo runs, only worth it if the full model is slow

## Plan to the next milestones (MoSCoW: M = must, S = should, C = could)

**Phase 1, w/c 14 Dec: baseline v0 (milestone: baseline validated, 18 Dec)**
- M: `data/bms.py`, a package loader for the BMS layout:
  - columns by position, BST/GMT → UTC
  - heat per circuit, Q = ρ·V̇·cp·ΔT (ρ and cp from YAML)
  - a bad-hour flag (ΔT ≤ 0 or V̇ ≤ 0)
  - a synthetic fixture with the same layout, and tests
- M: baseline model form, a change-point energy signature on daily data:
  `Q = Q_base + UA · max(T_bal − T_out, 0)`
  - fit `T_bal` by grid search, `Q_base` and `UA` by least squares (numpy only)
  - split train/test by time block, never shuffled
  - report CV(RMSE) and NMBE (Rob verifies the ASHRAE Guideline 14 thresholds himself)
- M: `scripts/fit_baseline.py` (Rob runs it on real data): fit parameters, metrics, plot with
  `provenance_note`
- M: decision-record stubs for Rob:
  - 0001 AHU model
  - 0002 baseline model form
  - 0003 bad-hour cleaning rule
- S: water density into YAML `properties:`; `data_register.md` row for the new BMS file version

**Phase 2, 21–24 Dec (light): finish box 3**
- M: eq. 4 `solve_return_temp_c` (brentq), eq. 5 `min_flow_temp_for_load_c` (closed form),
  eq. 6 `circuit_output`, all with the tests in the design note
- M: `HeatingSystemResult` in `interfaces.py`, plus a decision on how load is split between
  emitter types/circuits
- S: `scripts/emitter_curves.py` (if not already done)

**25–27 Dec: off.**

**Phase 3, 28 Dec – 3 Jan: box 4 v1**
- M: `HeatPumpToLTHW.simulate`, an hourly balance:
  - data-centre heat available (mock)
  - COP = `cop_heating(sink = flow temp from box 3, source = CHW return)`
  - heat supplied = min(demand, HP output)
  - residual gas, electricity and rejected heat → `OptionResult`
  - the data centre stays cooled every hour (JLR priority 1)
- M: bring economics back from `legacy/` (NPV, payback, break-even) with tests

**Phase 4, 4–10 Jan: end to end**
- M: `run_all` for one option, central scenario → a KPI table carrying `provenance_note`
- M: update the README diagram to the five boxes, and create `docs/assumptions.md` (register
  with IDs)
- M: a MoSCoW list per box, and the **Monte Carlo Gate 1 checklist**: baseline validated, a
  range for every parameter in the scenario files, runtime of one run, decision by 22 Jan
- Then January exams: maintenance only.

**Later dates:**
- ML decision; Gate 1, 22 Jan; full report draft, 17 Feb; Gate 2, 19 Feb
- Internal deadline, 12 Mar; submission (Report + SLDR), 18 Mar
- Mock viva, 26 Apr; viva, 7 May

## Open questions (don't guess these: flag them)

- Does the repo stay public? Confirm with JLR and the supervisor.
- What are the sponsor data terms?
- Flow meter: location. (Answered 20 Dec: historical volume flows exist per circuit for circuits 1
  and 2; the log is hourly.)
- Do the two LTHW circuits cover all of the building's heating? **Working assumption B2: yes**
  (`docs/assumptions.md`); confirm with facilities in Jan.
- Do circuits 1 and 2 include the DHW calorifier feed? **Working assumption B1: yes, as a flat
  base load inside Q_base**; confirm with facilities in Jan.
- Which emitter types are on which circuit?
- Emitter/AHU schedules and their rating conditions.
- Pumps: constant or variable speed?
- Supply: fixed setpoint or weather-compensated?
- Real gas data for the same period; boiler count.
- Real data-centre details (the current 700 kW and 18 / ~32.5 °C are mock).

## Commands (PowerShell, repo root)

```powershell
.\.venv\Scripts\Activate.ps1
git config core.hooksPath .githooks                     # once per clone: blocks sponsor data
ruff check src
pytest
python scripts\fit_baseline.py --synthetic                # or a path to the BMS export
python scripts\fit_ml.py --synthetic                      # or a path to the BMS export
python scripts\run_monte_carlo.py --synthetic             # or a path to the BMS export
python scripts\emitter_curves.py --scenario central     # once it exists
```