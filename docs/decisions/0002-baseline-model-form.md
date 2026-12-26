# 0002: Baseline model form and train/test split

- Date: 2026-12-20 (stub)
- Status: proposed
- Requirement(s) affected: O8, O9

## Context
The baseline (box 2) has to predict the building's heat demand from outdoor temperature, using
hourly BMS data from the two LTHW circuits. Implemented in v0 as a change-point energy
signature on daily means (`baseline/model.py`).

## Options considered
- **Change-point energy signature, daily means** (implemented): Q = Q_base + UA·max(T_bal − T_out, 0).
  Pro: 3 parameters, each with a physical meaning; numpy only; standard in ASHRAE Guideline 14.
  Con: no occupancy or solar effects; daily, not hourly.
- **Hourly degree-hour regression with occupancy terms.** Pro: hourly output for box 4.
  Con: more parameters; needs an occupancy schedule we don't have.
- **RC (resistance-capacitance) network.** Pro: captures thermal mass. Con: needs fabric data
  we don't have; harder to calibrate and to defend.
- Split: **time block** (first part trains, last part tests) vs random days. Random days leak
  weather patterns between train and test.

Questions for Rob: does box 4 need hourly demand, so that v1 needs an hourly profile on top?
Do the metrics use n or n − p (Guideline 14 uses degrees of freedom)?

## Decision and rationale
Rob to write.

## Consequences
Rob to write.
