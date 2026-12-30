# 0005: Role of the ML component

- Date: 2026-12-27 (stub)
- Status: proposed (Rob chose option A on 27 Dec; rationale to write)
- Requirement(s) affected: (Rob to fill from docs/requirements.md)

## Context
The PFS described the ML as a fast surrogate for Monte Carlo runs, favouring causal methods.
Since then the baseline was built as a daily change-point model, while box 4 (heat-pump balance)
needs hourly demand, because peak hours decide how much gas the heat pump can displace.
On synthetic data one full Monte Carlo sample of the current chain takes milliseconds.

## Options considered
- **A. Hourly residual correction** (chosen 27 Dec, built in `ml/hourly.py`). Learns the
  within-day shape on top of the physics. Pro: fills a gap the model has (hourly demand);
  validated against measured data; physics still extrapolates the weather. Con: a scope change
  from the PFS that must be explained.
- **B. Surrogate for Monte Carlo** (PFS). Learns inputs -> KPIs from full-model runs. Pro:
  matches the PFS. Con: only useful if one run is slow; learns from the model, not the building,
  so adds no information; needs boxes 3 to 5 first.
- **C. Both, staged**: A now, B decided at Gate 1 from the measured runtime.
- **D. No ML**: the hour-of-week profile alone. Pro: simplest. Con: drops a planned objective.

Questions for Rob: does the supervisor accept A as meeting the PFS's ML objective? Is B still
wanted at Gate 1 if the runtime stays small?

## Decision and rationale
Rob to write.

## Consequences
Rob to write. SLDR: scope change from the PFS, with the evidence above.
