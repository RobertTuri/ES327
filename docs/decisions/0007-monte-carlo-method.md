# 0007: Monte Carlo method and Gate 1 go/no-go

- Date: 2026-12-27 (stub)
- Status: proposed
- Requirement(s) affected: (Rob to fill from docs/requirements.md)

## Context
Monte Carlo is the Gate 1 stretch goal (decision by 22 Jan 2027). Rob chose to build the
mechanics early (27 Dec) and move them to `legacy/` on a no-go, rather than start after the gate.
Built in `scenarios/monte_carlo.py` and `scripts/run_monte_carlo.py`; assumptions S1 to S5.

## Options considered
- **Where ranges come from.**
  - Min/max of the three scenario files, central as mode (built, S1). Pro: no new YAML schema;
    the Gate 1 item "a range for every parameter in the scenario files" is the input.
    Con: conservative/optimistic become range ends, so they must be chosen with that in mind.
  - Explicit range fields in `base.yaml`. Pro: ranges independent of the scenarios.
    Con: two places to keep consistent.
- **Distribution.**
  - Triangular (built, S2). Pro: uses all three values. Con: tails cut off at the ends.
  - Uniform between the ends. Pro: no "most likely" claim. Con: ignores the central value.
  - Normal or lognormal from literature. Pro: realistic tails. Con: needs a standard deviation
    per parameter that the sources may not give.
- **Sampling.** Latin hypercube (built, S3) vs plain random. LHS covers each range with fewer
  runs; plain random is simpler to explain.
- **Dependence.** Independent inputs (built, S4) vs correlated (e.g. gas and electricity
  prices). Correlation needs a source for the coefficient.
- **Sensitivity measure.** Spearman rank correlation (built) vs variance-based (Sobol)
  indices. Spearman is simple and needs no extra runs; Sobol separates interactions but needs
  many more runs and a design to match.
- **Surrogate.** Only needed if one full run is slow. `run_monte_carlo.py` prints seconds per
  run, so this can be decided from a measurement.

Questions for Rob: which direction is "conservative" for each parameter? Is P5/P95 the band
the supervisor expects?

## Decision and rationale
Rob to write.

## Consequences
Rob to write. On a no-go, `scenarios/monte_carlo.py`, `scripts/run_monte_carlo.py` and
`tests/test_monte_carlo.py` move to `legacy/`.
