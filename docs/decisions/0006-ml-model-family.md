# 0006: Model family for the hourly residual

- Date: 2026-12-27 (stub)
- Status: proposed
- Requirement(s) affected: (Rob to fill from docs/requirements.md)

## Context
The hourly residual (measured heat minus the change-point physics) is learned from about 6,000
training hours with six weather and calendar inputs. Built: M1 and M2 below, chosen per run by
the acceptance rule M5 on blocked weeks, with M0 as the benchmark.

## Options considered
- **M1 hour-of-week profile** (built). 168 averages. Pro: checkable by hand, no tuning.
  Con: no weather interaction (e.g. longer warm-up on cold mornings).
- **M2 gradient-boosted trees** (built, scikit-learn HistGradientBoostingRegressor). Pro: strong
  on small tabular data [Grinsztajn et al. 2022]; monotonic constraint in temperature; no new
  dependency. Con: not checkable by hand; explained with permutation importance.
- **Linear regression with hour x weekday dummies and temperature terms.** Pro: coefficients
  are readable. Con: interactions must be chosen by hand.
- **Feed-forward neural network (MLP).** Pro: familiar "ML". Con: weaker than trees on small
  tabular data, needs scaling and more tuning, no built-in monotonic constraint.
- **Acceptance margin** (M5, 10 %) and the settings grid (M6): alternatives are a statistical
  test between models, or a larger grid.

Questions for Rob: is a neural network wanted as an extra comparison for the viva?

## Decision and rationale
Rob to write.

## Consequences
Rob to write.
