# 0004: Calibrate the baseline on one heating season of data

- Date: 2026-12-20
- Status: accepted (Rob, 20 Dec 2026)
- Requirement(s) affected: O8, O9

## Context
The BMS export available for calibration covers one heating season. The baseline test block
(B5) has to come from the same season. Discussed with stakeholders (per Rob, 20 Dec 2026).

## Options considered
- **One heating season, time-block split** (chosen). Pro: uses the data that exists, no wait.
  Con: one season's weather; the test block is a different part of the same season, so
  it doesn't test year-to-year variation.
- **Wait for a second season.** Pro: true out-of-season test. Con: not available in the project
  timeline.
- **Test block = one whole month** instead of the last 25 % of days. Pro: easy to explain.
  Con: one month may be mild or cold, which skews the test.

## Decision and rationale
Decision: one heating season is enough for v0; it is a data constraint agreed with stakeholders.
Rationale: Rob to write.

## Consequences
Rob to write. Question: should year-to-year weather become a sensitivity or Monte Carlo input?
