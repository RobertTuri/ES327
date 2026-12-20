# 0003: Bad-hour cleaning rule

- Date: 2026-12-20 (stub)
- Status: proposed
- Requirement(s) affected: O8

## Context
`data/bms.py` flags a circuit-hour as bad if ΔT ≤ 0, V̇ ≤ 0 or any value is missing. It flags
only, never drops. `daily_signature` currently uses good hours only and drops a day with fewer
than `baseline.min_good_hours_per_day` (B4) good hours.

## Options considered
- **Drop bad hours, drop short days** (current v0 behaviour). Pro: simple, transparent.
  Con: can bias daily means if bad hours cluster at particular times (e.g. nights).
- **Treat ΔT ≤ 0 with V̇ > 0 as zero heat, not bad.** Pro: keeps genuine no-heating hours.
  Con: hides sensor faults.
- **Interpolate short gaps.** Pro: keeps more days. Con: invents data; must be logged in
  `data_register.md`.

Questions for Rob: what share of hours is flagged on the real data (counts only)? Are the
flagged hours mostly summer or night hours, when no heating is expected?

## Decision and rationale
Rob to write.

## Consequences
Rob to write.
