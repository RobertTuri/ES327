# Hourly demand model (box 2)

`hourly.py` turns the daily change-point baseline into hourly heat demand for boxes 3 and 4:

    Q(h) = max(Q_phys(h) + r_hat(h), 0)

The physics term sets the weather response and the daily energy; the learned residual r_hat
adds the within-day shape (occupancy, weekends, holidays, thermal lag). Three candidates:
M0 physics only, M1 hour-of-week profile, M2 gradient-boosted trees with a monotonic constraint
on outdoor temperature. Each is scored on blocked weeks (main score, chooses the model) and on
a forecast stress test, with a separate training run per test. M2 is used only if it beats the
better simple model by `ml.min_rel_improvement` (assumption M5).

Models train from scratch in memory on every run and are never saved: what they learn comes
from sponsor data. `.gitignore`, the pre-commit hook and `tests/test_ml.py` back this up.

Run: `python scripts/fit_ml.py --synthetic` (or a path to the BMS export).
Assumptions M1 to M7 and B5 to B7 in `docs/assumptions.md`; decisions 0005 and 0006.
