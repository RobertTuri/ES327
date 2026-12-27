"""Data-quality checks for an hourly time series. Returns a report; never alters the data.

Cleaning decisions (drop, interpolate, cap) are recorded in docs/data_register.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd


@dataclass
class ValidationReport:
    n_rows: int
    start: str
    end: str
    duplicate_timestamps: int
    missing_hours: int
    nan_counts: dict[str, int]
    negative_counts: dict[str, int]
    non_hourly_steps: int
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def ok(self) -> bool:
        return not self.flags


def validate_hourly(df: pd.DataFrame, nonneg_cols: tuple[str, ...] = ("gas_kwh",),
                    t_range: tuple[float, float] = (-25.0, 45.0)) -> ValidationReport:
    idx = df.index
    n_duplicates = int(idx.duplicated().sum())
    expected = pd.date_range(idx.min().floor("h"), idx.max().ceil("h"), freq="h")
    n_missing = int(len(expected.difference(idx.unique())))
    steps = idx.to_series().diff().dropna()
    n_non_hourly = int((steps != pd.Timedelta(hours=1)).sum())
    nan_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    negative_counts = {c: int((df[c] < 0).sum()) for c in nonneg_cols if c in df}

    flags: list[str] = []
    if n_duplicates:
        flags.append(f"{n_duplicates} duplicate timestamps (check autumn DST change)")
    if n_missing:
        flags.append(f"{n_missing} missing hours (check spring DST change / logger gaps)")
    if any(nan_counts.values()):
        flags.append(f"NaNs present: {nan_counts}")
    if any(negative_counts.values()):
        flags.append(f"negative values: {negative_counts}")
    if "t_out_c" in df:
        t_min_c, t_max_c = t_range
        n_out_of_range = int(((df["t_out_c"] < t_min_c) | (df["t_out_c"] > t_max_c)).sum())
        if n_out_of_range:
            flags.append(f"{n_out_of_range} outside temps outside {t_range} degC")
    return ValidationReport(len(df), str(idx.min()), str(idx.max()), n_duplicates,
                            n_missing, nan_counts, negative_counts, n_non_hourly, flags)
