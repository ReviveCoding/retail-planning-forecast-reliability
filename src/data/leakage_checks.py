from __future__ import annotations

import numpy as np
import pandas as pd


def check_time_split(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Require finite, integral week identifiers and nonempty temporal splits."""
    train_weeks = pd.to_numeric(train["week_id"], errors="coerce").to_numpy(dtype=float)
    test_weeks = pd.to_numeric(test["week_id"], errors="coerce").to_numpy(dtype=float)
    if (
        not len(train_weeks)
        or not len(test_weeks)
        or not np.isfinite(train_weeks).all()
        or not np.isfinite(test_weeks).all()
        or not np.equal(train_weeks, np.floor(train_weeks)).all()
        or not np.equal(test_weeks, np.floor(test_weeks)).all()
    ):
        return {"valid": False, "max_train_week": None, "min_test_week": None}
    max_train = int(train_weeks.max())
    min_test = int(test_weeks.min())
    valid = max_train < min_test
    if "target_week_id" in train:
        labels = pd.to_numeric(train["target_week_id"], errors="coerce").to_numpy(dtype=float)
        valid = valid and bool(
            np.isfinite(labels).all()
            and np.equal(labels, np.floor(labels)).all()
            and (labels > train_weeks).all()
            and (labels < min_test).all()
        )
    return {"valid": valid, "max_train_week": max_train, "min_test_week": min_test}


def split_forecast_weeks(frame: pd.DataFrame, holdout_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve complete origin weeks and purge labels unavailable before the first origin."""
    origins = pd.to_numeric(frame["week_id"], errors="raise")
    targets = pd.to_numeric(frame["target_week_id"], errors="raise")
    if (origins.isna() | targets.isna() | (targets <= origins)).any():
        raise ValueError("Forecast rows must have a future target week.")
    weeks = np.sort(origins.unique())
    if not isinstance(holdout_weeks, (int, np.integer)) or not 0 < holdout_weeks < len(weeks):
        raise ValueError("Need a positive holdout and at least one earlier origin week.")
    cutoff = weeks[-holdout_weeks]
    train = frame.loc[targets < cutoff].copy()
    holdout = frame.loc[origins >= cutoff].copy()
    if not check_time_split(train, holdout)["valid"]:
        raise ValueError("Insufficient history after purging unavailable forecast labels.")
    return train, holdout


def assert_no_future_columns(feature_cols: list[str]) -> bool:
    """Catch case-insensitive target and future feature leakage indicators."""
    return not any(
        "target" in name.casefold() or "future" in name.casefold()
        for name in feature_cols
    )
