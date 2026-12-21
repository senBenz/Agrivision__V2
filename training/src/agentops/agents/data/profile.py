"""Load a raw batch and measure its quality problems."""

import io

import pandas as pd

from agentops.agents.data.schema import (
    MIN_ROWS, NUMERIC, POSITIVE_LABEL, REQUIRED, SENTINELS, TARGET, VALID_RANGES,
)


class DataQualityError(Exception):
    """The batch cannot be used at all: the pipeline stops."""


def load_raw(data: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(data), na_values=["?", ""], skipinitialspace=True)
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise DataQualityError(f"required columns missing: {missing}")
    frame = frame[REQUIRED].copy()
    labels = frame[TARGET].astype(str).str.strip().str.rstrip(".")  # some UCI files write ">50K."
    frame[TARGET] = (labels == POSITIVE_LABEL).astype(int)
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def profile(frame: pd.DataFrame) -> dict:
    """Counts of every problem the cleaning plan can address."""
    invalid = {
        column: int(((frame[column] < low) | (frame[column] > high)).sum())
        for column, (low, high) in VALID_RANGES.items()
    }
    outliers = {}
    for column in NUMERIC:
        q1, q3 = frame[column].quantile([0.25, 0.75])
        spread = q3 - q1
        if spread > 0:
            outliers[column] = int(((frame[column] < q1 - 3 * spread) | (frame[column] > q3 + 3 * spread)).sum())
    return {
        "rows": len(frame),
        "duplicates": int(frame.duplicated().sum()),
        "missing": {column: int(count) for column, count in frame.isna().sum().items() if count},
        "invalid": {column: count for column, count in invalid.items() if count},
        "sentinels": {column: int((frame[column] == value).sum()) for column, value in SENTINELS.items()},
        "outliers": {column: count for column, count in outliers.items() if count},
        "positive_rate": round(float(frame[TARGET].mean()), 4),
    }


def check_usable(frame: pd.DataFrame) -> None:
    if len(frame) < MIN_ROWS:
        raise DataQualityError(f"only {len(frame)} rows after cleaning (minimum {MIN_ROWS})")
    if frame[TARGET].nunique() < 2:
        raise DataQualityError("target has a single class after cleaning")
