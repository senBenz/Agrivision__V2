"""Cleaning plan: which fix to apply to each problem. Proposed by the LLM or by rules,
always validated against the allowed actions before anything touches the data."""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from agentops.agents.data.schema import CATEGORICAL, NUMERIC, SENTINELS, VALID_RANGES

MissingAction = Literal["median", "mode", "unknown", "drop_rows"]


class CleaningPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    drop_duplicates: bool = True
    missing: dict[str, MissingAction] = {}       # per column
    drop_invalid_rows: bool = True               # rows with impossible values (age -1, ...)
    clip_outliers: list[str] = []                # numeric columns clipped to their 1st-99th percentile
    reason: str = ""


def rule_based_plan(report: dict) -> CleaningPlan:
    """The fixed policy used by the classic pipeline and as the agent's fallback."""
    missing = {}
    for column in report["missing"]:
        if column in NUMERIC:
            missing[column] = "median"
        elif column in CATEGORICAL:
            missing[column] = "unknown"
        else:  # the target: a row without a label is useless
            missing[column] = "drop_rows"
    return CleaningPlan(drop_duplicates=True, missing=missing, drop_invalid_rows=True,
                        clip_outliers=[], reason="fixed rules")


def apply_plan(frame: pd.DataFrame, plan: CleaningPlan) -> tuple[pd.DataFrame, list[str]]:
    clean = frame.copy()
    actions: list[str] = []

    if plan.drop_invalid_rows:
        bad = pd.Series(False, index=clean.index)
        for column, (low, high) in VALID_RANGES.items():
            bad |= (clean[column] < low) | (clean[column] > high)
        if bad.any():
            actions.append(f"dropped {int(bad.sum())} rows with impossible values")
            clean = clean[~bad]

    for column in plan.clip_outliers:
        if column in NUMERIC and column not in SENTINELS:
            low, high = clean[column].quantile([0.01, 0.99])
            clean[column] = clean[column].clip(low, high)
            actions.append(f"clipped {column} to [{low:g}, {high:g}]")

    for column, action in plan.missing.items():
        count = int(clean[column].isna().sum()) if column in clean else 0
        if not count:
            continue
        if action == "drop_rows":
            clean = clean[clean[column].notna()]
        elif action == "median" and column in NUMERIC:
            clean[column] = clean[column].fillna(clean[column].median())
        elif action == "mode":
            clean[column] = clean[column].fillna(clean[column].mode().iloc[0])
        else:  # "unknown" (or "median" asked for a text column)
            clean[column] = clean[column].fillna("Unknown") if column in CATEGORICAL else \
                clean[column].fillna(clean[column].median())
        actions.append(f"{column}: {count} missing -> {action}")

    # anything the plan did not cover still gets a safe default, so training never sees NaN
    for column in clean.columns[clean.isna().any()]:
        count = int(clean[column].isna().sum())
        clean[column] = clean[column].fillna(clean[column].median() if column in NUMERIC else "Unknown")
        actions.append(f"{column}: {count} missing not covered by the plan -> default fill")

    if plan.drop_duplicates:
        before = len(clean)
        clean = clean.drop_duplicates()
        if len(clean) < before:
            actions.append(f"dropped {before - len(clean)} duplicate rows")

    return clean.reset_index(drop=True), actions
