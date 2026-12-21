import io

import numpy as np
import pandas as pd
import pytest

from agentops.agents.data.agent import run_data_agent
from agentops.agents.data.cleaning import CleaningPlan, apply_plan, rule_based_plan
from agentops.agents.data.profile import DataQualityError, load_raw, profile
from agentops.shared.storage import DATASETS, RAW
from tests.conftest import FakeLLM


def dirty(raw: pd.DataFrame) -> pd.DataFrame:
    frame = pd.concat([raw, raw.tail(30)], ignore_index=True)  # 30 duplicates (untouched rows)
    frame.loc[:49, "occupation"] = "?"                           # 50 missing
    frame.loc[60:64, "age"] = -1                                 # 5 impossible ages
    return frame


def to_raw_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def test_load_raw_turns_question_marks_into_missing_and_target_into_0_1(raw_frame):
    frame = load_raw(to_raw_bytes(dirty(raw_frame)))

    assert frame["occupation"].isna().sum() == 50
    assert set(frame["income"].unique()) <= {0, 1}


def test_load_raw_rejects_missing_required_column(raw_frame):
    with pytest.raises(DataQualityError, match="hours-per-week"):
        load_raw(to_raw_bytes(raw_frame.drop(columns=["hours-per-week"])))


def test_profile_counts_problems(raw_frame):
    report = profile(load_raw(to_raw_bytes(dirty(raw_frame))))

    assert report["duplicates"] == 30
    assert report["missing"]["occupation"] == 50
    assert report["invalid"]["age"] == 5
    assert report["sentinels"]["capital-gain"] > 0  # 99999 placeholder values


def test_rule_plan_and_apply_produce_clean_data(raw_frame):
    frame = load_raw(to_raw_bytes(dirty(raw_frame)))
    plan = rule_based_plan(profile(frame))

    clean, actions = apply_plan(frame, plan)

    assert not clean.duplicated().any()
    assert clean.isna().sum().sum() == 0
    assert (clean["age"] >= 17).all()
    assert actions  # every applied step is logged


def test_plan_rejects_unknown_action():
    with pytest.raises(ValueError):
        CleaningPlan(drop_duplicates=True, missing={"occupation": "delete_column"})


def test_agent_versions_dataset_by_hash(storage, raw_frame):
    storage.put_bytes(RAW, "adult/batch.csv", to_raw_bytes(dirty(raw_frame)))

    ref, report = run_data_agent("adult/batch.csv", storage, llm=None)
    again, _ = run_data_agent("adult/batch.csv", storage, llm=None)

    assert ref.version == again.version  # same input -> same hash -> same version
    assert ref.key == f"adult/{ref.version}/test.csv"
    assert ref.reference_key == f"adult/{ref.version}/train.csv"
    assert ref.sensitive_columns == ["sex", "race"]
    manifest = storage.get_json(DATASETS, f"adult/{ref.version}/manifest.json")
    assert manifest["sha256"].startswith(ref.version)
    assert manifest["plan_decided_by"] == "rules"
    train = storage.get_frame(DATASETS, ref.reference_key)
    test = storage.get_frame(DATASETS, ref.key)
    assert len(train) + len(test) == report["rows_after"]


def test_agent_uses_valid_llm_plan(storage, raw_frame):
    storage.put_bytes(RAW, "b.csv", to_raw_bytes(dirty(raw_frame)))
    llm = FakeLLM({"drop_duplicates": True, "missing": {"occupation": "drop_rows"},
                   "drop_invalid_rows": True, "clip_outliers": [], "reason": "few rows affected"})

    _, report = run_data_agent("b.csv", storage, llm=llm)

    assert report["plan_decided_by"] == "llm"
    assert report["plan"]["missing"]["occupation"] == "drop_rows"


def test_agent_falls_back_to_rules_on_invalid_llm_plan(storage, raw_frame):
    storage.put_bytes(RAW, "b.csv", to_raw_bytes(dirty(raw_frame)))
    llm = FakeLLM({"drop_duplicates": "maybe", "missing": {"occupation": "explode"}})

    _, report = run_data_agent("b.csv", storage, llm=llm)

    assert report["plan_decided_by"] == "rules"


def test_too_little_data_fails(storage, raw_frame):
    storage.put_bytes(RAW, "tiny.csv", to_raw_bytes(raw_frame.head(50)))

    with pytest.raises(DataQualityError, match="rows"):
        run_data_agent("tiny.csv", storage, llm=None)
