"""Data agent: raw batch in MinIO -> quality report -> cleaning -> versioned dataset.

Tools: read `raw`, write `datasets`. Nothing else.
"""

import hashlib
import json
from datetime import UTC, datetime

from loguru import logger as log
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from agentops.agents.data.cleaning import CleaningPlan, apply_plan, rule_based_plan
from agentops.agents.data.profile import check_usable, load_raw, profile
from agentops.agents.data.schema import SENSITIVE, TARGET
from agentops.shared.contracts import DatasetRef
from agentops.shared.storage import DATASETS, RAW

DATASET_NAME = "adult"
SYSTEM_PROMPT = """You are the Data agent of an MLOps pipeline. You choose how to clean a tabular
dataset (Adult Income: predict income >50K). Answer ONLY with a JSON object:
{"drop_duplicates": bool,
 "missing": {"<column>": "median" | "mode" | "unknown" | "drop_rows"},
 "drop_invalid_rows": bool,
 "clip_outliers": ["<numeric column>", ...],
 "reason": "<one sentence>"}
Prefer keeping rows when few values are missing; drop rows only when the column is the target
or the missing share is tiny. Never clip capital-gain (99999 is a known census placeholder)."""


def _plan(report: dict, llm) -> tuple[CleaningPlan, str]:
    if llm is not None:
        answer = llm.ask_json(SYSTEM_PROMPT, "Data quality profile:\n" + json.dumps(report, indent=2))
        if answer is not None:
            try:
                return CleaningPlan.model_validate(answer), "llm"
            except ValidationError as error:
                log.warning(f"Data agent: LLM plan rejected ({error.error_count()} errors), using rules")
    return rule_based_plan(report), "rules"


def run_data_agent(raw_key: str, storage, llm=None, author: str = "") -> tuple[DatasetRef, dict]:
    frame = load_raw(storage.get_bytes(RAW, raw_key))
    before = profile(frame)

    plan, decided_by = _plan(before, llm)
    clean, actions = apply_plan(frame, plan)
    check_usable(clean)
    after = profile(clean)

    content = clean.to_csv(index=False).encode()
    sha256 = hashlib.sha256(content).hexdigest()
    version = sha256[:12]
    prefix = f"{DATASET_NAME}/{version}"

    train, test = train_test_split(clean, test_size=0.2, random_state=42, stratify=clean[TARGET])
    storage.put_frame(DATASETS, f"{prefix}/train.csv", train)
    storage.put_frame(DATASETS, f"{prefix}/test.csv", test)

    report = {
        "source": f"{RAW}/{raw_key}",
        "sha256": sha256,
        "version": version,
        "rows_before": before["rows"],
        "rows_after": len(clean),
        "train_rows": len(train),
        "test_rows": len(test),
        "profile_before": before,
        "profile_after": after,
        "plan": plan.model_dump(),
        "plan_decided_by": decided_by,
        "actions": actions,
        "author": author,
        "created_at": datetime.now(UTC).isoformat(),
    }
    storage.put_json(DATASETS, f"{prefix}/manifest.json", report)

    ref = DatasetRef(bucket=DATASETS, key=f"{prefix}/test.csv", reference_key=f"{prefix}/train.csv",
                     target_column=TARGET, sensitive_columns=SENSITIVE, version=version)
    return ref, report
