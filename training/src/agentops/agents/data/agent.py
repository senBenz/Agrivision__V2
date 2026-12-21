"""Data agent: raw image batch in MinIO -> quality report -> cleaning -> versioned splits.

Tools: read `raw`, write `datasets`. Nothing else.

    datasets/plantvillage/<version>/train.tar, validation.tar, test.tar   images per split
    datasets/plantvillage/<version>/index.csv     sha256, label, class_folder, split
    datasets/plantvillage/<version>/classes.json  class folders, in label order
    datasets/plantvillage/<version>/manifest.json the report below
"""

import csv
import hashlib
import io
import json
import tempfile
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger as log
from pydantic import ValidationError

from agentops.agents.data.cleaning import CleaningPlan, apply_plan, rule_based_plan
from agentops.agents.data.images import ArchiveWriter, read_archive, split_groups, to_png
from agentops.agents.data.profile import check_usable, profile_batch, read_platform_fingerprints
from agentops.agents.data.schema import DATASET_NAME, PLATFORM_FINGERPRINTS_KEY, SEED, SPLITS, TARGET
from agentops.shared.contracts import DatasetRef
from agentops.shared.storage import DATASETS, RAW, ObjectNotFound

SYSTEM_PROMPT = """You are the Data agent of an MLOps pipeline. You choose how to clean a batch of
crop leaf photos (PlantVillage, one folder per disease) before training an image classifier.
Unreadable files, exact copies and images reserved for the platform are always removed.
Answer ONLY with a JSON object:
{"drop_near_duplicates": bool, "min_side": <int 32..256>, "reason": "<one sentence>"}
Near duplicates are flipped/rotated copies of the same leaf: keeping them is fine (the split keeps
them together); drop them only if they are a large share of the batch."""


def _plan(report: dict, llm) -> tuple[CleaningPlan, str]:
    if llm is not None:
        answer = llm.ask_json(SYSTEM_PROMPT, "Batch quality profile:\n" + json.dumps(report, indent=2))
        if answer is not None:
            try:
                return CleaningPlan.model_validate(answer), "llm"
            except ValidationError as error:
                log.warning(f"Data agent: LLM plan rejected ({error.error_count()} errors), using rules")
    return rule_based_plan(report), "rules"


def _platform(storage) -> tuple[set[str], bool]:
    try:
        return read_platform_fingerprints(storage.get_bytes(RAW, PLATFORM_FINGERPRINTS_KEY).decode()), True
    except ObjectNotFound:
        return set(), False


def run_data_agent(raw_key: str, storage, llm=None, author: str = "") -> tuple[DatasetRef, dict]:
    with tempfile.TemporaryDirectory(prefix="agentops-data-") as tmp:
        tmp = Path(tmp)
        batch = tmp / "batch.tar"
        storage.download_file(RAW, raw_key, batch)
        platform, platform_checked = _platform(storage)

        infos, before = profile_batch(batch, platform)
        check_usable(before["classes"])
        plan, decided_by = _plan(before, llm)
        kept, actions = apply_plan(infos, before, plan)
        per_class = {folder: 0 for folder in before["classes"]} | dict(Counter(r.source for r in kept))
        check_usable(per_class)

        classes = sorted(per_class)
        parts = split_groups(kept, SPLITS, SEED)
        version = hashlib.sha256("".join(sorted(f"{r.sha256} {r.source}\n" for r in kept)).encode()).hexdigest()[:12]
        prefix = f"{DATASET_NAME}/{version}"

        by_index = {r.index: r for r in kept}
        convert = {info.record.index for info in infos if info.convert}
        with ExitStack() as stack:
            writers = {split: stack.enter_context(ArchiveWriter(tmp / f"{split}.tar")) for split in SPLITS}
            for index, (folder, _, data) in enumerate(read_archive(batch)):
                record = by_index.get(index)
                if record is not None:
                    data = to_png(data) if index in convert else data
                    writers[parts[record.sha256]].add(f"{folder}/{record.sha256[:16]}.{record.ext}", data)

        index_csv = io.StringIO()
        writer = csv.writer(index_csv)
        writer.writerow(["sha256", "label", "class_folder", "split"])
        for record in kept:
            writer.writerow([record.sha256, classes.index(record.source), record.source, parts[record.sha256]])

        split_counts = {split: dict(sorted(Counter(r.source for r in kept if parts[r.sha256] == split).items()))
                        for split in SPLITS}
        report = {
            "source": f"{RAW}/{raw_key}",
            "version": version,
            "images_before": before["images"],
            "images_after": len(kept),
            "classes": classes,
            "split_rows": {split: sum(counts.values()) for split, counts in split_counts.items()},
            "split_per_class": split_counts,
            "platform_check": "fingerprints checked" if platform_checked else
                              f"no {RAW}/{PLATFORM_FINGERPRINTS_KEY}: leaks not checked",
            "profile_before": before,
            "plan": plan.model_dump(),
            "plan_decided_by": decided_by,
            "actions": actions,
            "author": author,
            "created_at": datetime.now(UTC).isoformat(),
        }
        # archives first, manifest last: a dataset version only "exists" once its manifest is written
        for split in SPLITS:
            storage.upload_file(DATASETS, f"{prefix}/{split}.tar", tmp / f"{split}.tar")
        storage.put_bytes(DATASETS, f"{prefix}/index.csv", index_csv.getvalue().encode())
        storage.put_json(DATASETS, f"{prefix}/classes.json", classes)
        storage.put_json(DATASETS, f"{prefix}/manifest.json", report)

    ref = DatasetRef(bucket=DATASETS, key=f"{prefix}/test.tar", reference_key=f"{prefix}/train.tar",
                     validation_key=f"{prefix}/validation.tar", target_column=TARGET, sensitive_columns=[],
                     version=version)
    return ref, report
