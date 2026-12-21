"""Split PlantVillage into the pipeline batch (70%) and the platform set (30%).

Source: Hugging Face `GVJahnavi/PlantVillage_dataset`, pinned to one revision: 38 classes of
colour leaf images, published as train (43,503) + test (10,878). Both splits are combined, then:

1. fingerprint   SHA-256 of the file (exact copy) and a dHash that is the same for a flipped,
                 rotated or re-encoded copy of the same picture (near copy)
2. de-duplicate  unreadable files are dropped; exact copies keep one file, or are all dropped
                 when their labels disagree (we cannot tell which label is right)
3. split         per class, 30% of the images go to the platform. Near copies form a group
                 and a group always goes to one side, so the same leaf is never on both sides
4. write         ~/datasets/plantvillage/ (AGENTOPS_DATA_DIR; outside iCloud-synced folders)
                   pipeline/<NN_class>/<sha>.jpg    the one batch the Data agent receives
                   platform/<NN_class>/<sha>.jpg    images the crop system sends, never trained on
                   manifest.csv                     every image: source, label, fingerprints, side
                   platform_fingerprints.txt        what the Data agent must refuse to train on
                   classes.json, split_report.json  label names, counts and settings

Same seed and revision -> same split. Run:
    uv run --group data python scripts/split_plantvillage.py [--out DIR] [--limit N]
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

from agentops.agents.data.images import (  # noqa: F401  (re-exported for the script's tests)
    Record, canonical_dhash, class_dir, fingerprint, split_groups,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "GVJahnavi/PlantVillage_dataset"
REVISION = "b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc"
SOURCE_SPLITS = ("train", "test")
PLATFORM_SHARE = 0.30
SEED = 42
PIPELINE, PLATFORM = "pipeline", "platform"


def _fingerprint_row(task: tuple[str, int, int, bytes]) -> Record:
    source, index, label, data = task
    sha, dhash, ext = fingerprint(data)
    return Record(index=index, source=source, label=label, sha256=sha, dhash=dhash, ext=ext)


# ------------------------------------------------------------------ de-duplication

def dedupe(records: list[Record]) -> tuple[list[Record], dict]:
    readable = [r for r in records if r.dhash is not None]
    by_sha: dict[str, list[Record]] = defaultdict(list)
    for record in readable:
        by_sha[record.sha256].append(record)

    kept, duplicates, conflicts = [], 0, 0
    for copies in by_sha.values():
        if len({r.label for r in copies}) > 1:
            conflicts += len(copies)
            continue
        kept.append(copies[0])
        duplicates += len(copies) - 1
    kept.sort(key=lambda r: (r.source, r.index))
    report = {
        "unreadable_dropped": len(records) - len(readable),
        "exact_duplicates_dropped": duplicates,
        "label_conflicts_dropped": conflicts,
    }
    return kept, report


# ------------------------------------------------------------------ the 70/30 split

def split_by_group(records: list[Record], platform_share: float = PLATFORM_SHARE,
                   seed: int = SEED) -> dict[str, str]:
    """sha256 -> PIPELINE or PLATFORM: `platform_share` of each class, near copies kept together."""
    return split_groups(records, {PLATFORM: platform_share, PIPELINE: 1 - platform_share}, seed)


# ------------------------------------------------------------------ the run

def _load(limit: int | None):
    from datasets import Image as ImageFeature, load_dataset  # only this script needs it

    dataset = load_dataset(DATASET_ID, revision=REVISION)
    splits = {}
    for name in SOURCE_SPLITS:
        split = dataset[name].cast_column("image", ImageFeature(decode=False))  # keep original bytes
        splits[name] = split.select(range(min(limit, len(split)))) if limit else split
    return splits, dataset[SOURCE_SPLITS[0]].features["label"].names


def _tasks(splits):
    for source, split in splits.items():
        for index, row in enumerate(split):
            yield source, index, row["label"], row["image"]["bytes"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from agentops.shared.settings import get_settings

    parser.add_argument("--out", type=Path, default=get_settings().data_dir,
                        help="default: AGENTOPS_DATA_DIR (~/datasets/plantvillage)")
    parser.add_argument("--limit", type=int, help="only the first N rows of each split (quick try)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args(argv)

    out: Path = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty: remove it or pass another --out", file=sys.stderr)
        return 1

    splits, names = _load(args.limit)
    total = sum(len(split) for split in splits.values())
    print(f"fingerprinting {total} images with {args.workers} processes ...")
    with Pool(args.workers) as pool:
        records = list(pool.imap(_fingerprint_row, _tasks(splits), chunksize=64))

    kept, dedupe_report = dedupe(records)
    parts = split_by_group(kept, PLATFORM_SHARE, args.seed)

    print(f"writing {len(kept)} images to {out} ...")
    wanted = {(r.source, r.index): r for r in kept}
    for source, index, _label, data in _tasks(splits):
        record = wanted.get((source, index))
        if record is None:
            continue
        folder = out / parts[record.sha256] / class_dir(record.label, names[record.label])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{record.sha256[:16]}.{record.ext}").write_bytes(data)

    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*asdict(kept[0]), "class_name", "part"])
        writer.writeheader()
        for record in kept:
            writer.writerow({**asdict(record), "dhash": f"{record.dhash:016x}",
                             "class_name": names[record.label], "part": parts[record.sha256]})

    platform = [r for r in kept if parts[r.sha256] == PLATFORM]
    (out / "platform_fingerprints.txt").write_text(
        "".join(f"{r.sha256} {r.dhash:016x}\n" for r in sorted(platform, key=lambda r: r.sha256)))
    (out / "classes.json").write_text(json.dumps(
        {label: {"name": name, "folder": class_dir(label, name)} for label, name in enumerate(names)}, indent=2))

    per_class = {names[label]: {PIPELINE: 0, PLATFORM: 0} for label in range(len(names))}
    for record in kept:
        per_class[names[record.label]][parts[record.sha256]] += 1
    counts = Counter(parts.values())
    report = {
        "dataset": DATASET_ID, "revision": REVISION, "source_rows": total, "limit": args.limit,
        "seed": args.seed, "platform_share": PLATFORM_SHARE, **dedupe_report,
        "images_kept": len(kept), "near_copy_groups": len({r.dhash for r in kept}),
        PIPELINE: counts[PIPELINE], PLATFORM: counts[PLATFORM], "per_class": per_class,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out / "split_report.json").write_text(json.dumps(report, indent=2))

    print(f"{total} source images -> {len(kept)} kept ({dedupe_report['exact_duplicates_dropped']} exact copies, "
          f"{dedupe_report['label_conflicts_dropped']} label conflicts, {dedupe_report['unreadable_dropped']} unreadable dropped)")
    print(f"{len(kept) - report['near_copy_groups']} near copies grouped with their original")
    print(f"pipeline: {counts[PIPELINE]}   platform: {counts[PLATFORM]}   -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
