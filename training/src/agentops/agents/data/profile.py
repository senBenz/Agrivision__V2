"""Read an image batch (tar of <class folder>/<file>) and measure its quality problems."""

import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from agentops.agents.data.images import (
    EXTENSIONS, ImageTooLarge, Record, canonical_dhash, check_size, read_archive, read_archive_names,
)
from agentops.agents.data.schema import MIN_IMAGES_PER_CLASS, MIN_SIDE


class DataQualityError(Exception):
    """The batch cannot be used at all: the pipeline stops."""


@dataclass(frozen=True)
class ImageInfo:
    record: Record             # index = member order, source = class folder
    width: int | None
    height: int | None
    mode: str | None
    leaked: bool               # also in the platform set: must never be trained on
    convert: bool = False      # readable but not JPEG/PNG: stored as PNG

    @property
    def readable(self) -> bool:
        return self.record.dhash is not None


def _inspect(index: int, folder: str, label: int, data: bytes, platform: set[str]) -> ImageInfo:
    sha = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            check_size(image)
            image.load()
            dhash, ext = canonical_dhash(image), EXTENSIONS.get(image.format, "png")
            width, height, mode = image.width, image.height, image.mode
            convert = image.format not in EXTENSIONS
    except (UnidentifiedImageError, OSError, ImageTooLarge, Image.DecompressionBombError):
        dhash = ext = width = height = mode = None
        convert = False
    leaked = sha in platform or (dhash is not None and f"{dhash:016x}" in platform)
    record = Record(index=index, source=folder, label=label, sha256=sha, dhash=dhash, ext=ext)
    return ImageInfo(record, width, height, mode, leaked, convert)


def read_platform_fingerprints(text: str) -> set[str]:
    """Lines "<sha256> <dhash hex>" -> one set holding both kinds of fingerprint."""
    return {token for line in text.splitlines() for token in line.split()}


def profile_batch(path: Path, platform: set[str]) -> tuple[list[ImageInfo], dict]:
    folders = sorted({folder for folder, _ in read_archive_names(path)})
    labels = {folder: label for label, folder in enumerate(folders)}
    # streamed: only the per-image facts are kept, not the images (a batch is ~640 MB)
    infos = [_inspect(i, folder, labels[folder], data, platform)
             for i, (folder, _, data) in enumerate(read_archive(path))]

    readable = [info for info in infos if info.readable]
    sha_counts = Counter(info.record.sha256 for info in readable)
    group_sizes = Counter(info.record.dhash for info in readable)
    report = {
        "images": len(infos),
        # every folder of the archive, 0 when none of its images is readable: a class must never vanish
        "classes": {folder: 0 for folder in folders} | dict(Counter(info.record.source for info in readable)),
        "converted_to_png": sum(info.convert for info in readable),
        "unreadable": len(infos) - len(readable),
        "too_small": sum(min(info.width, info.height) < MIN_SIDE for info in readable),
        "not_rgb": sum(info.mode != "RGB" for info in readable),
        "exact_duplicates": sum(count - 1 for count in sha_counts.values()),
        "near_duplicate_groups": sum(size > 1 for size in group_sizes.values()),
        "platform_leaks": sum(info.leaked for info in infos),
        "min_side": min((min(i.width, i.height) for i in readable), default=0),
        "max_side": max((max(i.width, i.height) for i in readable), default=0),
    }
    return infos, report


def check_usable(per_class: dict[str, int]) -> None:
    if not per_class or sum(per_class.values()) == 0:
        raise DataQualityError("batch has no readable images")
    small = {folder: count for folder, count in per_class.items() if count < MIN_IMAGES_PER_CLASS}
    if small:
        listed = ", ".join(f"{folder} ({count})" for folder, count in small.items())
        raise DataQualityError(f"classes with fewer than {MIN_IMAGES_PER_CLASS} usable images: {listed}")
    if len(per_class) < 2:
        raise DataQualityError("a classifier needs at least 2 classes")
