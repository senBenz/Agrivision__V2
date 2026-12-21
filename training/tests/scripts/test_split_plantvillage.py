import io
import random
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from scripts.split_plantvillage import (
    PIPELINE, PLATFORM, Record, canonical_dhash, class_dir, dedupe, fingerprint, split_by_group,
)


def _leaf(seed: int) -> Image.Image:
    """A random 64x64 colour image: different seeds give unrelated pictures."""
    pixels = np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _record(index: int, label: int, sha: str | None = None, dhash: int | None = None) -> Record:
    return Record(index=index, source="train", label=label, sha256=sha or f"sha{index}",
                  dhash=index if dhash is None else dhash, ext="jpg")


# ------------------------------------------------------------------ fingerprints

@pytest.mark.parametrize("transform", [
    Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
])
def test_flipped_or_rotated_copy_has_the_same_fingerprint(transform):
    leaf = _leaf(1)
    assert canonical_dhash(leaf.transpose(transform)) == canonical_dhash(leaf)


def test_re_encoded_copy_has_the_same_fingerprint():
    leaf = _leaf(2)
    assert canonical_dhash(Image.open(io.BytesIO(_jpeg(leaf)))) == canonical_dhash(leaf)


def test_different_pictures_have_different_fingerprints():
    assert len({canonical_dhash(_leaf(seed)) for seed in range(50)}) == 50


def test_fingerprint_reads_the_bytes():
    data = _jpeg(_leaf(3))
    sha, dhash, ext = fingerprint(data)
    assert len(sha) == 64 and isinstance(dhash, int) and ext == "jpg"


def test_unreadable_bytes_give_no_fingerprint():
    sha, dhash, ext = fingerprint(b"not an image")
    assert len(sha) == 64 and dhash is None and ext is None


# ------------------------------------------------------------------ duplicates

def test_exact_duplicates_with_the_same_label_keep_one_copy():
    kept, report = dedupe([_record(0, 5, sha="a"), _record(1, 5, sha="a"), _record(2, 5, sha="b")])
    assert [r.index for r in kept] == [0, 2]
    assert report["exact_duplicates_dropped"] == 1


def test_exact_duplicates_with_different_labels_are_all_dropped():
    kept, report = dedupe([_record(0, 1, sha="a"), _record(1, 2, sha="a"), _record(2, 1, sha="b")])
    assert [r.index for r in kept] == [2]
    assert report["label_conflicts_dropped"] == 2


def test_unreadable_images_are_dropped():
    broken = Record(index=0, source="test", label=1, sha256="x", dhash=None, ext=None)
    kept, report = dedupe([broken, _record(1, 1)])
    assert [r.index for r in kept] == [1]
    assert report["unreadable_dropped"] == 1


# ------------------------------------------------------------------ the 70/30 split

def _dataset(classes: int = 4, per_class: int = 200) -> list[Record]:
    return [_record(c * per_class + i, c) for c in range(classes) for i in range(per_class)]


def test_each_class_sends_30_percent_to_the_platform():
    records = _dataset()
    parts = split_by_group(records, platform_share=0.3, seed=42)
    for label in range(4):
        shas = [r.sha256 for r in records if r.label == label]
        platform = sum(parts[sha] == PLATFORM for sha in shas)
        assert platform == 60  # 30% of 200


def test_near_copies_stay_on_the_same_side():
    records = _dataset()
    # every 10 images of a class share one fingerprint: 10 copies of the same leaf
    records = [Record(r.index, r.source, r.label, r.sha256, r.index // 10, r.ext) for r in records]
    parts = split_by_group(records, platform_share=0.3, seed=7)
    sides_per_group = {}
    for r in records:
        sides_per_group.setdefault(r.dhash, set()).add(parts[r.sha256])
    assert all(len(sides) == 1 for sides in sides_per_group.values())


def test_the_same_seed_gives_the_same_split():
    records = _dataset()
    shuffled = random.Random(0).sample(records, len(records))  # input order must not matter
    assert split_by_group(records, 0.3, seed=42) == split_by_group(shuffled, 0.3, seed=42)
    assert split_by_group(records, 0.3, seed=42) != split_by_group(records, 0.3, seed=43)


def test_every_image_gets_exactly_one_side():
    records = _dataset()
    parts = split_by_group(records, 0.3, seed=42)
    assert set(parts) == {r.sha256 for r in records}
    assert set(Counter(parts.values())) == {PIPELINE, PLATFORM}


# ------------------------------------------------------------------ folders

def test_class_folders_sort_in_label_order_and_are_safe_names():
    names = ["Apple___Apple_scab", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Pepper,_bell___healthy"]
    folders = [class_dir(label, name) for label, name in enumerate(names)]
    assert folders == sorted(folders)
    assert folders[1] == "01_Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot"
    assert all(c.isalnum() or c == "_" for folder in folders for c in folder)
