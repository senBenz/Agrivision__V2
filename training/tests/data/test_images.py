import hashlib
import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from agentops.agents.data.images import IMAGE_SIZE, Record, image_stats, load_for_model, split_groups


def _records(classes: int = 4, per_class: int = 200, group_size: int = 1) -> list[Record]:
    return [Record(c * per_class + i, "train", c, f"sha{c * per_class + i}", (c * per_class + i) // group_size, "jpg")
            for c in range(classes) for i in range(per_class)]


def _encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


SHARES = {"validation": 0.15, "test": 0.15, "train": 0.70}


def test_split_groups_three_parts_keep_class_shares():
    records = _records()
    parts = split_groups(records, SHARES, seed=42)
    for label in range(4):
        counts = Counter(parts[r.sha256] for r in records if r.label == label)
        assert counts == {"validation": 30, "test": 30, "train": 140}


def test_split_groups_keeps_groups_whole():
    records = _records(group_size=7)
    parts = split_groups(records, SHARES, seed=3)
    sides = {}
    for r in records:
        sides.setdefault(r.dhash, set()).add(parts[r.sha256])
    assert all(len(s) == 1 for s in sides.values())


def test_old_two_part_split_is_unchanged():
    """The 70/30 PlantVillage split must not move when the code moves (hash taken before the refactor)."""
    from scripts.split_plantvillage import split_by_group

    parts = split_by_group(_records(group_size=3), 0.3, 42)
    digest = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(parts.items())).encode()).hexdigest()
    assert digest == "374ac3c292968ce7b96e398613bebbf165ca68e6fdca83f5bd7c98dbf752f343"


@pytest.mark.parametrize("image,fmt", [
    (Image.new("RGB", (256, 256), (10, 200, 30)), "JPEG"),
    (Image.new("L", (256, 256), 128), "PNG"),
    (Image.new("RGBA", (256, 256), (255, 0, 0, 100)), "PNG"),
    (Image.new("RGB", (300, 120), (0, 0, 255)), "JPEG"),
])
def test_load_for_model_shape_and_range(image, fmt):
    array = load_for_model(_encode(image, fmt))
    assert array.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert array.dtype == np.float32
    assert array.min() >= 0 and array.max() <= 255


def test_image_stats_keys_and_dark_vs_bright():
    dark = image_stats(_encode(Image.new("RGB", (64, 64), (0, 0, 0)), "PNG"))
    bright = image_stats(_encode(Image.new("RGB", (64, 64), (255, 255, 255)), "PNG"))
    assert set(dark) == {"brightness", "contrast", "mean_r", "mean_g", "mean_b", "sharpness"}
    assert dark["brightness"] < bright["brightness"]
