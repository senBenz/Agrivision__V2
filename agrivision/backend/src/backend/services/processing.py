"""Prepare photos for the model. Resizing and normalising happen inside the model service."""

import io
import uuid
from collections.abc import Iterable, Iterator

from PIL import Image, ImageOps

ORIENTATION = 0x0112
KEPT_SIDE = 1024

Item = tuple[uuid.UUID, bytes]


def _jpeg(image: Image.Image, quality: int) -> bytes:
    """Without metadata: no location, no phone details."""
    clean = image.convert("RGB")
    clean.info.clear()
    out = io.BytesIO()
    clean.save(out, "JPEG", quality=quality)
    return out.getvalue()


def upright(data: bytes) -> bytes:
    """Phones store a sideways photo plus a "turn me" note, which the model ignores."""
    with Image.open(io.BytesIO(data)) as image:
        if image.getexif().get(ORIENTATION, 1) == 1:
            return data
        return _jpeg(ImageOps.exif_transpose(image), quality=95)


def kept_copy(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((KEPT_SIDE, KEPT_SIDE))
        return _jpeg(image, quality=85)


def batches(items: Iterable[Item], max_count: int = 16, max_bytes: int = 20_000_000) -> Iterator[list[Item]]:
    group: list[Item] = []
    size = 0
    for item in items:
        if group and (len(group) == max_count or size + len(item[1]) > max_bytes):
            yield group
            group, size = [], 0
        group.append(item)
        size += len(item[1])
    if group:
        yield group
