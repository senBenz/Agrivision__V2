"""Small photos built in memory."""

import io

from PIL import Image


def photo(width=256, height=256, kind="JPEG", color=(60, 140, 50), **save) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, kind, **save)
    return out.getvalue()


def phone_photo() -> bytes:
    """Many phones store a second picture (HDR, preview) in the JPEG: Pillow calls that format MPO."""
    out = io.BytesIO()
    Image.new("RGB", (300, 300), "green").save(out, "MPO", save_all=True,
                                                append_images=[Image.new("RGB", (300, 300), "gray")])
    return out.getvalue()


HEIC_HEADER = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 200
