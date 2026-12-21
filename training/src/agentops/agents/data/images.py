"""Image helpers shared by the split script, the Data, Training and QA agents.

fingerprints  SHA-256 (exact copy) and a flip/rotation-invariant dHash (near copy)
split         per class, whole groups of near copies, any named parts
model input   the one resize used everywhere: RGB, bilinear, IMAGE_SIZE, float32 in [0, 255]
statistics    a few numbers per image, used by the QA drift check
"""

import hashlib
import io
import random
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = 224
# formats stored as they are; anything else readable is stored as PNG (image_dataset_from_directory
# silently skips files it does not know). MPO: many phone JPEGs open as MPO.
EXTENSIONS = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png"}
MAX_PIXELS = 40_000_000  # above this a photo is refused: decoding it could exhaust memory


class ImageTooLarge(ValueError):
    pass


def check_size(image: Image.Image) -> None:
    """Before decoding: the header gives the size, so a 100 MP photo is refused without loading it."""
    if image.width * image.height > MAX_PIXELS:
        raise ImageTooLarge(f"{image.width}x{image.height} is over {MAX_PIXELS // 1_000_000} MP")


def to_png(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()

_TRANSFORMS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
               Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
               Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)


@dataclass(frozen=True)
class Record:
    index: int          # position in its source (split row, or archive member)
    source: str         # where it comes from ("train", "test", an archive name ...)
    label: int
    sha256: str
    dhash: int | None   # None: the file could not be read as an image
    ext: str | None


# ------------------------------------------------------------------ fingerprints

def _dhash(gray: Image.Image) -> int:
    """64-bit difference hash: is each pixel brighter than its right neighbour (9x8 thumbnail)."""
    pixels = list(gray.resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return bits


def canonical_dhash(image: Image.Image) -> int:
    """Smallest dHash over the 8 flips and rotations: equal for a picture and its flipped copy."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    return min(_dhash(gray if t is None else gray.transpose(t)) for t in _TRANSFORMS)


def fingerprint(data: bytes) -> tuple[str, int | None, str | None]:
    """(sha256, canonical dHash, file extension); dHash and extension are None if unreadable."""
    sha = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return sha, canonical_dhash(image), EXTENSIONS.get(image.format, "img")
    except (UnidentifiedImageError, OSError):
        return sha, None, None


def class_dir(label: int, name: str) -> str:
    """'07_Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot': label first, so folders sort in
    label order (image_dataset_from_directory numbers classes alphabetically)."""
    safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", name)).strip("_")
    return f"{label:02d}_{safe}"


# ------------------------------------------------------------------ split

def split_groups(records: list[Record], shares: dict[str, float], seed: int) -> dict[str, str]:
    """sha256 -> part name. Images with the same dHash (near copies) form a group that goes
    entirely to one part. Per class, groups are shuffled once and the parts are filled in the
    order of `shares`; the last part takes the remainder."""
    if abs(sum(shares.values()) - 1) > 1e-9:
        raise ValueError(f"shares must sum to 1, got {sum(shares.values())}")
    groups: dict[int, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.dhash].append(record)

    by_class: dict[int, list[int]] = defaultdict(list)
    for key, members in groups.items():
        label = Counter(r.label for r in members).most_common(1)[0][0]  # mixed groups are rare
        by_class[label].append(key)

    names = list(shares)
    rng = random.Random(seed)
    parts: dict[str, str] = {}
    for label in sorted(by_class):
        keys = sorted(by_class[label])  # sorted first: the result must not depend on input order
        rng.shuffle(keys)
        total = sum(len(groups[key]) for key in keys)
        targets = [round(shares[name] * total) for name in names[:-1]]
        current, filled = 0, 0
        for key in keys:
            while current < len(targets) and filled >= targets[current]:
                current, filled = current + 1, 0
            side = names[current]
            filled += len(groups[key])
            for record in groups[key]:
                parts[record.sha256] = side
    return parts


# ------------------------------------------------------------------ archives
# A batch or a dataset split travels as one uncompressed tar of <class folder>/<file> members.

def _member_path(name: str) -> tuple[str, str] | None:
    """(class folder, file name) for a well-formed member name, None for anything else."""
    parts = name.split("/")
    if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
        return None
    return parts[0], parts[1]


class ArchiveWriter:
    """Adds members to a tar one at a time: `with ArchiveWriter(path) as archive: archive.add(name, data)`."""

    def __init__(self, path: Path):
        self._tar = tarfile.open(path, "w")

    def add(self, name: str, data: bytes) -> None:
        if _member_path(name) is None:
            raise ValueError(f"archive member must be <class folder>/<file>: {name!r}")
        info = tarfile.TarInfo(name)
        info.size = len(data)
        self._tar.addfile(info, io.BytesIO(data))

    def __enter__(self) -> "ArchiveWriter":
        return self

    def __exit__(self, *exc) -> None:
        self._tar.close()


def write_archive(files: Iterable[tuple[str, bytes]], path: Path) -> None:
    """files: (member name "<class folder>/<file>", data)."""
    with ArchiveWriter(path) as archive:
        for name, data in files:
            archive.add(name, data)


def read_archive(path: Path) -> Iterator[tuple[str, str, bytes]]:
    """Yield (class folder, file name, data); directories and malformed or escaping names are skipped."""
    with tarfile.open(path, "r") as tar:
        for member in tar:
            parts = _member_path(member.name) if member.isfile() else None
            if parts is None:
                continue
            yield parts[0], parts[1], tar.extractfile(member).read()


def read_archive_names(path: Path) -> Iterator[tuple[str, str]]:
    """Like read_archive, without reading the data: (class folder, file name), same order and filter."""
    with tarfile.open(path, "r") as tar:
        for member in tar:
            parts = _member_path(member.name) if member.isfile() else None
            if parts is not None:
                yield parts


def extract_archive(path: Path, dest: Path) -> list[str]:
    """Write the archive's images under dest/<class folder>/; return the sorted class folders."""
    dest = Path(dest)
    classes = set()
    for folder, name, data in read_archive(path):
        (dest / folder).mkdir(parents=True, exist_ok=True)
        (dest / folder / name).write_bytes(data)
        classes.add(folder)
    return sorted(classes)


# ------------------------------------------------------------------ model input and statistics

def load_for_model(data: bytes, size: int = IMAGE_SIZE) -> np.ndarray:
    """Decode any image to the model's input: RGB, bilinear resize to size x size, float32 [0, 255]."""
    import tensorflow as tf  # heavy: only imported by the code that feeds the model

    with Image.open(io.BytesIO(data)) as image:
        check_size(image)
        pixels = np.asarray(image.convert("RGB"))  # uint8: no full-size float copy of a big photo
    resized = tf.image.resize(pixels, (size, size), method="bilinear").numpy()
    return np.clip(resized, 0, 255).astype(np.float32)


_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def image_stats(data: bytes) -> dict[str, float]:
    """Brightness, contrast, mean colour and sharpness: what a change of camera or light moves."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    laplacian = sum(_LAPLACIAN[i, j] * gray[i:i + 62, j:j + 62] for i in range(3) for j in range(3))
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "mean_r": float(rgb[..., 0].mean()),
        "mean_g": float(rgb[..., 1].mean()),
        "mean_b": float(rgb[..., 2].mean()),
        "sharpness": float(laplacian.var()),
    }
