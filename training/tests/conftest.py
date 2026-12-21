import colorsys
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agentops.agents.data.images import class_dir, write_archive
from agentops.shared.storage import LocalStorage


class FakeLLM:
    """Stands in for the Ollama client: returns canned answers, counts calls."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0
        self.seconds = 0.0
        self.prompts: list[str] = []

    @property
    def asked(self):
        return len(self.prompts)

    def ask_json(self, system, prompt):
        self.prompts.append(prompt)
        if not self.answers:
            return None
        self.calls += 1
        return self.answers.pop(0)


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path / "storage")


# ------------------------------------------------------------------ synthetic leaf images

def synthetic_image(label: int, seed: int, size: int = 72, classes: int = 3, mode: str = "RGB",
                    fmt: str = "JPEG") -> bytes:
    """One picture per (label, seed): the class decides the colour, the seed the noise, so a
    small CNN can learn the classes and no two pictures are the same."""
    red, green, blue = (int(255 * c) for c in colorsys.hsv_to_rgb(label / classes, 0.8, 0.8))
    rng = np.random.default_rng(seed * 1000 + label)
    pixels = np.clip(np.array([red, green, blue]) + rng.normal(0, 40, (size, size, 3)), 0, 255)
    image = Image.fromarray(pixels.astype(np.uint8)).convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def batch_files(classes: int = 3, per_class: int = 40, size: int = 72, seed: int = 0) -> list[tuple[str, bytes]]:
    return [(f"{class_dir(c, f'class {c}')}/img_{i}.jpg", synthetic_image(c, seed * 10_000 + i, size, classes))
            for c in range(classes) for i in range(per_class)]


def make_image_batch(tmp_path: Path, classes: int = 3, per_class: int = 40, size: int = 72, seed: int = 0,
                     extra: list[tuple[str, bytes]] = (), drop: int = 0) -> Path:
    """Tar of synthetic images in <NN_class>/<file> folders, like the PlantVillage pipeline batch.
    extra: more members (broken files, copies ...); drop: leave out the first `drop` images."""
    path = Path(tmp_path) / f"batch-{classes}-{per_class}-{size}-{seed}-{len(extra)}-{drop}.tar"
    write_archive(batch_files(classes, per_class, size, seed)[drop:] + list(extra), path)
    return path


@pytest.fixture
def image_batch(tmp_path):
    return make_image_batch(tmp_path)
