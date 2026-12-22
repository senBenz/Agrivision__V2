"""Model labels in words a farmer reads (config/labels.yaml)."""

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

CONFIG = Path(os.environ.get("CONFIG_DIR", Path(__file__).resolve().parents[3] / "config"))


@dataclass(frozen=True)
class Label:
    crop: str
    disease: str | None  # None: healthy


@cache
def _labels() -> dict[str, Label]:
    return {name: Label(**fields) for name, fields in yaml.safe_load((CONFIG / "labels.yaml").read_text()).items()}


def label_for(model_label: str) -> Label:
    return _labels()[model_label]


def all_diseases() -> set[str]:
    return {label.disease for label in _labels().values() if label.disease}
