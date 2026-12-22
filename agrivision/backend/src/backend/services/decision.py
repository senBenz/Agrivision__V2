"""Decision engine: plain rules on the model's predictions. No database, network or clock."""

import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from backend.services.classifier import Prediction
from backend.services.labels import CONFIG, label_for

CONFIG_FILE = CONFIG / "decision_rules.yaml"


@dataclass(frozen=True)
class Rules:
    min_confidence: float
    outbreak_photos: int
    outbreak_share: float
    severe: list[str]


@dataclass(frozen=True)
class PhotoResult:
    photo_id: uuid.UUID
    crop: str
    disease: str | None  # for an uncertain photo: only the likely disease
    confidence: float
    status: Literal["healthy", "diseased", "uncertain"]
    severe: bool


@dataclass(frozen=True)
class Alert:
    kind: Literal["severe", "outbreak"]
    crop: str
    disease: str
    photos: int
    share: float  # of that crop's sure photos


@dataclass(frozen=True)
class Decision:
    risk: Literal["high", "medium", "uncertain", "low"]
    photos: list[PhotoResult]
    alerts: list[Alert]
    high_risk_ids: list[uuid.UUID]


def load_rules(path: Path = CONFIG_FILE) -> Rules:
    rules = Rules(**yaml.safe_load(path.read_text()))
    for name in rules.severe:
        label_for(name)  # a typo here would silently disable an alert
    return rules


def judge(photo_id: uuid.UUID, prediction: Prediction, rules: Rules) -> PhotoResult:
    label = label_for(prediction.label)
    if prediction.confidence < rules.min_confidence:
        status = "uncertain"
    else:
        status = "diseased" if label.disease else "healthy"
    return PhotoResult(photo_id, label.crop, label.disease, prediction.confidence, status,
                       severe=prediction.label in rules.severe)


def decide(predictions: list[tuple[uuid.UUID, Prediction]], rules: Rules) -> Decision:
    photos = [judge(photo_id, prediction, rules) for photo_id, prediction in predictions]
    sure = Counter(p.crop for p in photos if p.status != "uncertain")
    found = Counter((p.crop, p.disease, p.severe) for p in photos if p.status == "diseased")

    alerts = []
    for (crop, disease, severe), count in found.most_common():
        share = count / sure[crop]
        if severe:
            alerts.append(Alert("severe", crop, disease, count, share))
        elif count >= rules.outbreak_photos and share >= rules.outbreak_share:
            alerts.append(Alert("outbreak", crop, disease, count, share))
    alerts.sort(key=lambda alert: alert.kind != "severe")  # stable: severe first, then most photos

    alerted = {(a.crop, a.disease) for a in alerts}
    uncertain = sum(p.status == "uncertain" for p in photos)
    if alerts:
        risk = "high"
    elif found:
        risk = "medium"
    elif uncertain > len(photos) / 2:
        risk = "uncertain"
    else:
        risk = "low"
    return Decision(risk, photos, alerts, [p.photo_id for p in photos
                                           if p.status == "diseased" and (p.crop, p.disease) in alerted])
