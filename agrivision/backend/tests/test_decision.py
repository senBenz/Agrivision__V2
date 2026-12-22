import uuid

import pytest

from backend.services.classifier import Prediction
from backend.services.decision import CONFIG_FILE, decide, load_rules
from backend.services.labels import label_for

HEALTHY, LATE_BLIGHT, LEAF_MOLD = "37_Tomato_healthy", "30_Tomato_Late_blight", "31_Tomato_Leaf_Mold"
CORN_HEALTHY = "10_Corn_maize_healthy"
RULES = load_rules(CONFIG_FILE)


def p(label: str, confidence: float, n: int) -> list[tuple[uuid.UUID, Prediction]]:
    return [(uuid.uuid4(), Prediction(label, confidence, [])) for _ in range(n)]


def test_rules_file_holds_the_agreed_values():
    assert (RULES.min_confidence, RULES.outbreak_photos, RULES.outbreak_share) == (0.80, 3, 0.20)
    assert {(label_for(x).crop, label_for(x).disease) for x in RULES.severe} == {
        ("Potato", "Late blight"), ("Tomato", "Late blight"), ("Orange", "Citrus greening"),
        ("Tomato", "Yellow leaf curl virus"), ("Tomato", "Mosaic virus")}


@pytest.mark.parametrize("photos,risk", [
    (p(HEALTHY, .95, 50), "low"),
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .97, 1), "high"),   # severe: one photo is enough
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .80, 1), "high"),   # exactly at the limit
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .79, 1), "low"),    # uncertain, not an alert
    (p(HEALTHY, .95, 12) + p(LEAF_MOLD, .9, 3), "high"),      # 3 of 15 = 20%
    (p(HEALTHY, .95, 13) + p(LEAF_MOLD, .9, 3), "medium"),    # 18.75%
    (p(HEALTHY, .95, 2) + p(LEAF_MOLD, .9, 2), "medium"),     # 50% but only 2 photos
    (p(CORN_HEALTHY, .95, 90) + p(LEAF_MOLD, .9, 3), "high"), # share is per crop: 3 of 3 tomatoes
    (p(HEALTHY, .5, 6) + p(HEALTHY, .95, 4), "uncertain"),    # more than half
    (p(HEALTHY, .5, 5) + p(HEALTHY, .95, 5), "low"),          # exactly half
    (p(HEALTHY, .5, 8) + p(LEAF_MOLD, .9, 1), "medium"),      # diseased wins over uncertain
])
def test_risk(photos, risk):
    assert decide(photos, RULES).risk == risk


def test_outbreak_share_ignores_uncertain_photos():
    # 3 of 15 sure tomato photos is 20%; counting the 10 unsure ones it would be 12%
    photos = p(HEALTHY, .95, 12) + p(LEAF_MOLD, .9, 3) + p(HEALTHY, .5, 10)
    [alert] = decide(photos, RULES).alerts
    assert (alert.kind, alert.crop, alert.disease, alert.photos, alert.share) == ("outbreak", "Tomato", "Leaf mold", 3, 0.2)


def test_high_risk_ids_are_only_the_photos_behind_an_alert():
    severe, mold, unsure = p(LATE_BLIGHT, .97, 1), p(LEAF_MOLD, .9, 2), p(LATE_BLIGHT, .6, 1)
    decision = decide(p(HEALTHY, .95, 20) + severe + mold + unsure, RULES)
    assert decision.high_risk_ids == [severe[0][0]]


def test_one_alert_per_disease():
    # many late blight photos are both severe and an outbreak: say it once
    decision = decide(p(LATE_BLIGHT, .97, 5) + p(LEAF_MOLD, .9, 5), RULES)
    assert [(a.kind, a.disease) for a in decision.alerts] == [("severe", "Late blight"), ("outbreak", "Leaf mold")]
    assert len(decision.high_risk_ids) == 10


def test_photo_results():
    healthy, sick, unsure = decide(p(HEALTHY, .95, 1) + p(LEAF_MOLD, .9, 1) + p(LATE_BLIGHT, .7, 1), RULES).photos
    assert (healthy.status, healthy.disease, healthy.severe) == ("healthy", None, False)
    assert (sick.status, sick.crop, sick.disease, sick.severe) == ("diseased", "Tomato", "Leaf mold", False)
    assert (unsure.status, unsure.disease, unsure.severe) == ("uncertain", "Late blight", True)
