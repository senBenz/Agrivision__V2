from test_decision import HEALTHY, LATE_BLIGHT, LEAF_MOLD, RULES, p

from backend.services.decision import decide
from backend.services.summary import build_summary


def test_summary_totals_add_up():
    photos = p(HEALTHY, .95, 10) + p(LEAF_MOLD, .9, 2) + p(HEALTHY, .5, 3)
    summary = build_summary(decide(photos, RULES), refused=4)
    assert (summary["total"], summary["healthy"], summary["diseased"], summary["uncertain"], summary["refused"]) == (
        19, 10, 2, 3, 4)
    assert summary["risk"] == "medium"
    assert summary["alerts"] == []


def test_diseases_most_photos_first():
    photos = p(HEALTHY, .95, 4) + p(LATE_BLIGHT, .9, 1) + p(LEAF_MOLD, .8, 2) + p(LEAF_MOLD, .9, 3)
    summary = build_summary(decide(photos, RULES), refused=0)
    assert summary["diseases"] == [
        {"crop": "Tomato", "disease": "Leaf mold", "photos": 5, "share": 0.5, "average_confidence": 0.86},
        {"crop": "Tomato", "disease": "Late blight", "photos": 1, "share": 0.1, "average_confidence": 0.9}]
    assert summary["alerts"] == [
        {"kind": "severe", "crop": "Tomato", "disease": "Late blight", "photos": 1, "share": 0.1},
        {"kind": "outbreak", "crop": "Tomato", "disease": "Leaf mold", "photos": 5, "share": 0.5}]


def test_uncertain_severe_photo_is_in_check_again():
    photos = p(LATE_BLIGHT, .7, 2) + p(LEAF_MOLD, .7, 1) + p(HEALTHY, .95, 9)
    summary = build_summary(decide(photos, RULES), refused=0)
    assert summary["check_again"] == 2
    assert summary["diseases"] == []  # nothing uncertain is presented as found
