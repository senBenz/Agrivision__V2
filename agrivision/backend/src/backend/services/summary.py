"""Summary builder: the totals shown in the report, and the only thing the LLM ever sees."""

from collections import Counter, defaultdict
from dataclasses import asdict

from backend.services.decision import Decision


def build_summary(decision: Decision, refused: int) -> dict:
    status = Counter(p.status for p in decision.photos)
    sure = Counter(p.crop for p in decision.photos if p.status != "uncertain")
    found = defaultdict(list)
    for photo in decision.photos:
        if photo.status == "diseased":
            found[photo.crop, photo.disease].append(photo.confidence)
    diseases = [{"crop": crop, "disease": disease, "photos": len(scores), "share": round(len(scores) / sure[crop], 3),
                 "average_confidence": round(sum(scores) / len(scores), 3)}
                for (crop, disease), scores in found.items()]
    return {
        "total": len(decision.photos) + refused, "healthy": status["healthy"], "diseased": status["diseased"],
        "uncertain": status["uncertain"], "refused": refused, "risk": decision.risk,
        "diseases": sorted(diseases, key=lambda d: -d["photos"]),
        "alerts": [asdict(alert) | {"share": round(alert.share, 3)} for alert in decision.alerts],
        "check_again": sum(p.status == "uncertain" and p.severe for p in decision.photos),
    }
