"""Cleaning plan for an image batch: proposed by the LLM or by rules, validated before use.

Never optional: unreadable files, exact copies (one kept) and platform images are always removed.
"""

from pydantic import BaseModel, ConfigDict, Field

from agentops.agents.data.images import Record
from agentops.agents.data.profile import ImageInfo
from agentops.agents.data.schema import MIN_SIDE


class CleaningPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    drop_near_duplicates: bool = False  # False: near copies are kept and the split keeps them together
    min_side: int = Field(MIN_SIDE, ge=32, le=256)  # images with a smaller side are dropped
    reason: str = ""


def rule_based_plan(report: dict) -> CleaningPlan:
    """The fixed policy used by the classic pipeline and as the agent's fallback."""
    return CleaningPlan(reason="fixed rules")


def apply_plan(infos: list[ImageInfo], report: dict, plan: CleaningPlan) -> tuple[list[Record], list[str]]:
    kept: list[Record] = []
    seen_sha, seen_group = set(), set()
    dropped = {"unreadable": 0, "platform": 0, "small": 0, "copy": 0, "near": 0}
    for info in sorted(infos, key=lambda i: i.record.index):
        record = info.record
        if not info.readable:
            dropped["unreadable"] += 1
        elif info.leaked:
            dropped["platform"] += 1
        elif min(info.width, info.height) < plan.min_side:
            dropped["small"] += 1
        elif record.sha256 in seen_sha:
            dropped["copy"] += 1
        elif plan.drop_near_duplicates and record.dhash in seen_group:
            dropped["near"] += 1
        else:
            kept.append(record)
            seen_sha.add(record.sha256)
            seen_group.add(record.dhash)
    labels = {"unreadable": "unreadable files", "platform": "platform images (never trained on)",
              "small": f"images under {plan.min_side} px", "copy": "exact copies", "near": "near copies"}
    actions = [f"dropped {count} {labels[key]}" for key, count in dropped.items() if count]
    return kept, actions
