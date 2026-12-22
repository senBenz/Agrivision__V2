import json

import httpx
import pytest
from test_decision import CORN_HEALTHY, HEALTHY, LATE_BLIGHT, LEAF_MOLD, RULES, p

from backend.services.decision import decide
from backend.services.report import LlmClient, write_report
from backend.services.summary import build_summary


def summary(photos, refused=0) -> dict:
    return build_summary(decide(photos, RULES), refused)


HIGH = summary(p(HEALTHY, .95, 9) + p(LATE_BLIGHT, .97, 1))
BY_RISK = {
    "high": HIGH, "medium": summary(p(HEALTHY, .95, 9) + p(LEAF_MOLD, .9, 1)),
    "uncertain": summary(p(HEALTHY, .5, 9)), "low": summary(p(CORN_HEALTHY, .95, 9)),
}
GOOD = {"explanation": "Late blight was found on a tomato plant. It spreads quickly in wet weather.",
        "next_steps": ["Keep the plant away from the others.", "Ask a local expert to confirm."]}


class FakeLlm:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def ask_json(self, system, prompt):
        self.prompts.append(prompt)
        return self.answer


def test_llm_text_is_used_when_valid():
    report = write_report(HIGH, FakeLlm(GOOD))
    assert (report.explanation, report.next_steps, report.written_by) == (
        GOOD["explanation"], GOOD["next_steps"], "llm")


@pytest.mark.parametrize("answer", [
    None, {}, {"explanation": GOOD["explanation"]}, GOOD | {"explanation": "  "}, GOOD | {"next_steps": []},
    GOOD | {"next_steps": ["Look at it."] * 6}, GOOD | {"next_steps": [{"step": "Look"}]},
    GOOD | {"explanation": "Late blight. " * 100},
    GOOD | {"explanation": "Late blight was found on 12 plants."}, GOOD | {"next_steps": ["Spray 20 ml of copper."]},
    GOOD | {"explanation": "Everything looks fine."},                          # hides the alert
    GOOD | {"explanation": "Late blight and Septoria leaf spot were found."},  # invents a disease
    GOOD | {"next_steps": ["Apply a fungicide."]}, GOOD | {"next_steps": ["Spray the leaves."]},
], ids=["no answer", "empty", "no steps", "blank", "zero steps", "six steps", "wrong type", "too long", "a number",
        "a dose", "alert not named", "invented disease", "fungicide", "spray"])
def test_template_when_answer_is_invalid(answer):
    llm = FakeLlm(answer)
    report = write_report(HIGH, llm)
    assert report.written_by == "template"
    assert "late blight" in report.explanation.lower()
    assert len(llm.prompts) == 1  # one call per analysis, never a retry


def test_template_without_llm():
    assert write_report(HIGH, None).written_by == "template"


def test_prompt_is_the_summary_only():
    llm = FakeLlm(GOOD)
    write_report(HIGH, llm)
    assert json.loads(llm.prompts[0]) == HIGH


@pytest.mark.parametrize("risk", ["high", "medium", "uncertain", "low"])
def test_template_covers_every_risk_level(risk):
    report = write_report(BY_RISK[risk], None)
    assert BY_RISK[risk]["risk"] == risk
    assert len(report.explanation) > 40 and 2 <= len(report.next_steps) <= 5
    text = " ".join([report.explanation, *report.next_steps]).lower()
    assert {"high": "tomato late blight", "medium": "tomato leaf mold", "uncertain": "daylight", "low": "no sign"}[risk] in text


def test_template_mentions_photos_to_check_again():
    report = write_report(summary(p(HEALTHY, .95, 9) + p(LATE_BLIGHT, .6, 1)), None)
    assert "check again" in " ".join(report.next_steps).lower()


def test_llm_client_never_raises():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    def reply(content):
        return lambda request: httpx.Response(200, json={"message": {"content": content}})

    def ask(handler):
        return LlmClient("http://ollama.test", "m", transport=httpx.MockTransport(handler)).ask_json("s", "p")

    assert ask(reply('{"a": 1}')) == {"a": 1}
    for handler in (slow, reply("not json"), reply("[1]"), lambda r: httpx.Response(404)):
        assert ask(handler) is None


def test_uncertain_result_never_uses_the_llm():
    # the real model answered "all leaves are in good health" for unclear photos
    llm = FakeLlm({"explanation": "All leaves are in good health.", "next_steps": ["Relax."]})
    report = write_report(BY_RISK["uncertain"], llm)
    assert report.written_by == "template" and llm.prompts == []


def test_llm_report_keeps_the_steps_the_rules_require():
    llm = FakeLlm({"explanation": "Leaf mold was found.", "next_steps": ["Keep looking."] * 5})
    report = write_report(summary(p(HEALTHY, .95, 9) + p(LEAF_MOLD, .9, 1) + p(LATE_BLIGHT, .6, 1)), llm)
    assert report.written_by == "llm"
    assert "check again" in report.next_steps[0].lower() and "daylight" in report.next_steps[-1]


def test_low_risk_never_uses_the_llm():
    # the real model wrote "all the leaf photos were clear" with 49 unclear photos out of 99
    llm = FakeLlm({"explanation": "All the leaf photos were clear. No action is needed.", "next_steps": ["Relax."]})
    report = write_report(summary(p(HEALTHY, .95, 50) + p(HEALTHY, .5, 49)), llm)
    assert report.written_by == "template" and llm.prompts == []


@pytest.mark.parametrize("found", [p(LATE_BLIGHT, .97, 1), p(LEAF_MOLD, .9, 1), []], ids=["high", "medium", "low"])
def test_every_report_says_when_photos_were_unclear(found):
    name = "Leaf mold" if found and found[0][1].label == LEAF_MOLD else "Late blight"
    llm = FakeLlm({"explanation": f"{name} was found.", "next_steps": ["Ask an expert."]})
    sentence = "Some photos were too unclear to judge, so they may hide a problem."
    assert sentence in write_report(summary(p(HEALTHY, .95, 9) + found + p(HEALTHY, .5, 2)), llm).explanation
    assert sentence not in write_report(summary(p(HEALTHY, .95, 9) + found), llm).explanation
