"""The report text. The LLM explains, the rules decide: any answer that breaks a rule is replaced by a template."""

import json
from dataclasses import dataclass
from typing import Annotated, Literal

import httpx
from loguru import logger as log
from pydantic import BaseModel, StringConstraints, ValidationError, conlist

from backend.services.labels import all_diseases

PROMPT = """You help farmers understand the result of a leaf photo check. You receive the totals as JSON.
Write in simple, calm English. Answer ONLY with JSON: {"explanation": "...", "next_steps": ["...", "..."]}

Rules:
- explanation: two or three short sentences. If "alerts" is not empty, name the crop and the disease of every alert.
- Name only diseases that appear in the JSON. If "diseases" is empty, name no disease at all.
- next_steps: two to four short, practical steps. One of them is to ask a local farming expert to confirm.
- Never write a digit, a percentage or a quantity: the page already shows the numbers.
- Never name or suggest a chemical, a fungicide, a pesticide, a spray, a product or a dose.
- Do not write about the JSON itself, and use the word "alert" only if "alerts" is not empty.
- If "uncertain" is not zero, speak only about the clear photos."""

TREATMENTS = ("fungicide", "pesticide", "insecticide", "herbicide", "chemical", "spray", "copper", "sulfur")


class _Answer(BaseModel):
    explanation: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
    next_steps: conlist(Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)],
                        min_length=1, max_length=5)


@dataclass(frozen=True)
class Report:
    explanation: str
    next_steps: list[str]
    written_by: Literal["llm", "template"]


class LlmClient:
    """A local Ollama model. ask_json() never raises: None means "no usable answer"."""

    def __init__(self, url: str, model: str, timeout: float = 90, transport: httpx.BaseTransport | None = None):
        self.model = model
        self._http = httpx.Client(base_url=url, timeout=timeout, transport=transport)

    def ask_json(self, system: str, prompt: str) -> dict | None:
        try:
            response = self._http.post("/api/chat", json={
                "model": self.model, "format": "json", "stream": False, "options": {"temperature": 0, "seed": 42},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
            response.raise_for_status()
            answer = json.loads(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            log.warning(f"LLM unavailable or invalid answer, using the template: {error!r}")
            return None
        return answer if isinstance(answer, dict) else None


def _problem(answer: _Answer, summary: dict) -> str | None:
    text = " ".join([answer.explanation, *answer.next_steps]).lower()
    if any(c.isdigit() for c in text):
        return "it contains a number"
    if any(word in text for word in TREATMENTS):
        return "it suggests a treatment"
    if summary["alerts"] and summary["alerts"][0]["disease"].lower() not in answer.explanation.lower():
        return "it does not name the alert"
    found = [d["disease"].lower() for d in summary["diseases"]]
    for name in found:
        text = text.replace(name, "")
    for name in all_diseases():
        if name.lower() in text:
            return f"it names a disease that was not found: {name}"
    return None


def write_report(summary: dict, llm: LlmClient | None) -> Report:
    # without a disease to explain, a small model calls unclear photos healthy: the fixed text is always used
    raw = llm.ask_json(PROMPT, json.dumps(summary)) if llm and summary["risk"] in ("high", "medium") else None
    if raw is not None:
        try:
            answer = _Answer.model_validate(raw)
            problem = _problem(answer, summary)
        except ValidationError as error:
            problem = f"wrong shape ({error.error_count()} errors)"
        if problem is None:
            return _complete(answer.explanation, answer.next_steps, summary, "llm")
        log.warning(f"LLM answer refused, using the template: {problem}")
    return _template(summary)


def names(items: list[dict]) -> str:
    """Alerts or diseases in words: "Tomato late blight and Corn common rust"."""
    words = [f"{item['crop']} {item['disease'][0].lower()}{item['disease'][1:]}" for item in items]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


RETAKE = "Take new photos of the unclear leaves: one leaf at a time, close up, in daylight."
UNCLEAR = "Some photos were too unclear to judge, so they may hide a problem."
CHECK_AGAIN = "Check again the photos listed first: a serious disease is possible but not certain."
EXPERT = "Ask a local farming expert to confirm before you treat anything."


def _complete(text: str, steps: list[str], summary: dict, written_by: Literal["llm", "template"]) -> Report:
    """Adds what must never depend on the LLM."""
    if summary["uncertain"] and summary["risk"] != "uncertain":
        text = f"{text} {UNCLEAR}"
    first = [CHECK_AGAIN] if summary["check_again"] else []
    last = [RETAKE] if summary["uncertain"] and RETAKE not in steps else []
    return Report(text, first + steps + last, written_by)


def _template(summary: dict) -> Report:
    risk = summary["risk"]
    if risk == "high":
        text = (f"The photos show signs of {names(summary['alerts'])}. This needs attention now, "
                "because it can spread to other plants or cannot be cured.")
        steps = ["Separate or mark the affected plants, and clean your hands and tools after touching them.",
                 "Check the neighbouring plants today, and again in the next few days.", EXPERT]
    elif risk == "medium":
        text = (f"The photos show signs of {names(summary['diseases'])}. "
                "This is below the level of an outbreak in these photos.")
        steps = ["Mark the affected plants and look at them again in a few days.",
                 "Check the plants next to them for the same signs.", EXPERT]
    elif risk == "uncertain":
        text = "Most photos were not clear enough for a reliable answer, so no conclusion can be drawn yet."
        steps = [RETAKE, "If you can see damage on the plants, ask a local farming expert without waiting."]
    else:
        text = "There is no sign of a known disease in the clear photos."
        steps = ["Keep checking your plants regularly.", "If you see damage these photos do not show, send new ones."]
    return _complete(text, steps, summary, "template")
