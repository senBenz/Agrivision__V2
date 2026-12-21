"""Small client for a local Ollama model, used by the agents for their decisions.

The LLM is advisory: every caller validates the answer and falls back to a
rule-based choice when the answer is missing, invalid or outside what the agent
is allowed to do. ask_json() never raises; it returns None instead.
"""

import json
import time

import httpx
from loguru import logger as log


class LLM:
    def __init__(self, base_url: str, model: str, enabled: bool = True, timeout: float = 120.0,
                 transport: httpx.BaseTransport | None = None):
        self.model = model
        self.enabled = enabled
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self.asked = 0           # questions sent
        self.calls = 0           # valid answers received (reported in the agentic vs classic comparison)
        self.seconds = 0.0

    def ask_json(self, system: str, prompt: str) -> dict | None:
        if not self.enabled:
            return None
        self.asked += 1
        start = time.perf_counter()
        try:
            response = self._client.post("/api/chat", json={
                "model": self.model,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0, "seed": 42},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            })
            response.raise_for_status()
            answer = json.loads(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, ValueError) as error:
            log.warning(f"LLM unavailable or invalid answer, using rules instead: {error}")
            return None
        finally:
            self.seconds += time.perf_counter() - start
        self.calls += 1
        return answer if isinstance(answer, dict) else None


def default_llm() -> LLM:
    from agentops.shared.settings import get_settings

    s = get_settings()
    return LLM(s.ollama_url, s.llm_model, enabled=s.llm_enabled, timeout=s.llm_timeout_seconds)
