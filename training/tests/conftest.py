import numpy as np
import pandas as pd
import pytest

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


def make_raw(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Small Adult-like raw batch (same columns and value formats as data/batches/*.csv)."""
    rng = np.random.default_rng(seed)
    sex = rng.choice(["Male", "Female"], n, p=[0.67, 0.33])
    edu = rng.integers(1, 17, n)
    hours = rng.integers(10, 80, n)
    age = rng.integers(17, 90, n)
    score = edu * 0.4 + hours * 0.05 + (sex == "Male") * 1.0 + rng.normal(0, 1, n)
    return pd.DataFrame({
        "age": age,
        "workclass": rng.choice(["Private", "Self-emp", "Gov"], n),
        "fnlwgt": rng.integers(10_000, 500_000, n),
        "education": rng.choice(["HS-grad", "Bachelors", "Masters"], n),
        "education-num": edu,
        "marital-status": rng.choice(["Married", "Never-married", "Divorced"], n),
        "occupation": rng.choice(["Sales", "Tech-support", "Craft-repair"], n),
        "relationship": rng.choice(["Husband", "Wife", "Not-in-family"], n),
        "race": rng.choice(["White", "Black", "Asian-Pac-Islander"], n, p=[0.8, 0.12, 0.08]),
        "sex": sex,
        "capital-gain": np.where(rng.random(n) < 0.05, 99999, 0),
        "capital-loss": 0,
        "hours-per-week": hours,
        "native-country": rng.choice(["United-States", "Mexico"], n, p=[0.9, 0.1]),
        "income": np.where(score > np.quantile(score, 0.76), ">50K", "<=50K"),
    })


@pytest.fixture
def raw_frame():
    return make_raw()
