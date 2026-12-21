"""Runs the real default suite (agentops/agents/qa/model_tests/) against good and deliberately broken image models."""

import numpy as np
import pytest

from agentops.agents.qa.checks.model_tests import run_model_tests
from agentops.shared.contracts import TaskType

CONFIG = {"min_sample_accuracy": 0.8, "max_flip_rate": 0.1, "max_ms_per_image": 50,
          "perturbations": {"flip": True, "brightness": 0.2, "noise_std": 8.0, "blur_radius": 1.0,
                            "rotate_degrees": 15}}


class ColourModel:
    """Class = dominant colour channel: what the synthetic images encode, and unaffected by
    flips, brightness, noise, blur or small rotations."""

    def predict_proba(self, images):
        means = images.reshape(len(images), -1, 3).mean(axis=1)
        exp = np.exp((means - means.max(axis=1, keepdims=True)) / 10)
        return exp / exp.sum(axis=1, keepdims=True)


class BrightnessModel:
    """Class = how bright the image is: a 20% brightness change moves many images to another class."""

    def predict_proba(self, images):
        level = (images.mean(axis=(1, 2, 3)) > 105).astype(int)  # the sample's images average ~113
        proba = np.full((len(images), 3), 0.05)
        proba[np.arange(len(images)), level] = 0.9
        return proba


class BrokenModel:
    """Returns NaN for an all-black image."""

    def predict_proba(self, images):
        proba = ColourModel().predict_proba(images)
        proba[images.reshape(len(images), -1).max(axis=1) == 0] = np.nan
        return proba


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(3), 20)
    images = rng.uniform(40, 120, (60, 32, 32, 3)).astype(np.float32)
    images[np.arange(60), :, :, labels] += 100  # one dominant channel per class
    return images, labels


def _run(model, data, config=CONFIG):
    images, labels = data
    return run_model_tests(model, images, labels, TaskType.CLASSIFICATION, qa_config=config)


def _failed(check):
    return {failure["test"].split("::")[-1] for failure in check.details["failures"]}


def test_suite_passes_for_a_stable_model(data):
    metrics, check = _run(ColourModel(), data)
    assert check.passed, check.details
    assert metrics["pytest_failed"] == 0 and metrics["pytest_passed"] >= 8


def test_suite_fails_for_a_model_that_flips_with_brightness(data):
    _, check = _run(BrightnessModel(), data)
    assert not check.passed
    assert "test_robust_to[brightness]" in _failed(check)


def test_low_accuracy_fails_performance(data):
    images, labels = data
    _, check = _run(ColourModel(), (images, (labels + 1) % 3))
    assert "test_sample_accuracy" in _failed(check)


def test_nan_output_fails_edge_cases(data):
    _, check = _run(BrokenModel(), data)
    assert any(name.startswith("test_edge_case_outputs_are_probabilities") for name in _failed(check))


def test_perturbation_set_to_zero_is_skipped(data):
    config = {**CONFIG, "perturbations": {**CONFIG["perturbations"], "blur_radius": 0}}
    metrics, check = _run(ColourModel(), data, config)
    assert check.passed
    assert any("blur" in test for test in check.details["skipped"])
