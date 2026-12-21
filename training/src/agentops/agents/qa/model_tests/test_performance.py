"""Performance on the QA sample, and prediction speed."""

import time

import numpy as np

from agentops.agents.qa.model_tests._helpers import predict, proba


def test_sample_accuracy(model, features, labels, qa_config):
    minimum = qa_config.get("min_sample_accuracy", 0.8)
    accuracy = float(np.mean(predict(model, features) == np.asarray(labels)))
    assert accuracy >= minimum, f"accuracy {accuracy:.1%} on the QA sample (min {minimum:.0%})"


def test_latency_per_image(model, features, qa_config):
    limit = qa_config.get("max_ms_per_image", 50)
    batch = features[:32]
    proba(model, batch)  # warm-up: the first call builds the graph
    start = time.perf_counter()
    proba(model, batch)
    per_image = (time.perf_counter() - start) * 1000 / len(batch)
    assert per_image <= limit, f"{per_image:.1f} ms per image (max {limit} ms)"
