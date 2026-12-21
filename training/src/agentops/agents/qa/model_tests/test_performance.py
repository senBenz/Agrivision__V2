"""Inference speed: one row (online serving) and a batch (offline scoring)."""

import statistics
import time

from agentops.agents.qa.model_tests._helpers import predict


def _elapsed_ms(model, data) -> float:
    start = time.perf_counter()
    predict(model, data)
    return (time.perf_counter() - start) * 1000


def test_single_row_latency(model, features, qa_config):
    limit = qa_config.get("max_latency_ms", 200)
    row = features.iloc[:1]
    predict(model, row)  # warm-up: first call may load or compile things
    median = statistics.median(_elapsed_ms(model, row) for _ in range(5))
    assert median <= limit, f"one-row prediction took {median:.1f} ms (max {limit} ms)"


def test_batch_throughput(model, features, qa_config):
    limit = qa_config.get("max_ms_per_row", 5)
    per_row = _elapsed_ms(model, features) / len(features)
    assert per_row <= limit, f"batch prediction took {per_row:.3f} ms per row (max {limit} ms)"
