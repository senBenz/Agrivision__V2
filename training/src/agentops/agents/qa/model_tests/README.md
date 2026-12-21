# Image model test suite

Ordinary pytest tests run by the QA agent (`checks/model_tests.py`) against the candidate model.
Fixtures: `model` (has `predict_proba(images)`), `features` (float32 images `(n, size, size, 3)` in
[0, 255]), `labels` (int class indices), `task_type`, `qa_config` (the `model_tests` section of
`config/qa_config.yaml`, possibly adjusted by the QA agent's LLM within allowed ranges).

| File | What it checks |
|---|---|
| `test_performance.py` | accuracy on the sample (`min_sample_accuracy`), ms per image (`max_ms_per_image`) |
| `test_invariance.py` | a mirrored image keeps its prediction (`perturbations.flip`) |
| `test_robustness.py` | darker, noisier, blurred, tilted images keep their prediction (`perturbations.*`, `max_flip_rate`); a strength of 0 skips that test |
| `test_edge_cases.py` | black, white, noise and 2-image inputs give finite probabilities that sum to 1 |
