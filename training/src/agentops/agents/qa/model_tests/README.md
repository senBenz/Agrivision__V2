# Model test suite

Behavioural tests run by the QA agent **against each trained model** (not tests of the agent itself).
`agentops.agents.qa.checks.model_tests.run_model_tests` runs this folder with pytest and injects these fixtures:

| Fixture | Content |
|---|---|
| `model` | object with `.predict(DataFrame)` (sklearn estimator, MLflow pyfunc, ...) |
| `features` | test inputs (`pd.DataFrame`, target removed) |
| `labels` | true values (`pd.Series`) |
| `task_type` | `TaskType.CLASSIFICATION` or `TaskType.REGRESSION` |
| `qa_config` | options below (`dict`) |

## `qa_config` options

| Key | Used by | Default | Meaning |
|---|---|---|---|
| `invariant_features` | test_invariance | `[]` (skipped) | columns that must NOT influence predictions (ids, names...) |
| `invariance_tolerance` | test_invariance | `0.01` | max share of predictions allowed to change (classification) |
| `directional` | test_directional | `[]` (skipped) | e.g. `[{"feature": "income", "expect": "increase"}]` |
| `max_latency_ms` | test_performance | `200` | median time to predict one row |
| `max_ms_per_row` | test_performance | `5` | batch prediction time per row |
| `noise_features` | test_robustness | all numeric | columns that get the noise (only those with real measurement error) |
| `noise_level` | test_robustness | `0.05` | Gaussian noise added to numeric columns, as a share of their std |
| `max_flip_rate` | test_robustness | `0.05` | max share of predictions allowed to change under that noise |

To add a check: add a `test_*.py` file here that uses the fixtures above.
