# Crop Disease Images Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The copied AgentOps pipeline trains, checks, gates and deploys a TensorFlow crop disease classifier from the PlantVillage pipeline batch, instead of the Adult Income scikit-learn model.

**Architecture:** The orchestration (LangGraph + classic), gate engine, human approval, run store, storage/MinIO policies and release flow (canary, smoke test, promote/roll back) stay as they are. Everything that touches data or the model is replaced: batches and dataset splits travel as tar archives of `<NN_class>/<sha16>.jpg` files; the model is a Keras transfer-learning classifier saved as `.keras`; QA reports multi-class metrics, image-statistics drift and image behaviour tests; the serving API takes base64 images.

**Tech Stack:** Python 3.13, TensorFlow 2.22.0 (Keras 3), Pillow, NumPy, MLflow, Evidently, LangGraph, FastAPI, MinIO, Kubernetes (minikube/kind).

**Spec:** the decisions below (agreed in conversation, 2026-12-21). The copied codebase it adapts is described in `README.md` and `docs/superpowers/plans/2026-12-14-mlops-pipeline.md`.

### Decisions this plan implements

1. Dataset: Hugging Face `GVJahnavi/PlantVillage_dataset`, revision `b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc`, train + test combined (54,381), split by `scripts/split_plantvillage.py` (exists, 17 tests): 54,094 kept, **pipeline 37,865 / platform 16,229**, 30% per class, near copies (same flip/rotation-invariant dHash) on one side.
2. The pipeline receives **one batch**: the whole `pipeline/` part. The platform part is never trained on; the Data agent refuses its images by fingerprint.
3. The Data agent splits the batch train / validation / test = **0.70 / 0.15 / 0.15**, per class, group-aware (same rule as the 70/30 split).
4. Copy, not generalise: Adult Income code, data and tests are removed from this copy (the original stays in `~/mlops/AgentOps`).
5. Preprocessing that changes pixels (resize) is defined once, used by training, QA and serving.

## Global Constraints

- Python `>=3.13,<3.14`; `tensorflow==2.22.0` (wheels exist for macOS arm64, Linux x86_64 and aarch64 on cp313).
- Seed `42` everywhere (`tf.keras.utils.set_random_seed(42)`, splits, sampling).
- Image size `224` (square, RGB); model input is float32 in `[0, 255]`; backbones that need scaling do it inside the model.
- Class folder names `NN_<safe name>` from `class_dir()`; class index = position in the sorted folder list.
- Model name `crop-disease` (registry, MLflow experiment, Kubernetes app); dataset name `plantvillage`.
- LLM answers stay advisory: validated with pydantic, rule fallback when missing or invalid. The gate never uses an LLM.
- Release never runs without a recorded human approval (unchanged).
- No dataset, model or run file under git; iCloud: `AGENTOPS_STATE_DIR` and the data folder must live outside `~/Desktop` (see Task 10).
- Tests never download anything (no ImageNet weights, no Hugging Face): they use synthetic images and `backbone="simple_cnn"` or `weights=None`.

## Review Focus

1. **A platform image inside the batch** (a leak) → the Data agent drops it and reports `platform_leaks_dropped`; it never reaches train/validation/test. Test in Task 3.
2. **A class with too few images, or an empty archive** → `DataQualityError` naming the class, run status `failed`, nothing written to `datasets`. Test in Task 3.
3. **Grayscale, RGBA, PNG or odd-sized images** (in a batch or a request) → converted to RGB 224×224, never a crash. Tests in Tasks 1 and 8.
4. **A serving request with bad base64 or a non-image** → HTTP 422 naming the image index, not 500. Test in Task 8.
5. **Production model trained on a different class list** than the candidate → QA does not compare their predictions (wrong indices would give a fake regression): the regression check is skipped with reason `class lists differ`. Test in Task 7.

---

## File map

| Path | Change | Responsibility |
|---|---|---|
| `src/agentops/agents/data/images.py` | create | fingerprints, `class_dir`, group split, tar archives, `load_for_model`, `image_stats` |
| `scripts/split_plantvillage.py` | modify | import shared functions from `images.py` instead of defining them |
| `src/agentops/shared/storage.py` | modify | `upload_file` / `download_file` (streams, no 600 MB in memory) |
| `src/agentops/shared/model_io.py` | create | `.keras` model to/from bytes |
| `src/agentops/shared/registry.py` | modify | `model.keras` through `model_io` |
| `src/agentops/shared/contracts/dataset_ref.py` | modify | optional `validation_key` |
| `src/agentops/agents/data/{schema,profile,cleaning,agent}.py` | rewrite | image batch → checks → cleaning plan → versioned splits |
| `src/agentops/agents/training/{pipeline,agent}.py` | rewrite | Keras model config/build, training, MLflow, registry |
| `src/agentops/agents/qa/checks/classification.py` | create | multi-class metrics, ECE, per-class recall |
| `src/agentops/agents/qa/checks/regression.py` | modify | new metric directions |
| `src/agentops/agents/qa/model_tests/*` | rewrite | image behaviour tests |
| `src/agentops/agents/qa/agent.py`, `config/qa_config.yaml`, `config/gate_rules.yaml` | rewrite | image QA report, new rules |
| `src/agentops/serving/{app.py,Dockerfile}`, `agents/release/{agent,kubernetes}.py`, `deploy/k8s/*` | modify | image API, TF image, new app name |
| `src/agentops/{cli,wiring}.py`, `shared/settings.py`, `orchestrator/pipeline.py`, `ui/templates/*` | modify | names, seed command, messages, metrics shown |
| `tests/conftest.py` | modify | synthetic image batch fixture |
| removed | delete | `scripts/make_batches.py`, `experiments/`, `agents/qa/checks/fairness.py`, Adult tests, `fairlearn` dependency |

---

### Task 1: Shared image toolkit

**Files:**
- Create: `src/agentops/agents/data/images.py`
- Modify: `scripts/split_plantvillage.py` (delete the moved functions, import them), `pyproject.toml` (add `tensorflow==2.22.0`)
- Test: `tests/data/test_images.py`; `tests/scripts/test_split_plantvillage.py` imports from the new module

**Interfaces:**
- Produces (all in `agentops.agents.data.images`):
  - `Record` dataclass (moved, unchanged fields: `index, source, label, sha256, dhash, ext`)
  - `canonical_dhash(image: Image.Image) -> int`, `fingerprint(data: bytes) -> tuple[str, int | None, str | None]`, `class_dir(label: int, name: str) -> str` (moved unchanged)
  - `split_groups(records: list[Record], shares: dict[str, float], seed: int) -> dict[str, str]` — generalises `split_by_group` to any named parts; shares sum to 1; the **last** part takes the remainder; keeps per-class proportions and whole groups
  - `split_by_group(records, platform_share, seed)` kept in the script as `split_groups(records, {PLATFORM: share, PIPELINE: 1 - share}, seed)` so the existing split stays identical
  - `IMAGE_SIZE = 224`
  - `load_for_model(data: bytes, size: int = IMAGE_SIZE) -> np.ndarray` — PIL decode → `convert("RGB")` → `tf.image.resize(..., method="bilinear")` → float32 array `(size, size, 3)` in `[0, 255]`
  - `image_stats(data: bytes) -> dict[str, float]` — keys `brightness, contrast, mean_r, mean_g, mean_b, sharpness` (sharpness = variance of a 3×3 Laplacian on the 64×64 grayscale)

- [ ] **Step 1: Write the failing tests** in `tests/data/test_images.py`:
  - `test_split_groups_three_parts_keep_class_shares`: 4 classes × 200 records, shares `{"validation": .15, "test": .15, "train": .70}` → per class exactly 30/30/140
  - `test_split_groups_keeps_groups_whole` (records sharing a dHash end in one part)
  - `test_old_two_part_split_is_unchanged`: `split_by_group(records, .3, 42)` equals the result recorded from the current script on the `_dataset()` fixture (compute it once before moving code and paste the counts per class + a hash of the sorted mapping)
  - `test_load_for_model_shape_and_range` for an RGB JPEG, a grayscale PNG, an RGBA PNG, a 300×120 image → all `(224, 224, 3)`, `float32`, `0 <= x <= 255`
  - `test_image_stats_keys_and_dark_vs_bright`: an all-black image has lower `brightness` than all-white; keys exactly as above
- [ ] **Step 2: Run** `uv run pytest -q tests/data/test_images.py tests/scripts` → FAIL (module missing)
- [ ] **Step 3: Implement** `images.py`; the script re-imports the moved names (`Record`, `canonical_dhash`, `fingerprint`, `class_dir`) so its existing tests keep their imports; `split_groups` shuffles each class once and fills the parts in the given order, so the two-part call consumes the random generator exactly as today; reduce the script to I/O (`_load`, `_tasks`, `main`) plus the `split_by_group` wrapper; `uv add tensorflow==2.22.0`
- [ ] **Step 4: Run** the same command → all pass (17 old + 5 new)
- [ ] **Step 5: Commit** `feat(data): shared image toolkit for fingerprints, splits and model input`

### Task 2: Storage file transfer and image archives

**Files:**
- Modify: `src/agentops/shared/storage.py`
- Modify: `src/agentops/agents/data/images.py`
- Test: `tests/shared/test_storage_registry.py`, `tests/data/test_images.py`

**Interfaces:**
- Produces:
  - `Storage.upload_file(bucket: str, key: str, path: Path) -> None` and `Storage.download_file(bucket: str, key: str, path: Path) -> None` on both `LocalStorage` (copy) and `S3Storage` (`client.upload_file` / `client.download_file`); `download_file` raises `ObjectNotFound`
  - `write_archive(files: Iterable[tuple[str, bytes]], path: Path) -> None` — uncompressed tar, member names `<NN_class>/<name>`
  - `read_archive(path: Path) -> Iterator[tuple[str, str, bytes]]` — yields `(class_folder, file_name, data)`; skips directories and members whose name has no class folder or escapes it (`..`, absolute)
  - `extract_archive(path: Path, dest: Path) -> list[str]` — writes files under `dest/<class>/`, returns the sorted class folders (same escape rule)

- [ ] **Step 1: Write the failing tests**: `test_file_upload_download_round_trip` (both directions, missing key raises `ObjectNotFound`); `test_archive_round_trip` (3 classes, bytes identical); `test_archive_member_escaping_its_folder_is_ignored` (a member named `../evil.jpg` is neither yielded nor extracted)
- [ ] **Step 2: Run** `uv run pytest -q tests/shared tests/data/test_images.py` → FAIL
- [ ] **Step 3: Implement** with `tarfile`; extraction uses `filter="data"`
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(storage): stream files and image archives`

### Task 3: Data agent for image batches

**Files:**
- Rewrite: `src/agentops/agents/data/schema.py`, `profile.py`, `cleaning.py`, `agent.py`
- Modify: `src/agentops/shared/contracts/dataset_ref.py`, `tests/conftest.py`
- Rewrite: `tests/data/test_data_agent.py`

**Interfaces:**
- Consumes: Task 1 (`fingerprint`, `split_groups`, `Record`), Task 2 (archives, file transfer)
- Produces:
  - `DatasetRef.validation_key: str | None = None` (other fields unchanged; `target_column="label"`, `sensitive_columns=[]`)
  - `schema.py`: `DATASET_NAME = "plantvillage"`, `SPLITS = {"validation": 0.15, "test": 0.15, "train": 0.70}`, `MIN_IMAGES_PER_CLASS = 20`, `MIN_SIDE = 64`, `PLATFORM_FINGERPRINTS_KEY = "plantvillage/platform_fingerprints.txt"`
  - `profile.py`: `DataQualityError`; `profile_batch(path: Path, platform: set[str]) -> tuple[list[Record], dict]` — report keys `images, classes (folder -> count), unreadable, too_small, not_rgb, exact_duplicates, near_duplicate_groups, platform_leaks`; `check_usable(per_class: dict[str, int])` raises naming every class under `MIN_IMAGES_PER_CLASS`, and on an empty batch
  - `cleaning.py`: `CleaningPlan(drop_near_duplicates: bool = False, min_side: int = MIN_SIDE in [32, 256], reason: str = "")`; `rule_based_plan(report) -> CleaningPlan`; `apply_plan(records, report, plan) -> tuple[list[Record], list[str]]` — always drops unreadable, exact duplicates (keep first), platform leaks; drops images under `min_side`; near duplicates are kept (grouped by the split) unless `drop_near_duplicates`
  - `run_data_agent(raw_key: str, storage, llm=None, author: str = "") -> tuple[DatasetRef, dict]` — writes `datasets/plantvillage/<version>/{train,validation,test}.tar`, `index.csv` (`sha256,label,class_folder,split`), `classes.json` (sorted folder list), `manifest.json` (report: before/after profile, plan, `plan_decided_by`, actions, counts per split and class); `version` = first 12 hex of SHA-256 over sorted `"<sha256> <class_folder>\n"` lines of kept images; a missing platform fingerprint file means "no leaks to check" and is noted in the report
  - `tests/conftest.py`: `make_image_batch(tmp_path, classes=3, per_class=40, size=72, seed=0) -> Path` (tar of coloured synthetic images, each class a distinct colour + noise so a small CNN can learn it) and fixture `image_batch`
  - The LLM system prompt asks only for the `CleaningPlan` JSON fields

- [ ] **Step 1: Write the failing tests**:
  - `test_profile_counts_problems`: batch with 1 corrupt file, 1 exact copy, 1 image 40×40, 1 grayscale → counts 1/1/1/1
  - `test_platform_images_never_reach_the_splits` (**Review Focus 1**): fingerprints file lists 3 batch images → `platform_leaks == 3` and none of their sha256 appear in `index.csv`
  - `test_class_with_too_few_images_fails` (**Review Focus 2**): one class with 5 images → `DataQualityError` whose message names that class; `storage.list_keys("datasets")` is empty
  - `test_empty_batch_fails` (**Review Focus 2**)
  - `test_grayscale_and_png_are_kept_and_counted` (**Review Focus 3**)
  - `test_agent_versions_by_content`: same batch twice → same version; one image removed → different version; splits are 70/15/15 per class ±1
  - `test_agent_uses_valid_llm_plan` / `test_agent_falls_back_to_rules_on_invalid_llm_plan` (`min_side: 5000` is invalid)
- [ ] **Step 2: Run** `uv run pytest -q tests/data` → FAIL
- [ ] **Step 3: Implement** (download the raw tar with `download_file` into a temp dir; profile; plan; apply; split with `split_groups(..., SPLITS, seed=42)`; write the three archives and upload with `upload_file`)
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(data): data agent for image batches`

### Task 4: Keras models in the registry

**Files:**
- Create: `src/agentops/shared/model_io.py`
- Modify: `src/agentops/shared/registry.py`
- Test: `tests/shared/test_storage_registry.py`

**Interfaces:**
- Produces: `MODEL_FILENAME = "model.keras"`; `model_to_bytes(model: keras.Model) -> bytes`; `model_from_bytes(data: bytes) -> keras.Model` (both through a temporary `.keras` file); registry stores `registry/<model>/v<N>/model.keras` and keeps its method names (`register`, `metadata`, `model_bytes`, `load_model`, `production`, `set_production`)

- [ ] **Step 1: Write the failing test** `test_registry_versions_and_production_pointer` rewritten with a tiny Keras model (`Input(4) → Dense(2, softmax)`): `load_model(1).predict(x)` equals the original's predictions; key `crop-disease/v1/model.keras` exists
- [ ] **Step 2: Run** `uv run pytest -q tests/shared` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(registry): store Keras models`

### Task 5: Training agent (TensorFlow)

**Files:**
- Rewrite: `src/agentops/agents/training/pipeline.py`, `agent.py`
- Rewrite: `tests/training/test_training_agent.py`

**Interfaces:**
- Consumes: `DatasetRef` with `validation_key` (Task 3), `extract_archive` (Task 2), registry (Task 4)
- Produces:
  - `PARAM_SPACE = {"backbone": {"simple_cnn", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"}, "learning_rate": (1e-5, 1e-2), "epochs": (1, 30), "batch_size": (8, 64), "dropout": (0.0, 0.5), "fine_tune_layers": (0, 100)}`
  - `ModelConfig(backbone, learning_rate=1e-3, epochs=10, batch_size=32, dropout=0.2, fine_tune_layers=0, weights: Literal["imagenet"] | None = "imagenet", image_size: int = IMAGE_SIZE)`; validator rejects unknown backbone, out-of-range values; `simple_cnn` forces `weights=None`
  - `DEFAULT_CONFIG = ModelConfig(backbone="mobilenet_v3_small")`
  - `build_model(config: ModelConfig, num_classes: int) -> keras.Model` — `Input((s, s, 3))` → augmentation (`RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.1)`, `RandomBrightness(0.1, value_range=(0, 255))`) → backbone (`include_top=False`, `pooling="avg"`, Keras applications' built-in preprocessing; `simple_cnn` = `Rescaling(1/255)` + 3 conv blocks) → `Dropout` → `Dense(num_classes, softmax)`; backbone frozen except its last `fine_tune_layers` layers
  - `run_training_agent(dataset, storage, registry, llm=None, author="", config: ModelConfig | None = None) -> tuple[ModelRef, dict]` — `config`, when given, wins over the LLM and the default (`config_decided_by = "override"`); extracts train/validation/test, `keras.utils.image_dataset_from_directory(..., class_names=classes, image_size=(s, s), seed=42)`, `class_weight` balanced from train counts, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`, test metrics `accuracy`, `f1` (macro); MLflow experiment `crop-disease` (params, metrics, tags as today); registry metadata keys: `task_type, dataset, config, metrics, classes, image_size, git_commit, author, mlflow_run_id, tensorflow_version, python_version, history` (per-epoch loss/accuracy)
  - LLM prompt: choose `backbone` and parameters inside `PARAM_SPACE`, given train size, class counts and production config/metrics

- [ ] **Step 1: Write the failing tests** (all with `simple_cnn`, `epochs=2`, `image_size=64`, on `make_image_batch` run through the Data agent):
  - `test_config_rejects_unknown_backbone_and_out_of_range_params`
  - `test_registered_model_has_required_metadata` (classes equal `classes.json`; `0.5 < accuracy <= 1` on the synthetic colours; `model_uri == "registry://crop-disease/v<N>"`)
  - `test_loaded_model_predicts_one_probability_row_per_image` (rows sum to 1 ± 1e-5)
  - `test_training_is_reproducible` (same metrics twice, `abs` difference ≤ 0.02 — TF on CPU is not bit-exact)
  - `test_valid_llm_config_is_used` / `test_invalid_llm_config_falls_back`
- [ ] **Step 2: Run** `uv run pytest -q tests/training` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(training): Keras transfer-learning training agent`

### Task 6: Image QA checks and behaviour tests

**Files:**
- Create: `src/agentops/agents/qa/checks/classification.py`
- Modify: `src/agentops/agents/qa/checks/regression.py`
- Rewrite: `src/agentops/agents/qa/model_tests/` (`_helpers.py`, `test_performance.py`, `test_invariance.py`, `test_robustness.py`, `test_edge_cases.py`, `README.md`; delete `test_directional.py`), `config/qa_config.yaml`
- Test: `tests/qa/checks/test_classification.py`, `tests/qa/checks/test_model_test_suite.py`, `tests/qa/checks/test_regression.py`

**Interfaces:**
- Produces:
  - `multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: list[str]) -> tuple[dict[str, float], dict]` — metrics `accuracy, f1 (macro), top3_accuracy, min_class_recall, expected_calibration_error` (15 equal-width confidence bins); details `per_class` (`recall, precision, support`), `worst_classes` (3 lowest recall), `confusion_matrix`
  - `HIGHER_IS_BETTER` gains `top3_accuracy: True, min_class_recall: True, expected_calibration_error: False`
  - Suite fixtures (runner unchanged): `model` has `predict_proba(images: np.ndarray) -> np.ndarray`; `features` = float32 images `(n, s, s, 3)`; `labels` = int array; `qa_config` = the `model_tests` section
  - `qa_config.yaml` `model_tests`: `min_sample_accuracy: 0.80`, `perturbations: {flip: true, brightness: 0.2, noise_std: 8.0, blur_radius: 1.0, rotate_degrees: 15}`, `max_flip_rate: 0.10`, `max_ms_per_image: 50`, `sample_size: 256`; `regression.max_relative_drop: 0.02`; `drift.drift_share: 0.5`, `drift.sample_size: 2000`
  - Tests in the suite: performance on the sample; prediction agreement ≥ `1 - max_flip_rate` under each perturbation; edge cases (all-black, all-white, random noise, 2-image batch) give finite rows summing to 1 with shape `(n, classes)`; latency per image under limit

- [ ] **Step 1: Write the failing tests**: `test_multiclass_metrics_perfect_and_one_bad_class` (one class always wrong → `min_class_recall == 0`, it is first in `worst_classes`); `test_ece_is_zero_for_perfectly_calibrated_bins`; `test_regression_lower_ece_counts_as_better`; `test_suite_passes_for_a_stable_model_and_fails_for_one_that_flips` (a fake model that predicts by mean colour passes; one that changes class with brightness fails robustness)
- [ ] **Step 2: Run** `uv run pytest -q tests/qa/checks` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(qa): multi-class metrics and image behaviour tests`

### Task 7: QA agent and gate rules for images

**Files:**
- Rewrite: `src/agentops/agents/qa/agent.py`, `config/gate_rules.yaml`
- Delete: `src/agentops/agents/qa/checks/fairness.py`, `tests/qa/checks/test_fairness.py`; remove `fairlearn` from `pyproject.toml`
- Rewrite: `tests/qa/test_qa_agent.py`, `tests/gate/test_gate.py` (rules file tests)

**Interfaces:**
- Consumes: Tasks 1–6
- Produces:
  - `run_qa_agent(model_ref, dataset, storage, registry, run_id, llm=None, config=None) -> tuple[QAReport, dict]` (same signature) — predicts the whole test split; `metrics` check; regression vs production on the same test split **only if both models' `classes` lists are equal**, else a skipped `regression` check with `details.reason == "class lists differ"`; drift = `check_drift` on `image_stats` DataFrames of up to `drift.sample_size` images (reference = production model's training split, else this dataset's); model test suite on `sample_size` seeded test images; summary by LLM or rules; `info["sample"]` = 5 test images as base64 JPEG strings (for the release smoke test)
  - LLM role: may propose `perturbations` values inside `{brightness: [0, 0.4], noise_std: [0, 20], blur_radius: [0, 2], rotate_degrees: [0, 30]}`; invalid → `qa_config.yaml`
  - `gate_rules.yaml` version 3:

```yaml
- {name: min_accuracy,        metric: accuracy,                   op: ">=", value: 0.90, severity: block}
- {name: min_macro_f1,        metric: f1,                         op: ">=", value: 0.88, severity: block}
- {name: no_weak_class,       metric: min_class_recall,           op: ">=", value: 0.50, severity: block}
- {name: weak_class_review,   metric: min_class_recall,           op: ">=", value: 0.75, severity: review}
- {name: no_regression,       metric: accuracy_delta_vs_prod,     op: ">=", value: -0.01, severity: block, when_missing: pass}
- {name: calibrated,          metric: expected_calibration_error, op: "<=", value: 0.10, severity: review}
- {name: model_tests_pass,    metric: pytest_failed,              op: "==", value: 0,    severity: block}
- {name: limited_drift,       metric: drifted_columns_share,      op: "<",  value: 0.5,  severity: review, when_missing: pass}
```

- [ ] **Step 1: Write the failing tests**: `test_first_model_report` (metric keys above present, no regression baseline, report saved under `reports/qa/<run_id>.json`, 5 base64 samples); `test_second_model_is_compared_with_production`; `test_production_with_other_classes_is_not_compared` (**Review Focus 5**); `test_valid_llm_perturbations_are_used` / `test_out_of_range_llm_perturbations_fall_back`; gate: `test_rules_file_loads_and_weak_class_is_review_not_block` (recall 0.6 → `high_risk`)
- [ ] **Step 2: Run** `uv run pytest -q tests/qa tests/gate` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(qa): image QA agent and gate rules`

### Task 8: Serving API and release for the image model

**Files:**
- Modify: `src/agentops/serving/app.py`, `src/agentops/serving/Dockerfile`, `src/agentops/agents/release/agent.py` (copy `model.keras`, pass `TF_VERSION`), `src/agentops/agents/release/kubernetes.py` (`APP = "crop-disease"`, smoke script posts `{"images": sample}`, `docker build --build-arg TF_VERSION=<metadata tensorflow_version>`), `deploy/k8s/deployment.yaml`, `deploy/k8s/service.yaml`
- Test: `tests/serving/test_app.py` (new), `tests/release/test_release_agent.py`, `tests/release/test_kubectl_deployer.py`

**Interfaces:**
- Produces (standalone app, no `agentops` import — it duplicates the 6-line `load_for_model`):
  - `GET /health` → `{"status": "ok", "version": N}`; `GET /version` → model name, version, metrics, classes count, dataset version, git commit
  - `POST /predict` body `{"images": [<base64>...]}` (1–100 images) → `{"model_version": N, "predictions": [{"label": str, "confidence": float, "top3": [{"label", "confidence"}]}]}`
  - Errors: empty list or > 100 images → 422; an image that is not valid base64 or not an image → 422 with `detail` naming its index
  - Dockerfile: `FROM python:3.13-slim`, `ARG TF_VERSION`, `pip install tensorflow==${TF_VERSION} pillow fastapi "uvicorn[standard]"`, copies `app.py model.keras metadata.json`, non-root user as today
  - k8s: names `crop-disease-${TRACK}`; requests `cpu: 250m, memory: 512Mi`, limits `cpu: "1", memory: 1536Mi`; readiness `initialDelaySeconds: 15`, liveness `30` (TensorFlow loads slowly)

- [ ] **Step 1: Write the failing tests** with FastAPI `TestClient`, a tiny saved model + metadata in `MODEL_DIR=tmp_path`: `test_predict_returns_one_answer_per_image`, `test_predict_accepts_png_grayscale_and_odd_sizes` (**Review Focus 3**), `test_bad_base64_is_422_with_index` (**Review Focus 4**), `test_too_many_images_is_422`, `test_serving_and_qa_preprocess_identically` (`app.load_for_model(b) == images.load_for_model(b)` element-wise); release: canary promoted with base64 sample, build arg contains `TF_VERSION=2.22.0`
- [ ] **Step 2: Run** `uv run pytest -q tests/serving tests/release` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `feat(serving): image prediction API and TensorFlow release`

### Task 9: Wiring, CLI, UI, cleanup and CI

**Files:**
- Modify: `src/agentops/shared/settings.py` (`model_name = "crop-disease"`, new `data_dir: Path = Path.home() / "datasets" / "plantvillage"`), `src/agentops/cli.py`, `src/agentops/orchestrator/pipeline.py` (step messages: images kept, classes, accuracy/F1), `src/agentops/ui/templates/models.html` and `run.html` (show `f1` and `min_class_recall` instead of `roc_auc`; drop the fairness row; show worst classes), `scripts/split_plantvillage.py` (`--out` default = `settings.data_dir`), `.github/workflows/pipeline.yml`, `README.md`
- Delete: `scripts/make_batches.py`, `experiments/`
- Rewrite: `tests/orchestrator/test_pipeline.py`, `tests/ui/test_ui.py` (image batch, `simple_cnn` via a FakeLLM answer or a `training_config` override in `Deps`)

**Interfaces:**
- Produces:
  - `agentops seed` → builds `<data_dir>/pipeline` into a tar in a temp dir, uploads it as `raw/plantvillage/batch_1.tar`, and uploads `<data_dir>/platform_fingerprints.txt` to `raw/plantvillage/platform_fingerprints.txt`; clear error if `data_dir` has no `pipeline/`
  - `Deps.training_config: ModelConfig | None = None` — passed by `Steps.training` as `run_training_agent(..., config=deps.training_config)` (tests and quick runs)
  - CI: `tests` job on every push (unchanged); `pipeline` and `release` jobs only on `workflow_dispatch` (the full dataset is 850 MB and CPU training takes long)

- [ ] **Step 1: Write the failing tests**: orchestrator `test_run_waits_for_human_then_deploys` (both modes), `test_gate_rejection_never_reaches_a_human`, `test_agent_failure_stops_pipeline_and_notifies` (a batch with one class of 5 images), `test_classic_mode_never_calls_the_llm`; UI pages render with the new metrics; `test_seed_uploads_batch_and_fingerprints` (CLI on a tmp `data_dir`)
- [ ] **Step 2: Run** `uv run pytest -q tests/orchestrator tests/ui tests/cli` → FAIL
- [ ] **Step 3: Implement**, delete the Adult leftovers, then `grep -rniE "adult|income|fnlwgt|fairlearn" src tests config deploy scripts .github README.md` returns nothing
- [ ] **Step 4: Run the whole suite** in parallel groups: `tests/data tests/gate tests/shared tests/scripts` | `tests/training tests/release tests/serving` | `tests/qa` | `tests/orchestrator tests/ui tests/cli` → all pass
- [ ] **Step 5: Commit** `feat: wire the crop disease pipeline end to end`

### Task 10: First real run on PlantVillage

**Files:** none (configuration and results only); update `README.md` with the measured numbers

- [ ] **Step 1: Data and state outside iCloud**: run `uv run --group data python scripts/split_plantvillage.py` (writes to `data_dir`); set `AGENTOPS_STATE_DIR` outside `~/Desktop` in `.env`
- [ ] **Step 2: Seed and run, classic mode first**: `uv run agentops seed && uv run agentops run plantvillage/batch_1.tar --mode classic`. Expected: Data agent keeps ~37,865 images, 38 classes, 0 platform leaks; training finishes; status `waiting_approval` or `rejected` with the failed rules listed
- [ ] **Step 3: Record** accuracy, F1, min class recall + worst classes, ECE, training time per epoch, model size; if the gate rejects, report which rule and the numbers before changing any threshold (thresholds change only with the user's agreement)
- [ ] **Step 4: Approve and release** on minikube (`agentops decide <run> --approve --by <name>`), then `curl` `/predict` with one platform image; record latency
- [ ] **Step 5: Commit** `docs: first PlantVillage run results`
