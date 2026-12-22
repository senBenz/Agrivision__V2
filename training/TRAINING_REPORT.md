# Training report: crop disease classifier

What happened in the two training runs of 21 and 22 December 2026, why they differed, and where everything is. Every number here was measured: it comes from the run logs, the QA reports or the model registry.

## Summary

| | Run 1 | Run 2 |
|---|---|---|
| Date | 2026-12-21 | 2026-12-22 |
| Run id | `20261221-224115-8d24c6` | `20261222-150455-71bc5b` |
| Model | MobileNetV3 small, backbone frozen | MobileNetV3 small, **last 30 layers fine-tuned** |
| Test accuracy | 0.951 | **0.976** |
| Macro F1 | 0.941 | **0.968** |
| Weakest class (recall) | Tomato Early blight **0.581** | Corn Cercospora **0.852** |
| Behaviour tests | 10 of 11 | **11 of 11** |
| Gate decision | **rejected** | **low risk**: all 8 rules pass |
| Registry version | v1 | v2 |
| Status | rejected | approved and **deployed** on minikube (2026-12-22) |

The first model looked good overall (95%), but it recognised one tomato disease barely more than half the time, and it was slightly too sensitive to rotated photos. The gate rejected it. Letting the last 30 layers of the pretrained network adapt to leaves, with a smaller learning rate, fixed both problems.

## 1. The data (same for both runs)

- **Source:** Hugging Face `GVJahnavi/PlantVillage_dataset`, pinned to revision `b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc`. Its train and test parts are combined: 54,381 images, 38 classes (14 plants, diseased and healthy leaves).
- **Split script:** `scripts/split_plantvillage.py`
  - removed 287 exact duplicates, leaving 54,094 images;
  - put **30% aside for the platform** (16,229 images, never used for training);
  - left **70% for the pipeline** (37,865 images, one batch: `raw/plantvillage/batch_1.tar`).
  - Near-duplicate photos (same leaf flipped or rotated) always stay on the same side.
  - Every class sends between 29.8% and 30.3% of its images to the platform.
- **Data agent:**
  - kept all 37,865 images: none unreadable, too small or found in the platform set;
  - split them into train / validation / test (about 70 / 15 / 15%, by class, keeping near duplicates together);
  - saved dataset version **`00430e2804f8`**. Both runs used this exact version, so their results are directly comparable.

## 2. Run 1: frozen backbone (2026-12-21)

### Settings
Classic mode, the pipeline's default configuration:

| Setting | Value |
|---|---|
| Backbone | MobileNetV3 small, ImageNet weights, **all layers frozen** (only the new output layer learns) |
| Image size | 224 px |
| Learning rate | 0.001 |
| Epochs | 10 at most |
| Batch size | 32 |
| Dropout | 0.2 |
| Augmentation | random flip, rotation (±36°), brightness |
| Early stopping | validation loss, patience 3 |

### Epoch by epoch
| Epoch | Loss | Accuracy | Val loss | Val accuracy |
|---|---|---|---|---|
| 1 | 1.1463 | 0.7441 | 0.4460 | 0.8869 |
| 2 | 0.4384 | 0.8903 | 0.2811 | 0.9273 |
| 3 | 0.3283 | 0.9102 | 0.2584 | 0.9257 |
| 4 | 0.2771 | 0.9218 | 0.2157 | 0.9343 |
| 5 | 0.2454 | 0.9278 | 0.2034 | 0.9383 |
| 6 | 0.2257 | 0.9320 | 0.1693 | 0.9505 |
| 7 | 0.2067 | 0.9359 | 0.1601 | 0.9530 |
| 8 | 0.1966 | 0.9384 | 0.1884 | 0.9399 |
| 9 | 0.1863 | 0.9383 | **0.1500** | 0.9519 |
| 10 | 0.1783 | 0.9439 | 0.1531 | 0.9500 |

All 10 epochs ran. The best weights (epoch 9) were kept. Validation accuracy was still around 0.95 and the loss still slowly improving, so the frozen model had little room left to grow.

### Results on the test set
| Measure | Value |
|---|---|
| Accuracy | 0.9514 |
| Macro F1 | 0.9406 |
| Top-3 accuracy | 0.9954 |
| Weakest class recall | 0.581 |
| Calibration error (ECE) | 0.0219 |
| Behaviour tests | 10 passed, 1 failed |
| Drift | none |

**The 5 weakest classes, and what the model mistook them for:**

| Class | Recall | Test images | Mistaken for |
|---|---|---|---|
| Tomato Early blight | **0.581** | 105 | Septoria leaf spot (14), Late blight (8), Target spot (7) |
| Corn Cercospora (gray leaf spot) | 0.778 | 54 | Northern Leaf Blight (12) |
| Tomato Late blight | 0.860 | 200 | Potato Late blight (13), Early blight (4), Septoria (3) |
| Tomato Target spot | 0.871 | 147 | Tomato healthy (8), Spider mites (6), Septoria (1) |
| Potato healthy | 0.875 | 16 | Soybean healthy (1), Pepper healthy (1) |

**Failed behaviour test:** a 15° rotation (a phone held at an angle) changed **10.2%** of predictions. The limit is 10%.

### Gate decision: rejected
| Rule | Result |
|---|---|
| `model_tests_pass` (block) | **failed**: the rotation test |
| `weak_class_review` (review, recall ≥ 0.75) | **failed**: Tomato Early blight at 0.581 |
| all others | passed |

**What this showed:** a 95% overall accuracy hid a serious weakness. A farmer whose tomatoes have early blight would get the wrong answer more than 4 times in 10. The gate rules did their job. The thresholds were not changed.

### Resources
- Data agent 19.1 s, training 935.9 s (15.6 min, about 93 s per epoch), QA 26.7 s, total 16.4 min.
- Peak memory 2.2 GB, on the CPU of the Mac.
- Model file 4.6 MB.

## 3. Between the runs

### The decision
The three options were:
1. fine-tune the last 30 layers with more epochs;
2. switch to the larger MobileNetV3;
3. loosen the gate rules.

**Option 1 was chosen.** Option 3 was rejected because field photos will often be tilted.

**Why fine-tuning:** with a frozen backbone, the network can only reuse what it learned on ImageNet (everyday objects). Tomato Early blight, Septoria leaf spot and Target spot all look like brown spots on a leaf: telling them apart needs the deeper layers to learn leaf-specific details.

**Why a learning rate of 0.0001 instead of 0.001:** the unfrozen layers already know useful image features. Big steps could erase them. 0.0001 is the usual value for fine-tuning. The risk was slower learning for the new output layer, which did not turn out to be a problem.

### Code changes, each with a test (suite 173/173)
| Commit | Change |
|---|---|
| `24043e0` | `agentops run … --training-config '{…}'`: set training settings for one run. The other settings come from the default configuration; a wrong value is refused before anything runs. |
| `7cac89e` | One line per epoch while training (time, loss, accuracy, validation, learning rate), and the curves logged to MLflow, one point per epoch. The first attempt of run 2 trained silently, with nothing to show. |

### Incidents
1. **First attempt stopped on purpose** after 4 minutes, to add the progress lines. It was started again with the same settings.
2. **Disk full.** The second attempt failed in the Data agent: `No space left on device`, with only 1.3 GB free on the Mac.
   - **Cause:** the stopped attempt had left its extracted training images (1.2 GB) in the temporary folder. A stopped run does not clean up after itself.
   - **Fix:** that folder and 142 MB of test leftovers were deleted, giving 2.6 GB free, and the run was started again.
   - **Since then:** about 19 GB were free on the evening of 22 December. If space runs short again, `uv cache prune` can help (6.6 GB of cache at the time of the incident).

## 4. Run 2: fine-tuned backbone (2026-12-22)

### Settings
```
uv run agentops run plantvillage/batch_1.tar --mode classic \
  --training-config '{"fine_tune_layers": 30, "epochs": 20, "learning_rate": 1e-4}'
```

| Setting | Run 1 | Run 2 |
|---|---|---|
| Backbone layers that learn | 0 | **last 30** (BatchNormalization layers stay frozen) |
| Learning rate | 0.001 | **0.0001** |
| Epochs at most | 10 | **20** |
| Everything else | — | unchanged |

### Epoch by epoch
| Epoch | Time | Loss | Accuracy | Val loss | Val accuracy | Note |
|---|---|---|---|---|---|---|
| 1 | 70 s | 1.3383 | 0.6345 | 0.3813 | 0.8781 | |
| 2 | 71 s | 0.3459 | 0.8888 | 0.2862 | 0.9070 | |
| 3 | 70 s | 0.2278 | 0.9265 | 0.2227 | 0.9271 | |
| 4 | 73 s | 0.1709 | 0.9419 | 0.1600 | 0.9477 | above run 1 at the same epoch |
| 5 | 71 s | 0.1415 | 0.9527 | 0.1666 | 0.9461 | small dip |
| 6 | 72 s | 0.1118 | 0.9616 | 0.1768 | 0.9415 | second dip |
| 7 | 75 s | 0.0969 | 0.9671 | 0.1105 | 0.9623 | above run 1's best |
| 8 | 77 s | 0.0791 | 0.9723 | 0.1144 | 0.9634 | |
| 9 | 79 s | 0.0748 | 0.9733 | 0.0966 | 0.9683 | |
| 10 | 82 s | 0.0634 | 0.9784 | 0.0953 | 0.9690 | |
| 11 | 109 s | 0.0574 | 0.9799 | 0.0922 | 0.9722 | slow epoch (Mac, not the model) |
| 12 | 81 s | 0.0501 | 0.9810 | 0.0948 | 0.9708 | |
| 13 | 86 s | 0.0459 | 0.9834 | **0.0737** | **0.9762** | **best: these weights are kept** |
| 14 | 85 s | 0.0442 | 0.9843 | 0.0950 | 0.9685 | |
| 15 | 93 s | 0.0416 | 0.9858 | 0.0748 | 0.9757 | just short of epoch 13 |
| 16 | 90 s | 0.0328 | 0.9882 | 0.1023 | 0.9701 | early stop |

**How to read it:**
- **Validation dipped several times** (epochs 5–6, 12, 14) and recovered each time. That's ordinary noise between epochs. Early stopping waits 3 epochs before giving up, so these dips didn't end training too soon.
- **Training stopped after epoch 16** because the validation loss had not beaten epoch 13's for 3 epochs. The epoch 13 weights were restored.
- **The model started to memorise at the end.** Training accuracy reached 0.988 while validation stayed around 0.97, a gap that grew from 0 to 1.8 points. More epochs would not have helped.
- **The training accuracy column is lower than the validation one in early epochs.** That's normal: it's averaged over the whole epoch, and it's measured on images that are randomly flipped, rotated and brightened, while validation images are not.

### Results on the test set
| Measure | Run 1 | Run 2 | Gate rule |
|---|---|---|---|
| Accuracy | 0.9514 | **0.9760** | ≥ 0.90 |
| Macro F1 | 0.9406 | **0.9683** | ≥ 0.88 |
| Top-3 accuracy | 0.9954 | 0.9984 | — |
| Weakest class recall | 0.581 | **0.852** | ≥ 0.50 block, ≥ 0.75 review |
| Calibration error (ECE) | 0.0219 | **0.0081** | ≤ 0.10 |
| Behaviour tests | 10 of 11 | **11 of 11** | all pass |
| Drift | none | none | — |

**The 5 weakest classes, and what the model mistook them for:**

| Class | Recall (run 1 → run 2) | Test images | Mistaken for (run 2) |
|---|---|---|---|
| Corn Cercospora (gray leaf spot) | 0.778 → **0.852** | 54 | Northern Leaf Blight (8) |
| Tomato Early blight | 0.581 → **0.895** | 105 | Target spot (3), Late blight (3), Mosaic virus (1) |
| Tomato Late blight | 0.860 → **0.905** | 200 | Potato Late blight (10), Early blight (3), Apple scab (2) |
| Corn Northern Leaf Blight | → 0.922 | 103 | Cercospora (8) |
| Tomato Septoria leaf spot | → 0.930 | 186 | Target spot (4), Early blight (3), Late blight (2) |

**What improved:**
- **Tomato Early blight:** errors fell from 44 of 105 images to 11. Its confusion with Septoria leaf spot (14 errors before) disappeared entirely.
- **Rotation test:** now passes (limit 10%). The report only stores pass or fail, so the exact share is not known.
- **Calibration:** 3 times better. When the model says 90%, it is right about 90% of the time.

**What remains weakest:**
- **The two corn leaf diseases** are still confused with each other: 8 errors each way. They look very alike, both being long grey-brown lesions.
- **Tomato and potato late blight** (10 errors): it's the same pathogen, *Phytophthora infestans*, so the lesions really do look alike.

### Gate decision: low risk
All 8 rules pass:
- `min_accuracy`, `min_macro_f1`, `no_weak_class`, `weak_class_review`, `calibrated`, `model_tests_pass`;
- `no_regression` and `limited_drift`, which pass when there is nothing to compare with (no model in production yet).

The run then waited for a person to approve it: nothing is deployed automatically. The release is described in section 5.

### Resources
- Data agent 21.1 s, training 1,311.5 s (21.9 min, 70 to 109 s per epoch), QA 24.3 s, total 22.7 min.
- Peak memory 2.5 GB, on the CPU of the Mac.
- Model file 9.2 MB, up from 4.6 MB for run 1. The fine-tuned model is about twice as big, which hasn't been investigated yet.

## 5. Release of run 2 (2026-12-22)

SAAD AAQIL approved the run at 15:51 UTC. The model is **deployed on the local minikube cluster** since 21:17 UTC, as `localhost:5000/crop-disease:v2`.

| Step | Result | Time |
|---|---|---|
| Build the image and load it into minikube | ok | 20.6 s |
| Deploy the canary (1 pod) | ok | 16.7 s |
| Smoke test the canary (5 images) | ok, 399 ms (limit 500 ms) | 0.6 s |
| Promote to stable (3 pods) | ok | 16.4 s |
| Remove the canary | ok | 0.1 s |

After the release, the 3 stable pods were ready and the service's `/health` answered `{"status":"ok","version":2}`.

**Incident: the first release attempt did not finish.** Its log stops at 16:56 UTC, while the image was being loaded into minikube; the cause is not known. Nothing had been deployed, but the run stayed at "running", a status `agentops decide` refuses. The release was resumed in the evening:
- the image was copied into minikube directly (`docker save` piped into `docker load`), so the times above do not include that copy;
- a temporary script ran only the release step, with the approval already recorded. Nothing was retrained.

**To watch:** the smoke test took 399 ms of the 500 ms allowed. On a busy machine, a later release could go over the limit and be rolled back.

## 6. Next steps

1. **Resume interrupted releases:** add a command for it to `agentops`; today it needs a script.
2. **Check disk space** before the next run: about 2 GB is needed. The Mac had 1.4 GB free during training, and about 19 GB on the evening of 22 December.
3. **Possible improvements** for the corn and late blight confusions: more images of those classes, a larger backbone (MobileNetV3 large), or fine-tuning more layers.
4. **Compare with the from-scratch CNN** (`notebooks/imageClassifier.ipynb`) once it has been trained in Colab.

## Where everything is

| What | Where |
|---|---|
| Models (run 1, run 2) | `~/.local/share/crop-training/storage/registry/crop-disease/v1`, `v2` (`model.keras` + `metadata.json`) |
| QA reports | `~/.local/share/crop-training/storage/reports/qa/<run id>.json` |
| Gate decisions | `~/.local/share/crop-training/storage/reports/gate/<run id>.json` |
| Release report (run 2) | `~/.local/share/crop-training/storage/reports/release/<run id>.md` and `.json` |
| Dataset version `00430e2804f8` | `~/.local/share/crop-training/storage/datasets/plantvillage/` |
| MLflow runs and curves | `~/.local/share/crop-training/mlruns`. To view: `uv run mlflow ui`, then http://127.0.0.1:5000, experiment `crop-disease`. Per-epoch curves exist for run 2 only (added between the runs). |
| Pipeline run history | `~/.local/share/crop-training/runs.db`, or `uv run agentops status <run id>` |
| Gate rules | `config/gate_rules.yaml` |
| QA settings | `config/qa_config.yaml` |
