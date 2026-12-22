# Crop disease training pipeline

Trains, checks and deploys the crop disease classifier used by the crop monitoring system.
Adapted from AgentOps (multi-agent MLOps pipeline): five specialised agents prepare the images,
train a TensorFlow model, validate it and deploy it on Kubernetes, with declarative promotion rules
and a human approval before production.

```
PlantVillage split (70% pipeline batch / 30% platform, never trained on)
  -> Data agent      image checks, platform images removed, train/validation/test 70/15/15, SHA-256 version
  -> Training agent  Keras transfer learning (MobileNetV3 by default), MLflow, registry in MinIO
  -> QA agent        accuracy, macro F1, worst-class recall, calibration, non-regression vs production,
                     drift of image statistics, behaviour tests (mirrored, darker, noisy, blurred, tilted)
  -> Quality gate    rules in config/gate_rules.yaml (no LLM): reject, or rate low/high risk
  -> Human approval  web interface or GitHub "production" environment
  -> Release agent   TensorFlow serving image, canary on Kubernetes, smoke test, promote or roll back
```

Each agent has its own MinIO user and policy (`deploy/minio/policies/`); only the Release agent
has Kubernetes access, and it refuses to run without a recorded approval. The agents consult a
local LLM (Ollama, `qwen2.5:3b`) for their decisions; every answer is validated and replaced by a
fixed rule when invalid. The same steps also run as a classic script without LLM.

## Run it

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/); Docker and minikube for deployment;
Ollama for the agentic mode (`ollama pull qwen2.5:3b`), optional.

Keep the dataset and the run state **outside iCloud-synced folders** (`~/Desktop`, `~/Documents`):
iCloud hides files in them, and Python then stops finding installed packages. Defaults:
data in `~/datasets/plantvillage` (`AGENTOPS_DATA_DIR`); set `AGENTOPS_STATE_DIR` in `.env`.

```bash
uv sync
uv run pytest                       # unit and integration tests (synthetic images, no download)

# the dataset: PlantVillage from Hugging Face, split once (fixed seed and revision)
uv run --group data python scripts/split_plantvillage.py

# 1. local mode: storage in AGENTOPS_STATE_DIR, no external service
uv run agentops seed                # pipeline batch + platform fingerprints -> raw bucket
uv run agentops run plantvillage/batch_1.tar --mode classic
uv run agentops ui                  # http://127.0.0.1:8501: follow the run, approve or reject

# 2. full platform: MinIO with one user per agent, MLflow, minikube
cp .env.example .env                # then change the secrets
docker compose up -d                # MinIO :9000 (console :9001), MLflow :5001
minikube start --memory 6g          # TensorFlow pods need ~0.5-1.5 GB each
uv run agentops seed && uv run agentops ui
```

From the command line, a paused run is approved with
`uv run agentops decide <run id> --approve --by "Your name"`.

## Check a deployment

After approval, the model runs in the `agentops` namespace behind the `crop-disease` service.

```bash
kubectl -n agentops get deploy,svc,pods
kubectl -n agentops port-forward svc/crop-disease 8080:80

curl localhost:8080/health          # {"status":"ok","version":1}
curl localhost:8080/version         # model, metrics, classes, dataset version, git commit
curl -X POST localhost:8080/predict -H 'Content-Type: application/json' \
  -d "{\"images\": [\"$(base64 -i leaf.jpg)\"]}"
# {"model_version":1,"predictions":[{"label":"29_Tomato_Early_blight","confidence":0.97,"top3":[...]}]}
```

`/predict` takes 1 to 100 base64 images (JPEG or PNG, any size: they are resized to the model's
input). A bad image is a 422 naming its index.

## Layout

| Path | Content |
|---|---|
| `scripts/split_plantvillage.py` | PlantVillage download, de-duplication, 70/30 split |
| `src/agentops/agents/{data,training,qa,release}` | the agents (`data/images.py`: fingerprints, splits, archives, model input) |
| `src/agentops/gate` | quality gate engine |
| `src/agentops/orchestrator/pipeline.py` | LangGraph (agentic) and sequential (classic) orchestration |
| `src/agentops/shared` | contracts, settings, storage, registry (`.keras` models), LLM client, run store |
| `src/agentops/ui` | web interface |
| `src/agentops/serving` | model API and Dockerfile used by the release agent |
| `config/` | `gate_rules.yaml`, `qa_config.yaml` |
| `deploy/` | Kubernetes manifests, MinIO policies |

## CI/CD

`.github/workflows/pipeline.yml`: tests on every push and pull request. The pipeline (download,
training, QA, gate) and the release (after a reviewer of the `production` environment approves)
run only when started by hand.

## Data

PlantVillage, Hugging Face `GVJahnavi/PlantVillage_dataset` (revision pinned in the split script):
54,381 colour leaf images, 38 classes. After removing 287 exact copies, 54,094 images: 37,865 for
the pipeline and 16,229 kept for the crop monitoring platform (30% of every class), never trained on.
The Data agent refuses any platform image it finds in a batch.

Full account of both training runs (settings, every epoch, per-class results, incidents, next steps): [TRAINING_REPORT.md](TRAINING_REPORT.md).

## First run (2026-12-21, classic mode, CPU, MobileNetV3 small frozen, 10 epochs)

| Step | Result |
|---|---|
| Data agent | 37,865 of 37,865 images kept, 38 classes, 0 platform images, 19 s |
| Training | 15.6 min (10 epochs, validation accuracy still rising), model 4.6 MB |
| Test split | accuracy 0.951, macro F1 0.941, top-3 0.995, calibration error 0.022 |
| Weakest classes (recall) | Tomato Early blight 0.58 (taken for Septoria, Late blight, Target spot), Corn Cercospora 0.78 (taken for Northern Leaf Blight), Tomato Late blight 0.86 |
| Behaviour tests | 10 of 11 passed; 15° rotation changed 10.2% of predictions (limit 10%) |
| Gate | **rejected**: `model_tests_pass` (block) and `weak_class_review` (review) |

The rules worked as intended: overall accuracy alone would have hidden that one tomato disease is
recognised barely more than half the time. Peak memory of the run: 2.2 GB.

## Second run (2026-12-22, classic mode, CPU, MobileNetV3 small, last 30 layers fine-tuned)

Settings: `--training-config '{"fine_tune_layers": 30, "epochs": 20, "learning_rate": 1e-4}'`.

| Step | Run 1 (frozen) | Run 2 (fine-tuned) |
|---|---|---|
| Training | 10 epochs, 15.6 min | early stop after 16 epochs (best: 13), 21.9 min |
| Test accuracy | 0.951 | **0.976** |
| Macro F1 | 0.941 | **0.968** |
| Top-3 accuracy | 0.995 | 0.998 |
| Calibration error | 0.022 | 0.008 |
| Weakest class (recall) | Tomato Early blight 0.58 | Corn Cercospora 0.85 (Tomato Early blight 0.90) |
| Behaviour tests | 10 of 11 (rotation 10.2%) | 11 of 11 |
| Gate | rejected | **low risk**, all 8 rules pass; approved and deployed on minikube |

Peak memory of the run: 2.5 GB.

## Authors

Saad Aaqil.
hamdane1548
