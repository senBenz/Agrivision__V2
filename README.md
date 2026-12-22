# 🌱 AgriVision AI

**Find crop diseases early, from photos of leaves.**

A farmer uploads up to 100 leaf photos. The system recognises the disease on each photo, works out how serious the situation is, writes a clear report, and sends an email alert when the risk is high.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-minikube-326CE5?logo=kubernetes&logoColor=white)

| 97.6% accuracy | 38 classes | 100 photos | 1 LLM call at most |
|:---:|:---:|:---:|:---:|
| on the PlantVillage test set | diseases and healthy leaves | analysed in about 6 seconds | per analysis, and it never sees a photo |

**Contents:** [Architecture](#architecture) · [How it works](#how-it-works) · [The model](#the-model) · [Get started](#get-started) · [Repository](#repository) · [Tests](#tests) · [Limits](#limits) · [Authors](#authors)

## Architecture

![System architecture: the model pipeline above the six layers of the platform](docs/images/architecture.png)

The project has two parts:

- **The model pipeline** (top) trains, tests, evaluates and deploys the classifier. Every model has a version, and none is deployed without passing the quality rules and a human approval.
- **The platform** (bottom) is what the farmer uses. It calls the deployed model.

| Layer | Component | Built with | Code |
|---|---|---|---|
| Presentation | Web / mobile app | Next.js, TypeScript, Tailwind | [`app-agrivision/`](agrivision/app-agrivision) |
| Processing | Temp image storage | MinIO | [`repository/s3_bucket.py`](agrivision/backend/src/backend/repository/s3_bucket.py) |
| | Batch processor, cleanup job | Python worker, Pillow | [`worker.py`](agrivision/backend/src/backend/worker.py), [`processing.py`](agrivision/backend/src/backend/services/processing.py) |
| AI | CNN classifier | TensorFlow, MobileNetV3 | [`training/`](training), [`classifier.py`](agrivision/backend/src/backend/services/classifier.py) |
| | LLM | Ollama, `qwen2.5:3b` | [`report.py`](agrivision/backend/src/backend/services/report.py) |
| Business logic | Decision engine | Rules in a YAML file | [`decision.py`](agrivision/backend/src/backend/services/decision.py), [`decision_rules.yaml`](agrivision/backend/config/decision_rules.yaml) |
| | Summary builder | Python | [`summary.py`](agrivision/backend/src/backend/services/summary.py) |
| Storage | Analysis results | PostgreSQL, no images | [`db.py`](agrivision/backend/src/backend/db.py) |
| Notification | Notification service | Email (SMTP) and the app | [`notification.py`](agrivision/backend/src/backend/services/notification.py) |

## How it works

1. **Upload.** The app sends the photos one by one. Unreadable files and duplicates are refused, with the reason.
2. **Temporary storage.** The photos wait in MinIO, and the analysis joins a queue in PostgreSQL.
3. **Classification.** The worker prepares the photos in batches. The model returns a disease and a confidence for each one.
4. **Decision.** Fixed rules, not the LLM, set the risk level:

   | Risk | When |
   |---|---|
   | 🔴 **High** | a severe disease on at least one photo, or the same disease on at least 3 photos and 20% of that crop's photos |
   | 🟠 **Medium** | any other disease |
   | ⚪ **No clear result** | more than half of the photos are unclear |
   | 🟢 **Low** | no disease on the clear photos |

   Below 80% confidence, a photo is "unclear", never a diagnosis.
5. **Report.** For high and medium risk, the LLM explains the totals in one call. It receives numbers only, never photos. Its text is checked, and replaced by a fixed text if it invents a disease or suggests a treatment.
6. **Alert.** When the risk is high, the farmer gets an email with the report, the photos, the diseases and the confidence. A failed email is tried again for 24 hours.
7. **Cleanup.** The photos are deleted. Copies of the high-risk ones are kept for 30 days, so that the report can show them.

## The model

```text
PlantVillage -> Training -> Testing -> Evaluation -> Human approval -> Deployment
                 MLflow     QA agent   quality gate                    Kubernetes, canary, rollback
```

| | Run 1 | Run 2 (deployed) |
|---|---|---|
| MobileNetV3 small | backbone frozen | last 30 layers fine-tuned |
| Test accuracy | 95.1% | **97.6%** |
| Macro F1 | 0.941 | **0.968** |
| Weakest class (recall) | 0.581 | **0.852** |
| Robustness tests | 10 of 11 | **11 of 11** |
| Quality gate | ❌ rejected | ✅ passed, then approved |

Run 1 looked good overall, but the pipeline found two problems. Turning a photo by 15° changed 10.2% of its answers (the limit is 10%), which blocked the release. It also missed 42% of the tomato early blight photos, which the gate flagged for human review. Fine-tuning fixed both.

30% of PlantVillage was set aside for the platform and never used for training. The demo photos come from there.

More: [pipeline guide](training/README.md) · [full training report](training/TRAINING_REPORT.md) · [notebooks](notebooks/README.md) (in French)

## Get started

You need Docker and the model image `localhost:5000/crop-disease:v2`. The image is not in this repository: the [training pipeline](training/README.md) builds it when a model is released.

```bash
git clone https://github.com/senBenz/Agrivision__V2.git
cd Agrivision__V2/agrivision
cp .env.example .env
docker compose up -d --build --wait
```

| Address | What |
|---|---|
| http://localhost:3000 | the app |
| http://localhost:8025 | test inbox, where the alert emails arrive by default |
| http://localhost:8001/docs | API documentation |
| http://localhost:9001 | MinIO console |

**LLM (optional):** install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`. Without it, the reports use a fixed text.

**Real emails (optional):** fill in the `SMTP_*` and `MAIL_FROM` lines in `agrivision/.env`. This file is never committed.

**Demo photos:** they need the PlantVillage split made by the training pipeline. From the `agrivision` folder:

```bash
python3 scripts/demo_photos.py --out ~/Desktop/demo-photos
```

It creates four sets: `healthy` (low risk), `outbreak` and `severe` (high risk), and `mixed` (100 photos). Details are in the [platform guide](agrivision/README.md).

## Repository

```text
agrivision/            the platform
  app-agrivision/      web app
  backend/             API and worker
  scripts/, tests/     demo photos, test of the whole platform
  docker-compose.yml   starts everything
training/              the model pipeline: data, training, QA, gate, release
notebooks/             the CNN written and explained step by step
docs/                  architecture image, design documents
```

## Tests

With the platform running and the default test inbox:

```bash
cd agrivision/backend
uv run pytest             # rules, API, worker, email
uv run pytest ../tests    # the whole platform, with real photos

cd ../app-agrivision
pnpm install && pnpm build && pnpm e2e    # the app in a browser, phone and desktop
```

⚠️ Do not run the whole-platform test with a real mail server: it would send alerts to made-up addresses.

## Limits

- **Field photos:** the model learned from PlantVillage, mostly single leaves on a plain background. Expect lower accuracy on photos taken in a field.
- **9 crops in practice:** apple, bell pepper, cherry, corn, grape, peach, potato, strawberry and tomato. For any other plant, the answer means nothing.
- **Risk rules:** the severe diseases and the outbreak limits are starting values, to be reviewed by a crop expert.
- **No login:** anyone who has the link of a report can read it.

AgriVision is an aid, not an expert diagnosis.

## Authors

- **Saad Aaqil** · [@senBenz](https://github.com/senBenz)
- **Oussama Hamdane** · [@hamdane1548](https://github.com/hamdane1548)
