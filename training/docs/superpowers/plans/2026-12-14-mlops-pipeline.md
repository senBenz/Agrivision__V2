# Multi-agent MLOps Pipeline Implementation Plan

> **For agentic workers:** executed natively (one engineer, one day). Steps use checkbox syntax for tracking.

**Goal:** Finish "Projet 4 : Concevoir le pipeline": a CI/CD-triggered multi-agent pipeline (Data → Training → QA → Quality gate + human approval → Release) that deploys a model to Kubernetes, with a tracking/approval UI, an agentic vs non-agentic comparison, and a LaTeX report.

**Architecture:** One Python 3.13 package `agentops` (src layout, managed by uv). Each agent is a sub-package that only receives its own tools and its own MinIO credentials; only `agents.release` knows about Kubernetes. Pure check functions are shared by two orchestrations: a LangGraph graph (agentic, LLM-assisted decisions, SQLite checkpoints, human approval via `interrupt`) and a plain Python script (classic). A FastAPI + Jinja2 UI reads run records and resumes paused runs.

**Tech Stack:** pandas 2, scikit-learn, MLflow (skinny client, server in Docker), MinIO (boto3), Fairlearn, Evidently, pytest, LangGraph, Ollama (`qwen2.5:3b`, optional with rule fallback), FastAPI, Docker, minikube/kubectl, GitHub Actions, LaTeX (tectonic).

**Spec:** `Projet4 Pipeline MLOps MultiAgents.pdf` (course brief) and the decisions in this file.

## Global Constraints

- Only the Release agent may modify the cluster, and only after a human approval recorded by the UI (or the GitHub `production` environment in CI). The gate can reject on its own; it can never deploy.
- Every agent failure stops the run (status `failed`) and emits a notification (run record + log + optional webhook).
- Model registry lives in MinIO: `registry/<model>/v<N>/` with `model.joblib` and `metadata.json` (dataset hash, git commit, metrics, author); `registry/<model>/production.json` points at the live version.
- Datasets are versioned by SHA-256 of the cleaned CSV: `datasets/<name>/<hash>/{train,test}.csv` + `manifest.json`.
- Training is reproducible: `random_state=42` everywhere, dependencies locked by `uv.lock`.
- Dataset: Adult Income (48,842 rows, sensitive columns `sex`, `race`, target `income` = `>50K`).
- The UI is plain server-rendered HTML with one hand-written stylesheet; no JS framework.
- Every piece of storage goes through the `Storage` protocol so tests and CI run without MinIO (`LocalStorage`).

## Review Focus

- A raw batch with a missing required column must fail the Data agent with a clear message, not crash later.
- An LLM answer that is invalid JSON or proposes an action outside the allowlist must fall back to the rule-based plan.
- QA on the first model ever (no production pointer) must pass the regression check as "no baseline".
- Approving or rejecting a run that is not waiting for approval must be refused by the UI.
- A failed canary must leave the stable deployment untouched and the production pointer unchanged.

## Tasks

- [ ] 1. Restructure repo into `src/agentops` (git mv to keep history), single uv project, fix `.gitignore`, drop ZenML.
- [ ] 2. Shared: settings, `Storage` (S3 + local), registry, notifications, LLM client with fallback, run store.
- [ ] 3. Data agent: schema check, profile, cleaning plan (LLM or rules), versioning by hash.
- [ ] 4. Training agent: sklearn pipeline, MLflow logging, registry write.
- [ ] 5. QA agent: loaders, noise-robustness test, report builder, LLM-proposed qa_config.
- [ ] 6. Quality gate: YAML rules, engine, decision record.
- [ ] 7. Release agent: serving image, canary on minikube, smoke test, promote/rollback, report.
- [ ] 8. Orchestration: LangGraph graph + classic script, CLI entry points.
- [ ] 9. UI: runs list, run detail, start run, approve/reject.
- [ ] 10. Infra: docker-compose (MinIO + per-agent users/policies, MLflow), k8s manifests, CI workflow.
- [ ] 11. Experiments: agentic vs classic on clean / corrupted / biased / drifted batches.
- [ ] 12. Report (LaTeX → PDF), README.
