# Crop Disease Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A farmer uploads up to 100 leaf photos and gets a report; when the risk is high, the report is also emailed with the photos.

**Architecture:** Next.js talks to one FastAPI backend. Photos go to MinIO; analyses, results and the job queue go to PostgreSQL. A worker (same code as the backend) calls the released model image, applies the rules, writes the report, notifies and cleans up.

**Tech Stack:** Python 3.13, FastAPI, SQLAlchemy 2 + psycopg 3, boto3, Pillow, httpx, pytest; Next.js 16, Tailwind 4, Playwright; Docker Compose, MinIO, PostgreSQL 17, Mailpit, Ollama.

**Spec:** `docs/superpowers/specs/2026-12-22-crop-platform-design.md`

## Global Constraints

- Branch `feat/platform`. All code under `agrivision/`. Do not touch `training/`, `src/image_classifier/setup.ipynb` or `training/.venv 2/`.
- MinIO only, no AWS. Bucket `bucket-agrivision`, private; prefixes `tmp/<analysis id>/` (expires after 1 day) and `high-risk/<analysis id>/` (30 days).
- At most 100 photos per analysis. JPEG, PNG, WebP; at most 10 MB; at least 224 px per side; at most 40 megapixels.
- The LLM is called at most once per analysis and receives totals only: no photos, file names, names, emails or phone numbers.
- Every number and risk level shown comes from the rules, never from the LLM.
- Thresholds live in `agrivision/backend/config/decision_rules.yaml`: confidence 0.80, outbreak 3 photos and 0.20.
- No login. App text in English. Existing look kept.
- Python environment outside iCloud: `export UV_PROJECT_ENVIRONMENT=~/.venvs/agrivision-backend` before every `uv` command.
- Before writing Next.js code, read the matching guide in `node_modules/next/dist/docs/` (required by `app-agrivision/AGENTS.md`).
- Backend tests: from `agrivision/backend`, `uv run pytest -q`. They need `docker compose up -d postgres minio`.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. **iPhone HEIC photo:** refused with "HEIC photos are not supported. Use JPEG, PNG or WebP.", not a generic error (Task 2).
2. **Same photo added twice:** the second is refused as "Already added", so copies cannot create a false outbreak (Task 2).
3. **Start pressed twice, or a photo sent after start:** one job only; the late photo gets a 409 (Task 2).
4. **No usable photo:** start answers 409 "Add at least one usable photo", and no empty report is made (Task 2).
5. **Worker killed in the middle of a job:** another worker takes the job after the 10-minute lease, with no duplicate results or email (Task 6).

## File map

Under `agrivision/backend/src/backend/` unless stated:

| File | Responsibility |
|---|---|
| `Settings.py` (modify) | all settings |
| `db.py` | engine, sessions, the three tables |
| `repository/s3_bucket.py` (rewrite) | `PhotoStore`: MinIO access and expiry rules |
| `repository/analyses.py` | database operations, including the queue |
| `services/validation/image_validator.py` (rewrite) | accept or refuse one photo |
| `services/processing.py` | rotation, batches, kept copies |
| `services/classifier.py` | model API client |
| `services/labels.py`, `config/labels.yaml` | model label to crop and disease |
| `services/decision.py`, `config/decision_rules.yaml` | rules |
| `services/summary.py` | totals |
| `services/report.py` | LLM call and template |
| `services/notification.py` | email |
| `api/router/analyses.py` (replaces `Images.py`) | the five routes |
| `worker.py` | runs the steps |
| `agrivision/docker-compose.yml`, `.env.example`, two `Dockerfile`s | the stack |
| `app-agrivision/lib/api.ts`, `components/upload/`, `components/report/`, `app/analysis/[token]/page.tsx` | screens |

---

### Task 1: Stack, settings, database and storage

**Files:** Create `docker-compose.yml` (currently empty), `.env.example`, `backend/Dockerfile`, `db.py`, `tests/conftest.py`, `tests/test_storage.py`, `tests/test_db.py`. Modify `pyproject.toml`, `Settings.py`, `main.py`, `repository/s3_bucket.py`.

**Interfaces, produces:**
- `Settings`: existing fields, plus `MODEL_URL`, `OLLAMA_URL`, `LLM_MODEL="qwen2.5:3b"`, `SMTP_HOST`, `SMTP_PORT=1025`, `SMTP_USER=""`, `SMTP_PASSWORD=""`, `MAIL_FROM`, `PUBLIC_URL="http://localhost:3000"`.
- `db.py`: `make_engine(url) -> Engine`, `create_tables(engine)`, and:
  - `Analysis(id: UUID, token: str unique, email, name|None, phone|None, state, risk|None, summary: JSONB|None, report: JSONB|None, model_version: int|None, error|None, created_at, finished_at|None, notified_at|None)`
  - `Photo(id: UUID, analysis_id, position: int, filename, sha256, tmp_key|None, refused_reason|None, label|None, confidence: float|None, top3: JSONB|None, status|None, kept_key|None, kept_until|None)`; unique `(analysis_id, sha256)` where `refused_reason IS NULL`
  - `Job(id, analysis_id unique, attempts=0, locked_until|None, done=False)`
- `PhotoStore(settings)`: `ensure_bucket()`, `put(key, data, content_type)`, `get(key) -> bytes` (raises `PhotoMissing`), `delete_prefix(prefix)`, `list(prefix) -> list[str]`.

- [ ] **Step 1: Dependencies.** Add `sqlalchemy>=2`, `psycopg[binary]>=3.2`, `httpx`, `pyyaml`, `python-multipart`, `pydantic-settings`, `email-validator`; dev group `pytest`. Move `zenml` to a dependency group named `pipeline`: no backend code imports it, and it makes the image much bigger.
- [ ] **Step 2: Compose file.** Host ports bound to 127.0.0.1:

| Service | Image | Port |
|---|---|---|
| `postgres` | `postgres:17-alpine` | 55432 |
| `minio` | `pgsty/minio:latest` | 9000, console 9001 |
| `mailpit` | `axllent/mailpit` | 1025, web 8025 |
| `model` | `localhost:5000/crop-disease:v2` (`pull_policy: never`, memory limit 1536m) | 8002 |
| `api` | `backend/Dockerfile`, `uvicorn backend.main:app` | 8001 |
| `worker` | same image, `python -m backend.worker` | none |

  Named volumes for PostgreSQL and MinIO; a healthcheck on each service except the worker; `api` and `worker` wait for healthy dependencies. `OLLAMA_URL=http://host.docker.internal:11434`. `.env.example` holds local development values only.
- [ ] **Step 3: Failing tests.** `conftest.py` uses a separate database `agrivision_test` and a bucket `test-<uuid>`, removed afterwards.

```python
def test_put_get_delete_prefix(store):
    store.put("tmp/a/1.jpg", b"x", "image/jpeg"); store.put("tmp/b/1.jpg", b"y", "image/jpeg")
    store.delete_prefix("tmp/a/")
    assert store.list("tmp/") == ["tmp/b/1.jpg"]
    with pytest.raises(PhotoMissing): store.get("tmp/a/1.jpg")

def test_expiry_rules(store):
    assert store.expiry_days() == {"tmp/": 1, "high-risk/": 30}

def test_ensure_bucket_twice(store): store.ensure_bucket(); store.ensure_bucket()

def test_same_photo_once_per_analysis(session, analysis):  # second insert raises IntegrityError
```

- [ ] **Step 4: Run** `uv run pytest -q tests/test_storage.py tests/test_db.py`. Expected: FAIL (names not defined).
- [ ] **Step 5: Implement.** Add `PhotoStore.expiry_days() -> dict[str, int]`, read back from MinIO. `main.py` calls `create_tables` and `ensure_bucket` in the FastAPI lifespan and adds `GET /health`. Remove the test upload to `/Users/mac/Documents/...` and the hard-coded user folder.
- [ ] **Step 6: Run tests.** Expected: PASS. Then `docker compose up -d --build postgres minio mailpit model api` and `curl -f localhost:8001/health localhost:8002/health`: both answer 200.
- [ ] **Step 7: Commit** `feat(platform): compose stack, database and MinIO storage`.

### Task 2: Upload API

**Files:** Create `repository/analyses.py`, `api/router/analyses.py`, `tests/test_validator.py`, `tests/test_api.py`. Rewrite `services/validation/image_validator.py`. Modify `factory/app_factory.py`. Delete `api/router/Images.py`, `schemas/Images.py`.

**Interfaces**
- Consumes: Task 1.
- Produces:
  - `check_photo(filename: str, data: bytes) -> str | None`: the refusal message, or None. The type comes from the content, not the name.
  - `AnalysisRepo(session)`: `create(email, name, phone) -> Analysis`, `by_token(token) -> Analysis | None`, `add_photo(analysis, filename, data, refused) -> Photo`, `queue(analysis) -> None`.
  - Routes:

| Route | Success | Errors |
|---|---|---|
| `POST /analyses` JSON `{email, name?, phone?}` | 201 `{token}` | 422 bad email |
| `POST /analyses/{token}/images`, multipart field `image` | 201 `{id, filename, refused_reason}` | 409 already started, 409 already 100 photos |
| `POST /analyses/{token}/start` | 202 `{state}` | 409 no usable photo |
| `GET /analyses/{token}` | 200 `{state, done, total, risk, summary, report, photos, model_version, error}` | 404 |
| `GET /analyses/{token}/images/{id}` | the JPEG | 404 not kept, 410 expired |

- [ ] **Step 1: Failing tests** with exact refusal messages:

```python
@pytest.mark.parametrize("name,data,message", [
    ("a.jpg", jpeg(256, 256), None), ("a.png", png(224, 224), None), ("a.webp", webp(256, 256), None),
    ("phone.jpg", jpeg(8064, 4900), None),                       # 39.5 MP, wider than the old 4096 limit
    ("a.jpg", jpeg(223, 300), "Too small: at least 224 pixels per side."),
    ("a.jpg", jpeg(8000, 5100), "Too large: at most 40 megapixels."),
    ("a.jpg", b"\0" * (10 * 1024 * 1024 + 1), "Over 10 MB."),
    ("a.jpg", b"", "Empty file."), ("a.jpg", b"hello", "Not a readable photo."),
    ("a.jpg", jpeg(256, 256)[:2000], "Not a readable photo."),   # cut-off file
    ("IMG_1.HEIC", HEIC_HEADER, "HEIC photos are not supported. Use JPEG, PNG or WebP."),
    ("a.gif", gif(256, 256), "Not supported. Use JPEG, PNG or WebP."),
])
def test_check_photo(name, data, message): assert check_photo(name, data) == message
```

  API tests: `test_upload_stores_photo_in_tmp`, `test_refused_photo_is_listed_not_stored`, `test_duplicate_is_refused` (reason `"Already added."`), `test_101st_photo_is_409`, `test_photo_after_start_is_409`, `test_start_twice_creates_one_job` (202 both times), `test_start_without_usable_photo_is_409` (detail `"Add at least one usable photo."`), `test_unknown_token_is_404`, `test_email_is_never_in_get_response`.
- [ ] **Step 2: Run** `uv run pytest -q tests/test_validator.py tests/test_api.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** Token: `secrets.token_urlsafe(32)`. Check size before decoding and pixel count before `load()`. Lock the analysis row (`SELECT ... FOR UPDATE`) when adding a photo or starting, so the 100 limit and the single job hold under parallel requests. Read at most 10 MB + 1 byte of each upload.
- [ ] **Step 4: Run tests.** Expected: PASS. Then send a real platform photo with `curl -F image=@...` to the Compose `api`: 201.
- [ ] **Step 5: Commit** `feat(platform): upload API with one request per photo`.

### Task 3: Photo preparation and model client

**Files:** Create `services/processing.py`, `services/classifier.py`, `services/labels.py`, `config/labels.yaml`, `tests/test_processing.py`, `tests/test_classifier.py`, `tests/test_labels.py`.

**Interfaces, produces:**
- `upright(data: bytes) -> bytes`: unchanged bytes when there is no EXIF rotation, otherwise a rotated JPEG at quality 95.
- `batches(items: list[tuple[UUID, bytes]], max_count=16, max_bytes=20_000_000) -> Iterator[list[tuple[UUID, bytes]]]`
- `kept_copy(data: bytes) -> bytes`: JPEG, longest side at most 1024, no metadata.
- `Prediction(label: str, confidence: float, top3: list[dict])`; `ModelClient(url, transport=None).predict(images: list[bytes]) -> tuple[int, list[Prediction]]` (model version first); raises `ModelUnavailable`.
- `Label(crop: str, disease: str | None)`; `label_for(model_label: str) -> Label`. `disease` is None for healthy.

- [ ] **Step 1: Failing tests:** `test_upright_rotates_orientation_6` (a 300x200 photo becomes 200x300), `test_upright_leaves_normal_photo_untouched`, `test_batches_respect_count_and_bytes` (100 small items give 7 batches; one oversized item is alone in its batch), `test_kept_copy_is_small_and_has_no_gps`, `test_predict_parses_answer`, `test_predict_raises_on_500_timeout_or_wrong_count`, `test_all_38_model_labels_are_mapped` (the 38 names copied into the test from `~/datasets/plantvillage/classes.json`; exactly 12 healthy), `test_label_names`:

```python
assert label_for("30_Tomato_Late_blight") == Label("Tomato", "Late blight")
assert label_for("35_Tomato_Tomato_Yellow_Leaf_Curl_Virus") == Label("Tomato", "Yellow leaf curl virus")
assert label_for("10_Corn_maize_healthy") == Label("Corn", None)
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `labels.yaml` has one entry per label: `{crop, disease}`. Model timeout 60 s.
- [ ] **Step 4: Run tests.** Expected: PASS. Then call `ModelClient("http://localhost:8002")` on 5 platform photos: version 2 and 5 predictions.
- [ ] **Step 5: Commit** `feat(platform): photo preparation and model client`.

### Task 4: Decision engine and summary

**Files:** Create `services/decision.py`, `services/summary.py`, `config/decision_rules.yaml`, `tests/test_decision.py`, `tests/test_summary.py`.

**Interfaces**
- Consumes: `Prediction`, `Label`, `label_for`.
- Produces:
  - `Rules(min_confidence, outbreak_photos, outbreak_share, severe: list[str])`, `load_rules(path) -> Rules`
  - `PhotoResult(photo_id, crop, disease|None, confidence, status: "healthy"|"diseased"|"uncertain", severe: bool)`
  - `Decision(risk: "high"|"medium"|"uncertain"|"low", photos: list[PhotoResult], alerts: list[Alert], high_risk_ids: list[UUID])`; `Alert(kind: "severe"|"outbreak", crop, disease, photos: int, share: float)`
  - `decide(predictions: list[tuple[UUID, Prediction]], rules) -> Decision`
  - `build_summary(decision, refused: int) -> dict` with keys `total, healthy, diseased, uncertain, refused, risk, diseases, alerts, check_again`; `diseases` is a list of `{crop, disease, photos, share, average_confidence}`, most photos first; `check_again` counts uncertain photos whose likely disease is severe.

`severe` holds the model labels of: potato late blight, tomato late blight, citrus greening, tomato yellow leaf curl virus, tomato mosaic virus.

- [ ] **Step 1: Failing tests.** `p(label, confidence, n)` makes n predictions.

```python
@pytest.mark.parametrize("photos,risk", [
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .97, 1), "high"),   # severe, one photo is enough
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .80, 1), "high"),   # exactly at the limit
    (p(HEALTHY, .95, 49) + p(LATE_BLIGHT, .79, 1), "low"),    # uncertain, not an alert
    (p(HEALTHY, .95, 12) + p(LEAF_MOLD, .9, 3), "high"),      # 3 of 15 = 20%
    (p(HEALTHY, .95, 13) + p(LEAF_MOLD, .9, 3), "medium"),    # 18.75%
    (p(HEALTHY, .95, 2) + p(LEAF_MOLD, .9, 2), "medium"),     # 50% but only 2 photos
    (p(CORN_HEALTHY, .95, 90) + p(LEAF_MOLD, .9, 3), "high"), # share is per crop: 3 of 3 tomatoes
    (p(HEALTHY, .5, 6) + p(HEALTHY, .95, 4), "uncertain"),    # more than half
    (p(HEALTHY, .5, 5) + p(HEALTHY, .95, 5), "low"),          # exactly half
    (p(HEALTHY, .5, 8) + p(LEAF_MOLD, .9, 1), "medium"),      # diseased wins over uncertain
])
def test_risk(photos, risk): assert decide(photos, RULES).risk == risk
```

  Also `test_high_risk_ids_are_only_the_photos_behind_an_alert`, `test_uncertain_severe_photo_is_in_check_again`, `test_summary_totals_add_up` (total = healthy + diseased + uncertain + refused), `test_outbreak_share_ignores_uncertain_photos`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** as pure functions: no database, network or clock.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(platform): decision rules and summary`.

### Task 5: Report

**Files:** Create `services/report.py`, `tests/test_report.py`.

**Interfaces, produces:** `Report(explanation: str, next_steps: list[str], written_by: "llm"|"template")`; `write_report(summary: dict, llm: LlmClient | None) -> Report`; `LlmClient(url, model, timeout=90, transport=None).ask_json(system, prompt) -> dict | None`, which never raises (same behaviour as `training/src/agentops/shared/llm.py`).

- [ ] **Step 1: Failing tests:** `test_llm_text_is_used_when_valid`; `test_template_when_llm_is_down`; `test_template_when_answer_is_invalid` for each of: missing key, more than 5 steps, empty text, over 1200 characters, **any digit** (numbers belong to the rules, and this also blocks dosages); `test_llm_is_called_once`; `test_prompt_is_the_summary_only`; `test_template_covers_every_risk_level`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** The prompt asks for JSON `{"explanation", "next_steps"}`, simple English, no numbers, no product names, and advice to have a local expert confirm. The template names the alerts and gives general steps per risk level (separate suspect plants, check neighbouring plants, ask an expert; for uncertain photos: retake one leaf, close up, in daylight).
- [ ] **Step 4: Run tests.** Expected: PASS. Then run the real `qwen2.5:3b` on 5 different summaries and note how many answers are valid. If fewer than 4, improve the prompt, not the checks.
- [ ] **Step 5: Commit** `feat(platform): report from the LLM with a template fallback`.

### Task 6: Worker, notification and cleanup

**Files:** Create `services/notification.py`, `worker.py`, `tests/test_notification.py`, `tests/test_worker.py`. Modify `repository/analyses.py`, `docker-compose.yml` (add `worker`).

**Interfaces**
- Consumes: everything above.
- Produces:
  - `send_alert(settings, analysis, summary, report, photos: list[tuple[str, str, float, bytes]]) -> None`; each photo is (crop, disease, confidence, JPEG).
  - `AnalysisRepo.claim_job(now) -> Job | None`: `FOR UPDATE SKIP LOCKED`, 10-minute lease, adds 1 to `attempts`.
  - `Worker(session_factory, store, model, llm, mailer, rules).run_once() -> bool`

- [ ] **Step 1: Failing email tests:** `test_email_contains_report_and_inline_photos` (HTML part with `cid:` images, plus a plain-text part, risk, totals, explanation, disease and confidence per photo, and the link), `test_at_most_5_photos_highest_confidence_first`, `test_names_are_html_escaped` (name `<script>`).
- [ ] **Step 2: Failing worker tests** with fake model, LLM and mailer, real PostgreSQL and MinIO:
  - `test_high_risk_run`: state `done`, one email, `tmp/` empty, only high-risk copies kept, `kept_until` = now + 30 days, model version saved
  - `test_low_risk_run_sends_no_email_and_keeps_no_photo`
  - `test_model_down_three_times_fails_and_deletes_photos`: state `failed`, error `"The analysis could not be completed. Please try again."`, `tmp/` empty
  - `test_mail_server_down_still_finishes_and_cleans_up`
  - `test_retry_after_email_does_not_send_twice`
  - `test_killed_worker_job_is_taken_after_the_lease`, and not before it
  - `test_two_workers_never_take_the_same_job`
  - `test_photo_missing_from_storage_is_listed_as_refused` (reason `"Photo no longer available."`)
- [ ] **Step 3: Run them.** Expected: FAIL.
- [ ] **Step 4: Implement.** Order: predict (save results after each batch, which drives `done`/`total`), decide, summarise, save kept copies, write the report, save, notify, clean up, mark done. A photo that already has a result is not predicted again. The email is tried 3 times inside the step; `notified_at` is saved right after sending. The loop polls every second and finishes the current job on SIGTERM.
- [ ] **Step 5: Run the whole suite.** Expected: PASS. Then on Compose, send 20 platform photos including one late blight with `curl`: the report is ready and the email with its photos is visible at http://localhost:8025.
- [ ] **Step 6: Commit** `feat(platform): worker, alert email and cleanup`.

### Task 7: Upload and progress screens

**Files:** Create `lib/api.ts`, `components/upload/UploadPanel.tsx`, `components/upload/PhotoList.tsx`, `app/analysis/[token]/page.tsx`, `components/report/Progress.tsx`, `app-agrivision/Dockerfile`, `playwright.config.ts`, `e2e/journey.spec.ts`. Modify `app/(public)/page.tsx`, `app/layout.tsx`, `next.config.ts`, `docker-compose.yml` (add `web`, port 3000).

**Interfaces, produces:** `lib/api.ts`: `createAnalysis`, `uploadPhoto`, `startAnalysis`, `getAnalysis(token): Promise<AnalysisView>`, with types matching the Task 2 routes. The browser calls `/api/*`, rewritten to `BACKEND_URL`, so no CORS setup is needed.

- [ ] **Step 1: Failing browser tests** (Playwright, phone 390x844 and desktop 1280x800): `upload shows each photo and lets me remove it`, `email is required`, `a refused photo shows its reason and the others continue`, `only 100 photos are accepted, with a message`, `progress page updates and then shows the report`.
- [ ] **Step 2: Run** `pnpm exec playwright test` against Compose. Expected: FAIL.
- [ ] **Step 3: Implement.** Keep the hero. Replace the static box with drag and drop, a file picker and a "Take a photo" input (`capture="environment"`). Text becomes "JPEG, PNG or WebP, up to 10 MB each, 100 photos at most". Email required, name and phone optional, button "Analyse my photos". Upload 4 photos at a time; a network failure is retried twice, then shows a "Retry" button. "Get Started" scrolls to the form. Page title "AgriVision AI". Poll every 2 seconds and stop at `done` or `failed`.
- [ ] **Step 4: Run** the browser tests, `pnpm lint` and `pnpm build`. Expected: PASS, no lint errors.
- [ ] **Step 5: Commit** `feat(web): photo upload and progress`.

### Task 8: Report screen

**Files:** Create `components/report/ReportView.tsx`, `components/report/PhotoTable.tsx`. Modify `app/analysis/[token]/page.tsx`, `e2e/journey.spec.ts`.

**Interfaces, consumes:** `AnalysisView` from Task 7.

- [ ] **Step 1: Failing browser tests:** `high risk shows the alert, photos, disease and confidence`, `low risk shows no alert`, `uncertain photos say "Take another photo" and never state the disease as certain`, `an expired photo says "Photo expired"`, `a failed analysis shows the message and a link to start again`, `refused photos are listed with the reason`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** in the order of the spec's sketch: alert banner, totals, high-risk photos, "Check again", explanation and next steps, table of all photos, model version, and "This is an aid, not an expert diagnosis." The risk level is written in words, not shown by colour alone.
- [ ] **Step 4: Run** browser tests, lint and build. Expected: PASS. Look at screenshots of all four risk levels at both sizes.
- [ ] **Step 5: Commit** `feat(web): analysis report`.

### Task 9: Full test and demo

**Files:** Create `agrivision/scripts/demo_photos.py`, `agrivision/tests/test_full_stack.py`. Modify `agrivision/README.md`, `agrivision/backend/README.md`.

- [ ] **Step 1: Demo sets.** `demo_photos.py --out DIR` copies platform photos (never the pipeline's) into `healthy/` (20), `outbreak/` (15 healthy tomato, 5 leaf mold), `severe/` (19 healthy tomato, 1 late blight) and `mixed/` (100, several crops). Fixed seed.
- [ ] **Step 2: Full test** on a clean Compose stack: each set gives its expected risk (`low`, `high`, `high`; `mixed` finishes with totals adding up to 100). High risk: one email with photos in Mailpit. Afterwards `tmp/` is empty and `high-risk/` holds only alert photos. Repeat `severe` with Ollama unreachable: `written_by` is `template`.
- [ ] **Step 3: Measure** the time for 100 photos and the peak memory of the stack; write both in the README.
- [ ] **Step 4: README:** how to start, the demo steps, the architecture, the decision rules, known limits (PlantVillage photos, 38 classes, private link). Correct the parts that describe PyTorch, stored originals and n8n.
- [ ] **Step 5: Run** all backend tests, browser tests and the full test one last time. Expected: PASS.
- [ ] **Step 6: Commit** `docs(platform): demo sets, full test and README`.
