# Crop disease platform: design

Status: approved on 2026-12-22. Items marked **(call)** were chosen by Claude and accepted with the design.

## Intent

Farmers need to spot crop disease before it spreads. A farmer sends up to 100 leaf photos from a phone or computer. The system says which plants look diseased, how sure it is, and what needs attention first. When the risk is high, it alerts the farmer with the photo, the predicted disease and the confidence.

This is a student project. It must run and be demonstrated on one Mac.

**Goals**
- Follow the team's architecture diagram of 21 December, box by box.
- Use the model released by our own training pipeline, and record its version with every result.
- Give a usable report even when the LLM or the email server is down.

**Not in this version** (confirmed by the team: not in the architecture): farmer accounts, a native mobile app, cloud hosting, Grad-CAM, n8n, treatment dosages, retraining on farmers' photos, IoT sensors. Temperature and humidity can later become an extra input to the decision engine.

**What would make it a failure:** a wrong diagnosis shown as certain, photos kept longer than promised, or photos dropped without telling the farmer.

## Constraints

- Storage is MinIO only (no AWS).
- Only high-risk photos are kept, for 30 days. All others are deleted after notification.
- The LLM is called once per analysis and sees totals only: no photos, names, emails or phone numbers.
- The front end and backend start from Hamdane's code in `agrivision/`, imported by git subtree. We cannot push to that repo.
- Docker has about 8 GB of memory, shared with minikube.

## Approaches considered

| Approach | For | Against |
|---|---|---|
| **A. One backend plus a background worker (chosen)** | follows the diagram, one command to start, easy to test | all steps share one worker |
| B. One service per box, on Kubernetes | each part scales alone | much more to deploy and debug, heavy for one Mac |
| C. n8n runs the steps | visual, quick to change | main logic lives outside the code, hard to test and version |

A was chosen because it can realistically be finished and demonstrated.

## Architecture

```
Browser -> Next.js -> FastAPI -> MinIO       photos
                         |-----> PostgreSQL  analyses, results, job queue
                                     |
                                   Worker -> model API (crop-disease:v2)
                                          -> Ollama (report text)
                                          -> email
```

| Box in the diagram | Where it lives |
|---|---|
| Web / Mobile App | `agrivision/app-agrivision`: responsive web page, opens the phone camera |
| Temp Image Storage | MinIO, `tmp/<analysis id>/` |
| Batch Processor | backend `processing`: validation, rotation, batches of 16 |
| CNN Classifier | the released image, called over HTTP; it does its own resizing and normalising |
| Decision Engine | backend `decision`: plain functions, thresholds in a YAML file |
| Summary Builder | backend `summary`: totals and alerts |
| LLM (single call) | backend `report`: Ollama `qwen2.5:3b`, already on the Mac |
| Analysis Results DB | PostgreSQL |
| Notification Service | backend `notification`: alert in the app, and email |
| Background Cleanup Job | last step of the worker, plus MinIO expiry rules as a backstop |

Docker Compose starts everything except Ollama, which runs on the Mac. **(call)** Compose runs the same released model image directly, so a demo does not need minikube. A `MODEL_URL` setting can point to the Kubernetes service instead.

**(call)** The job queue is a PostgreSQL table, not Redis or Celery: one service fewer, and jobs survive a restart.

## What happens to an analysis

1. The app creates an analysis with an email address, needed to send the alert, and receives a private link. Name and phone are optional. **(call)**
2. It uploads the photos one at a time, so there is a real progress bar and one bad photo does not fail the rest.
3. The farmer starts the analysis. States: `uploading`, `queued`, `processing`, `done`, `failed`.
4. The worker validates, predicts, decides, builds the summary, writes the report, saves it, notifies, then cleans up.

A technical failure is retried 3 times. Steps can be repeated safely: no duplicate results. A sent email is recorded, so it is not sent again on a retry. After 3 failures the analysis is `failed`, the farmer sees a clear message, and the photos are deleted.

If the LLM is unavailable or its answer is invalid, a fixed template writes the report from the same totals. If the email fails, the report is still available in the app and cleanup still happens.

### API

| Route | Purpose |
|---|---|
| `POST /analyses` | create; returns the id and the private token |
| `POST /analyses/{token}/images` | upload one photo |
| `POST /analyses/{token}/start` | queue it |
| `GET /analyses/{token}` | state, progress, then the report |
| `GET /analyses/{token}/images/{image id}` | a kept high-risk photo |

These replace the current `/document/upload`, which fails on real files.

## Photo rules

- JPEG, PNG and WebP, up to 10 MB, at least 224 px per side, and at most 40 megapixels (the model's own limit). The current limit of 4096 px per side would refuse some phone photos. **(call)**
- Phone rotation is corrected before prediction.
- A refused photo is listed in the report with the reason.

## Decision rules

Measured on 22 December with the released model on 760 platform photos it had never seen (20 per class):

| Confidence | Photos | Correct |
|---|---|---|
| 0.80 or more | 734 | 727 (99%) |
| below 0.80 | 26 | 15 (58%) |

These are PlantVillage photos. Field photos will probably do worse, so the thresholds stay in a settings file.

**Each photo (call):**
- below 0.80: **uncertain**, "take another photo". The likely disease is shown only as a possibility;
- 0.80 or more: **healthy** or **diseased**.

**High risk (call)**, if either is true:
- **Severe disease:** at least one diseased photo from this list: potato or tomato late blight, citrus greening, tomato yellow leaf curl virus, tomato mosaic virus. These spread fast or cannot be cured.
- **Outbreak:** the same disease on at least 3 photos and at least 20% of that crop's photos (uncertain and refused photos not counted).

Otherwise the analysis is **medium** if any photo is diseased, **uncertain** if more than half of the photos are uncertain, and **low** in the remaining cases. An uncertain photo whose likely disease is on the severe list is shown first under "check again", so it is not missed.

The severe list and the outbreak numbers are starting values. Someone with crop knowledge should review them.

**High-risk photos** are the diseased photos that caused the alert. The kept copy is at most 1024 px wide or high, without location data.

## Report and notification

- **Every analysis** ends with a report in the app: risk level, totals, diseases found, one line per photo (file name, result, confidence), refused photos, model version and the LLM text.
- **All numbers and risk levels come from the rules.** The LLM only writes the explanation and general next steps. The report says it is an aid, not an expert diagnosis.
- **High risk** also shows an alert banner and sends the report by email, with the photos inside it (decided by the team, as the brief asks). The email holds the risk level, the totals, the explanation, and up to 5 high-risk photos, each with its predicted disease and confidence. The link opens the full report. **(call)** Other analyses send no email.
- **(call)** In development, email goes to Mailpit, a local test inbox. A real mail server only needs settings.
- App and reports are in English (decided by the team).

## Screens

```
HOME (existing page)            PROCESSING              REPORT
+----------------------------+  +-------------------+   +------------------------------+
| hero (unchanged)           |  | 64 of 100 photos  |   | HIGH RISK: Tomato late blight|
| [ drop / choose / camera ] |  | [#######----]     |   | 100 photos  71 healthy       |
| 12 photos  x remove        |  | You can close     |   | 22 diseased 5 unsure 2 refused|
| name  email  phone         |  | this page; keep   |   | [photo] Late blight  97%     |
| [ Analyse my photos ]      |  | the link.         |   | [photo] Late blight  94%     |
+----------------------------+  +-------------------+   | What this means ...          |
                                                        | All photos (table)           |
                                                        +------------------------------+
```

The existing look is kept.

## Data and privacy

**PostgreSQL tables:** `analyses` (farmer details, state, risk, totals, report, model version, timestamps), `images` (file name, result, confidence, top 3, refusal reason, key and expiry of the kept copy), `jobs`.

**Deletion:**
| Data | Deleted |
|---|---|
| `tmp/` photos | after notification, or by MinIO after 1 day |
| `high-risk/` copies | by MinIO after 30 days; the report then says "photo expired" |
| Results and farmer details | kept until deleted by hand **(call)** |

- There is no login (decided by the team). The report opens with a long random link, so anyone who has the link can see it.
- The photo bucket is private: photos are only served through the backend.

## Testing

- Unit tests for the decision rules (each limit, just below and just above), summary, photo checks and the report fallback.
- Worker tests with a fake model, LLM and mail server, including failures at each step and cleanup after failure.
- One full test on the Compose stack with real platform photos: upload, report, email in Mailpit, `tmp/` empty, high-risk copies present.
- Front end: build, lint, and the full journey in a browser at phone and desktop size.

## Build order

1. Compose stack, database, and fixes to the imported backend: upload route, WebP, the test upload that runs at startup.
2. Upload to MinIO, then worker and model: results per photo.
3. Decision engine, summary, report.
4. Notification and cleanup.
5. Front end screens.
6. Full test and demo data.

## Changes made while building

- The LLM writes the text for high and medium risk only. In tests it called unclear photos healthy, so low and uncertain reports use the template, and every report with unclear photos says so.
- A failed alert email is tried again every 10 minutes for 24 hours, and the report says it was not sent.
- Once a report is saved, a later failure (email, cleanup) can no longer turn the analysis into `failed`.
- The app names the 9 crops the model knows both healthy and diseased.

## Left to the builder

Table details, module names, libraries for database access and migrations, visual details within the existing style, wording of the report template and the LLM prompt.
