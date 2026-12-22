# AgriVision backend

One code base, two processes: the API (`backend.main`) and the worker (`backend.worker`).

| Folder in `src/backend/` | Content |
|---|---|
| `api/router/` | the routes |
| `services/` | photo checks, model client, decision rules, summary, report, email |
| `repository/` | MinIO and PostgreSQL access, job queue |
| `worker.py` | runs the steps of an analysis, with retries and cleanup |

Settings are environment variables (`Settings.py`); `../docker-compose.yml` sets them all.

```bash
uv sync
docker compose -f ../docker-compose.yml up -d --wait   # the tests use its PostgreSQL, MinIO and Mailpit
uv run pytest
```

If the project is in an iCloud folder, keep the environment outside it: `export UV_PROJECT_ENVIRONMENT=~/.venvs/agrivision-backend`.
