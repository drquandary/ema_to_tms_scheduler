# EMA to TMS Scheduler

## Overview
This scheduler imports ecological momentary assessment or heart rate variability data and proposes optimal windows for TMS sessions. It can export calendars and send alerts.

## Setup
Install dependencies using:

```bash
pip install -r requirements.txt
```

Run the development server with:

```bash
uvicorn app.main:app --reload
```

## Test Data
A sample dataset is provided in the `data` folder to help you get started with input formats. You can replace it with your own data.

## Endpoints
- GET `/` : Basic project info.
- GET `/api/health` : Health check, returns `{ "status": "ok" }`.
- POST `/api/process` : Process request and enrich with CSV lookup.

Example:

```bash
curl -s http://localhost:8000/api/health

curl -s -X POST http://localhost:8000/api/process \
  -H 'Content-Type: application/json' \
  -d '{"sample_id": 1, "value": 2.0}'
```

## API Quick Reference

- GET `/api/health` | `/api/v1/health`: Service health.
- POST `/api/v1/ema/upload`: Upload EMA CSV for a participant.
- POST `/api/v1/ema/process`: Process EMA for a date range.
- GET `/api/v1/ema/participants`: List detected participants.
- POST `/api/v1/mood/analyze`: Analyze mood patterns (with optional predictions).
- GET `/api/v1/mood/trends/{participant_id}`: Mood trends summary.
- POST `/api/v1/schedule/recommend`: Recommend TMS windows (if enabled).

## Contributor Quickstart

```bash
# 1) Create and activate a virtualenv
python3 -m venv .venv && source .venv/bin/activate

# 2) Install dependencies (prefer editable + dev extras)
pip install -U pip
pip install -e .[dev] || pip install -r requirements.txt

# 3) Run the API locally
uvicorn app.main:app --reload

# 4) Run tests and checks
pytest -q
black . && isort . && flake8 app tests && mypy app

# 5) Commit using Conventional Commits
# e.g., feat: add ICS export
```
