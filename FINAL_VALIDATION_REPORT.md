# NEXTGEN AI 4.0 — Final Validation Report

## Release

- Version: `v4.0.0`
- Final repository commit: `820580c49ae7e3b36877c3006e77c8a4af1159fa`
- Live application: https://nextgen-ai-nba.onrender.com
- Health check: HTTP 200, `{"status":"ok","version":"4.0.0"}`
- GitHub Actions run: https://github.com/GirishmaSajjarao/Decision_Intelligence/actions/runs/51266745697
- CI conclusion: success

## Automated validation

- Backend: 7 tests passed.
- Frontend contract: 5 assertions passed.
- Chromium Playwright workflow: passed.
- All 13 workflow gates: passed.
- Dataset restrictions, report downloads, refresh persistence, themes, and mobile viewport: passed.
- JavaScript exceptions in local browser run: 0.

## Benchmark evidence

The complete 15-row matrix is stored in `evidence/benchmarks/benchmark_results.jsonl`. It uses synthetic classification fixtures with numeric, categorical, and 100-category features. Metrics are independent held-out test results.

| Rows | Quick seconds / F1 | Balanced seconds / F1 | Advanced seconds / F1 |
|---:|---:|---:|---:|
| 1,000 | 0.27 / 0.648 | 0.68 / 0.643 | 0.83 / 0.637 |
| 10,000 | 0.51 / 0.651 | 2.39 / 0.651 | 2.73 / 0.651 |
| 50,000 | 1.57 / 0.643 | 9.79 / 0.643 | 12.84 / 0.643 |
| 100,000 | 2.59 / 0.644 | 20.71 / 0.644 | 31.50 / 0.644 |
| 170,189 | 3.73 / 0.645 | 9.98 / 0.645 | 7.36 / 0.645 |

At 170,189 rows, fitted rows were 50,000 (Quick), 100,000 (Balanced), and 61,267 (Advanced, 60% of the separated training partition). Sampling is after partitioning; validation and test remain full-size and independent.

Per-model durations are in the JSONL evidence. Preprocessing is performed inside each candidate pipeline and was not separately instrumented. Peak process RSS was unavailable in the current Windows Python runtime and is explicitly recorded as unavailable; no substitute value is claimed.

## Direct production validation

The direct Chromium test targeted the public Render URL using an isolated temporary account and project. It passed registration, project creation, upload restrictions, all 13 stages, evaluation, explainability, prediction, next-best-action, review, monitoring, reports, downloads, refresh persistence, responsive mobile viewport, and temporary project cleanup. Six production screenshots and three report downloads are stored under `evidence/production_screenshots/`.

One expected protected-resource HTTP 401 occurred during the initial unauthenticated page load. No JavaScript exception occurred.

## Architecture and installation

FastAPI/Uvicorn provides the API and static frontend. SQLite stores authenticated project state and audit events; artifacts are stored per user/project/dataset version. pandas and scikit-learn perform ingestion, EDA, preprocessing, training, evaluation, prediction, and monitoring. ReportLab/openpyxl generate exports.

Windows: install Python 3.12, run `start_windows.bat`, then open `http://127.0.0.1:8000`. Manual setup: `py -3.12 -m venv .venv`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`, `.venv\Scripts\python.exe run.py`. macOS/Linux: `bash start_mac_linux.sh`.

Supported tasks: classification, regression, forecasting, clustering, and anomaly detection. Training modes are Quick, Balanced, and Advanced; `full_training` is available when resources permit.

## Genuine limitations

- Production large-dataset upload/training at 170,189 rows was not completed; the 170,189-row matrix was executed locally against synthetic fixtures.
- Peak process RSS was unavailable through the current runtime.
- Production cancellation and timeout stress testing was not completed.
- The production browser test used the demonstration dataset rather than a 170,189-row upload.
- A full accessibility audit, distributed job scheduling, PostgreSQL migration, and regulated-security review remain outside this capstone release.
