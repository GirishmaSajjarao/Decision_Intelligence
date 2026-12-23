# DecisionFlow AI 4.0
**Local-first, dataset-driven decision intelligence — clean rebuild**

> **Stable release v4.0.0.** The verified release commit is `820580c49ae7e3b36877c3006e77c8a4af1159fa`. The live deployment is [nextgen-ai-nba.onrender.com](https://nextgen-ai-nba.onrender.com), with `/healthz` returning HTTP 200. See [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md) for the authoritative validation record and limitations.

## Release quick reference

- Python 3.12 is the recommended runtime; the launcher supports 3.12–3.14.
- Workflow: upload → profile → task → clean → EDA → features → train → evaluate → explain → predict → decisions → review → monitor → reports.
- Tasks: classification, regression, forecasting, clustering, anomaly detection.
- Training modes: Quick (lightweight), Balanced (default), Advanced (broader bounded search). Large-data fitting reports the original training partition and actual fitted rows; `full_training` is opt-in when resources permit.
- CI: [successful GitHub Actions run](https://github.com/GirishmaSajjarao/Decision_Intelligence/actions/runs/51266745697).
- Benchmark evidence: [evidence/benchmarks/benchmark_results.jsonl](evidence/benchmarks/benchmark_results.jsonl).
- Production screenshots and downloaded report evidence: `evidence/production_screenshots/`.

Installation and startup instructions below apply to the stable release ZIP. Do not copy `data/`, `.venv/`, caches, or credentials between installations.

NEXTGEN AI is an authenticated, persistent web application for working with tabular datasets. It calculates data quality, benchmarks suitable models, produces predictions from saved pipelines, generates evidence-based review items, and exports computed reports. The application does not pre-load demonstration datasets or pre-populate fake model results.

## Mandatory upload gate

Create a project and upload a valid dataset (or explicitly select a synthetic demonstration dataset). All 13 downstream stages are initially locked in the interface **and on the server**. Successful validation unlocks profiling only. Each completed step unlocks the next. Failed validation does not unlock anything; a replacement dataset creates a new active workflow, invalidates prior active results and retains the prior source version/model registry. You can download prior source versions; rollback of prior workflow state is not implemented. On failure, a stage remains incomplete.

## Start on Windows (recommended)

1. Install 64-bit **Python 3.12** (3.11 also supported by the launcher). Enable the Python launcher during installation.
2. Extract this ZIP using **Extract All**. Open the extracted `NEXTGEN_AI_4.0` folder. Do not run from inside the ZIP.
3. Double-click `start_windows.bat`. The first run creates an isolated virtual environment and installs dependencies from PyPI. Internet access and sufficient disk space are required on the first run.
4. When Uvicorn reports that it is running, open **http://127.0.0.1:8000** in your browser. Keep the terminal open. Press Ctrl+C to stop the app.
5. Register a new local account (email format and password of at least 10 characters), then create a project. No external API key is needed.

### Manual Windows commands (Command Prompt)

Run from the extracted project folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

Open http://127.0.0.1:8000. After the first installation, only the last command is required.

If port 8000 is occupied:

```bat
set PORT=8001
.venv\Scripts\python.exe run.py
```

Open http://127.0.0.1:8001 instead.

### macOS / Linux

```sh
bash start_mac_linux.sh
```

For subsequent runs: `.venv/bin/python run.py`. Recommended Python 3.11/3.12.

## Use the application step by step

| Stage | Action and real output |
|---|---|
| Dataset upload | Pick a CSV, XLSX, XLS, JSON or Parquet file. Validation checks structure, size and shape. No downstream steps before success. |
| Profiling | Click Analyze dataset: inspect column types, missing values, duplicates, cardinality, numeric summaries, IQR outliers and task candidates. |
| Task discovery | Select classification, regression, forecasting, clustering or anomaly detection. For supervised models choose an outcome target; optionally exclude ID/leakage columns, choose group splitting and a selection metric. |
| Cleaning | Apply normalization, date parsing, infinity replacement, deduplication and missing-target removal. Download cleaned CSV. Original is retained. |
| EDA | Generate frequency/histogram, correlation heatmap, box plot and missingness summaries. Display limits are labeled. |
| Feature engineering | Inspect feature schema. Numeric imputation/scaling, categorical encoding, date components and TF-IDF text transforms fit on training rows during model training. |
| Train | Benchmark several task-appropriate candidates in a background worker; wait for results. Validation scores determine selection. |
| Evaluation | Inspect held-out metrics, confusion matrix/report, binary ROC and precision-recall, regression residuals, forecast comparison, silhouette or anomaly alert summaries as applicable. |
| Explainability | For supervised models inspect held-out permutation importance (up to 1,000 test observations per repeat); association is not causation. |
| Predictions | Provide each required feature manually or upload a batch CSV/Excel file (exact schema; optional actual target values). Forecasting uses a horizon of 1–100 periods. Download the full prediction records as CSV. |
| Next best action | Generate deterministic evidence-based actions for the first 25 predictions of the latest batch. No invented impact values. |
| Human review | Approve, reject or request further review and record comments. |
| Monitoring | Compare recent input distributions against cleaned reference data. Optional supplied actual labels produce real outcome metrics. |
| Reports | Generate and download JSON, PDF and XLSX workflow reports. All prediction records have separate CSV downloads. |

### Quick demonstration

In Dataset upload, select `demo_classification.csv` under Demonstration data and explicitly click **Use selected demonstration dataset** (or upload it yourself from `sample_data/`). These are synthetic examples for software testing, not real business records.

- Task: Classification
- Target: `churn`
- Primary objective: `f1` (weighted F1)
- Features: age, monthly_usage, tenure_months, plan
- Example prediction: age 35; monthly_usage 70; tenure_months 5; plan pro

Follow every stage in order. Actual values are calculated at runtime; accuracy is not guaranteed. For a different task, create another project or upload another dataset version.

| File | Task | Target/data |
|---|---|---|
| demo_classification.csv | Classification | churn |
| demo_regression.csv | Regression | revenue |
| demo_forecasting.csv | Forecasting | sales, date (regular daily interval) |
| demo_clustering.csv | Clustering | No target |
| demo_anomaly.csv | Anomaly detection | No target |

## Technology and folder structure

- FastAPI + Uvicorn Python backend, Pydantic account/project request models.
- HTML/CSS/JavaScript responsive single-page frontend (no Node.js build required to launch; light/dark mode, chart and table controls).
- pandas, NumPy, scikit-learn, joblib, SQLite, ReportLab, openpyxl.
- Single-process local application with a one-worker background training queue; project state is persisted in SQLite.

```
NEXTGEN_AI_4.0/
  README.md
  requirements.txt
  requirements-dev.txt
  run.py
  start_windows.bat
  start_mac_linux.sh
  render.yaml
  .gitignore
  nextgen/
    app.py     # API, orchestration, jobs, exports, monitoring, review
    store.py   # SQLite, authentication, ownership, workflow guards
    data.py    # ingestion, profiling, discovery, cleaning and EDA
    ml.py      # preprocessing, benchmarking, evaluation, prediction
  static/
    index.html
    style.css
    app.js
  sample_data/ # five explicitly selectable synthetic CSVs
  tests/
    test_workflow.py
    browser_smoke.py
    ui_contract.cjs
  data/        # generated at first run; absent from ZIP
```

### Persistence and database design

`data/nextgen.sqlite3` contains users (unique email and scrypt password hash), hashed session tokens and expiry, projects (owner ID, name, creation time, JSON workflow state), and audit events. UUID-like random IDs associate the user, project, dataset versions, model artifacts and prediction batches. Artifacts live at `data/artifacts/<user>/<project>/<dataset-version>/`. Source file, internal dataframe, cleaned dataframe/CSV, model pipeline and predictions persist across refresh and restart. Only server-created pickle/joblib files are loaded; do not replace them with untrusted files. There are no bundled accounts, API keys, or pretrained models. Save/backup the entire data directory while the server is stopped.

## ML methodology

- **Classification**: most-frequent baseline, logistic regression, decision tree, random forest, extra trees. Weighted F1 default; accuracy, weighted precision, weighted recall and ROC AUC selectable. Stratified random split (approximately 60% training, 20% validation, 20% test), or group-disjoint split if a grouping column is selected. Text columns use TF-IDF.
- **Regression**: mean baseline, ridge, tree, random forest, extra trees. RMSE default, MAE and R² optional. Random or group-disjoint splits.
- **Forecasting**: naive last value, three-value moving average, lag ridge and lag random forest. Univariate regular time-series only. Chronological 60/20/20 partition, recursive validation/test prediction. Future forecast starts with the latest known three observations; model training remains on the initial training partition. No unsupported uncertainty intervals.
- **Clustering**: K-means with 2–5 clusters, diagonal-covariance Gaussian mixture with 2 components; held-out silhouette estimates (up to 1,500 validation/test rows), not classification accuracy.
- **Anomaly detection**: Isolation Forest and Local Outlier Factor (novelty mode), selected by alert-set Jaccard stability between two training subsets. Stability is not labeled anomaly accuracy. Contamination is a fixed working assumption of 5%, not measured prevalence.
- Models use fixed candidate configurations and a validation-selected model is evaluated on test observations. No hyperparameter search. All learned imputation, scaling and encoding fits on training rows; feature type/eligibility screening and deterministic cleaning occur before split. Explicit human exclusion of leakage-prone features remains necessary. Review train/validation/test sizes and limitations.

Monitoring uses exploratory feature drift scores (quantitative standardized mean difference threshold 0.5, categorical total-variation threshold 0.2), suppressing flags for fewer than 20 incoming observations. It is not a formal hypothesis test; outcomes are optional and must be actual observed labels. Recommendations never execute business actions.

## Tested here

Commands (run from root):

```sh
python -m unittest discover -s tests -p test_workflow.py -v
node --check static/app.js
node tests/ui_contract.cjs
```

- Backend integration: **7 test cases passed**, including full workflow on all five synthetic task families, invalid upload, direct API gate (GET and POST for each of 13 stages), cross-user access denial, login/logout and persistence, exports, batch prediction with actual outcomes, version reset and CSV/XLSX/JSON ingestion.
- Frontend contract: **5 assertions passed** using actual JavaScript functions in a DOM stub; not a rendered-browser test.
- JavaScript syntax check: passed.
- Playwright journey: attempted; Chromium executable was absent, and Playwright browser download was denied (HTTP 403). Full rendering and interaction are **not verified here**. The browser test is supplied; run locally:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe tests\browser_smoke.py
```

The script creates an isolated test database and serves port 8769. Set `CHROMIUM_PATH` to a working Chrome/Chromium binary if needed. Test results are for Python 3.12 and the libraries available in the build workspace, not a clean Windows install. XLS and Parquet parsing branches were implemented with xlrd and pyarrow but not exercised here (PyArrow was not installed in the test environment). Actual user data and real predictive quality have not been validated.

## Limits, safety and incomplete production requirements

- Upload size is configurable with `NEXTGEN_MAX_UPLOAD_BYTES`; source row and column counts are not capped by the application and are never silently truncated. CSV, Excel, JSON, JSONL/NDJSON and Parquet are supported. XLSX/Parquet expansion checks remain resource-safety guards. Large files may still require adequate deployment memory; out-of-core profiling/training is a future scale-out capability. Predictions cap at 10,000 records per batch.
- Dataset version metadata and original source retained; no restore/retrain UI for archived versions, no model export or active model switching, no durable distributed job scheduler. Training queues in one server process; restart during training marks the job failed for retry.
- Ranking/recommendation ML was not implemented (requires a domain-specific user/item/relevance objective). There is no image/audio deep learning, multivariate forecasting, advanced tuning, SHAP, per-record local attribution, LLM integration, causal decision estimates, or neural model benchmarking. Plain NLP text classification is supported through TF-IDF in the classification pipeline. Decision advice is review-only.
- Report JSON retains complete computed stage results (except explicitly limited display summaries); XLSX uses summary cells with explicit truncation markers if needed; PDF summarizes results. Cleaned and prediction records are downloaded separately.
- Local-oriented security: scrypt password hashing, server-side hashed session tokens, SameSite/HttpOnly cookies, mutation-origin check, account rate cap, project ownership, file bounds and audit trail. Not a security-audited or regulated production platform. No password reset/email verification, MFA, production-grade per-user quotas, database migrations, encrypted artifact storage, or PostgreSQL/Redis/Celery. Do not publicly expose sensitive real data or use the app to automate consequential decisions before appropriate independent review. The local HTTP app is bound to loopback by default.
- UI has responsive CSS, user/project management, sorting/filtering, charts, notifications, actual controls, and loading state; full browser/accessibility audit not completed. Very large tables use labeled first-100 display limits rather than pagination. Deployment not performed, Windows launch not executed here.

## Deployment / GitHub

The workspace did not contain the previous Git checkout. An attempt to inspect the supplied GitHub repository failed TLS certificate validation; no credential or certificate bypass was attempted. This ZIP is an independent rebuild, not a commit to the existing repository. No deployment or production database migration was performed.

`render.yaml` is a starting configuration for a **single-instance** Render service with a persistent disk mounted to `/var/data`. Verify the disk and Python runtime are supported by your Render plan before deploying; choose a private test environment first. The blueprint has not been deployed or verified. Do not overwrite the live service. Run all tests including Playwright, verify persistence, security, resource limits and env settings before replacing it. Production scaling needs PostgreSQL, a real migration process, a distributed worker and storage/security review.

If you see issues: inspect the terminal output, make sure you extracted the ZIP, use Python 3.11 or 3.12 and have installed requirements. The health endpoint is `http://127.0.0.1:8000/api/health`. If training fails, inspect its specific message; adjust dataset/target rather than expecting guaranteed accuracy.
