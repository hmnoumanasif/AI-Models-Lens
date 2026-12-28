# AI Model Lens
**A Machine Learning project on top of an ETL pipeline**   (Project 2: scikit-learn)

## 1. Project description

**What it does.** It fetches data about AI models from public APIs, validates it (Pydantic), cleans it (pandas),
stores it in SQLite and CSV, and lets you train a separate   regression model for each prediction target in a
Streamlit app.      It builds on the ETL backend of Project 1 (AI Model Ecosystem).

**Datasets and prediction targets.**   11 datasets feed 12 tasks in four categories.

| Category | Datasets   refreshed by one fetch | Prediction targets |   

|---|---|---|
| Language | `llm_catalog`, `llm_benchmarks` | Intelligence Index |
| Image | `image_t2i`, `image_edit` | Arena Elo (one task each) |
| Video | `video_t2v`, `video_i2v`, `video_t2v_audio`, `video_i2v_audio` | Arena Elo (one task each) |
| Speech | `speech_tts`, `speech_s2s`, `speech_stt` | TTS Elo; TAU Voice, BBA, FDB; STT word error index (lower is better) |

`llm_catalog` comes from OpenRouter. All other datasets come from Artificial Analysis and need an API key.

**Where the data is loaded.**   SQLite (`data/ai_intelligence.db`), cleaned CSV files in `data/processed/`, raw JSON of
live downloads in `data/raw/<dataset>/`, and trained models in `models/<task>/`.

**Machine Learning we perform.**
- Models compared: Ridge, Random Forest and Gradient Boosting, chosen by `GridSearchCV`.
- Language: predicts the Intelligence Index from creator, input and output price, pricing status, speed, time to first
  token and cost per task.   The OpenRouter and benchmark model IDs do not match, so the two tables are **not joined**.
- Image / Video / Speech: predicts from the creator plus features read from the model name (a tier such as Mini or
  Pro, and keyword flags such as `audio`, `realtime`, `hd`).
- Each task is checked against a median baseline. Unreliable tasks show no prediction.

## 2. How the project works

```text
 Fetch [category] data button (live API only, no silent fallback)
      |  1. EXTRACT    src/extraction/api_client.py     requests, API key, timeout, retries, pages
      |  2. VALIDATE   src/validation/schemas.py        Pydantic: bad records rejected with a reason
      |  3. TRANSFORM  src/transformation/transform.py  pandas: one clean table per dataset
      |  4. LOAD       src/loading/database.py          SQLite + CSV
      v
 Train Model button (one task)
      |  5. SPLIT      80% training, 20% test, fixed seed 42
      |  6. CHECK      nested cross-validation on training rows, compared with a median baseline
      |  7. SELECT     GridSearchCV on training rows, test set scored once
      |  8. SAVE       refit on all usable rows -> models/<task>/model.joblib + metadata.json
      v
 Generate Prediction -> history (this session) -> CSV / PDF download
```

**Reliability rule.** A task is reliable only if it has at least 30 usable rows, its mean cross-validation MAE beats
the baseline, and it beats the baseline on at least 70% of folds. The test set does not decide this.

**Workflow in the app.** Choose a category, press **Fetch data**, choose a task, press **Train Model**, enter the
inputs, press **Generate Prediction**. Changing tabs never calls an API or trains a model. After a new fetch, retrain
before predicting.

## 3. Folder structure

```text
app.py                  Streamlit app (tabs, fetch, training, prediction, downloads)
demo.py                 Loads the saved language model and predicts one example
show_results.py         Retrains the language model and plots test residuals
src/
  config.py             paths, retry settings, API keys (python-dotenv)
  datasets.py           list of all datasets
  pipeline.py           Extract -> Validate -> Transform -> Load
  modeling.py           tasks, features, training, evaluation, inference
  extraction/           API client
  validation/           Pydantic models
  transformation/       pandas transforms
  loading/              SQLite code
  analysis/, ui/        analysis, charts and styling (partly carried over from Project 1)
  dashboard.py          Project 1 pages (app.py does not import it)
tests/                  automated tests
data/                   database, raw downloads, processed CSVs, synthetic samples
models/                 trained models and evaluation files
assets/                 icons
.streamlit/config.toml  Streamlit base settings
```

## 4. Install and run (Windows PowerShell)

Use Python **3.11 to 3.13** (`scikit-learn 1.9.1` does not support older versions). Open PowerShell in the folder
that contains `app.py`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
Linux/macOS: `source .venv/bin/activate`.

### API keys (.env)
1. Copy `.env.example` to `.env`.
2. Set `ARTIFICIAL_ANALYSIS_API_KEY=` (required). `OPENROUTER_API_KEY=` is optional.
3. Restart the app.

Never commit `.env` or put it in a shared ZIP.

### Terminal commands
```powershell
python -m src.pipeline              # live APIs, falls back to saved data
python -m src.pipeline --offline    # saved data only
python show_results.py              # retrain the language model and plot residuals
python demo.py                      # needs a trained language model
```
`show_results.py` needs `data/processed/llm_benchmarks.csv` and overwrites the saved language model.

### Tests
```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
The model tests in `tests/test_modeling.py` take about 10 minutes.

## 5. Fault tolerance (what happens when something fails)

| Failure | Behaviour |
|---|---|
| Timeout or temporary server error (429, 5xx) | Retried, up to 3 attempts |
| Missing Artificial Analysis key | The category fetch does not start; a message names the key |
| One dataset fails in the app | It is reported; only tasks whose own datasets succeeded can be trained |
| One bad record | Only that record is rejected, with a reason |
| Too few labelled rows (under 10) | Training stops with a message |
| Model fails the reliability rule | Metrics and reason are shown; prediction is disabled |
| Saved model cannot be read | It is treated as not trained |

## 6. Scalability

- **New dataset:** add a schema, a transform, a `Dataset(...)` entry in `src/datasets.py` and a sample file.
- **New prediction target:** add a `Task` to `TASKS` in `src/modeling.py`.
- **New category:** also edit `CATEGORIES` and `ETL_CATEGORY` in `app.py`; categories are not added automatically.

## 7. Streamlit Community Cloud
1. Upload the project to a GitHub repository with `app.py` at the top level and no `.env`.
2. At https://share.streamlit.io, create an app with the main file `app.py` and Python 3.12.
3. In **Advanced settings > Secrets** add `ARTIFICIAL_ANALYSIS_API_KEY = "your-key"`.

The cloud file system is temporary, so data and trained models can be lost on restart.

## 8. Data sources, attribution and honest limitations
- Sources: **OpenRouter** and **Artificial Analysis** (https://artificialanalysis.ai). Do not redistribute real
  Artificial Analysis data.
- The datasets are small. Feature sets and settings were chosen after looking at cross-validation results, so the
  reported scores are optimistic.
- Name-based features are simple rules, not verified technical specifications.
- Training takes roughly 1 to 3 minutes per task and blocks the app while it runs.
- A prediction is an estimate, not an official benchmark result.

## Contributors

- Muhammad Nouman Asif (@hmnoumanasif)
- Muhammad Nabeel Sohail (@muhammadnabeel-ai)
- Muhammad Sami Ullah (@su9447988-byte)
