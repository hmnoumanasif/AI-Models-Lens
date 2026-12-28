# AI Models Lens

AI Models Lens extends the AI Models Ecosystem ETL backend with a focused Machine Learning interface. It retains the original warm-paper/teal theme, typography and light/dark appearance while keeping ETL/EDA navigation out of the user-facing app.

## User workflow

1. Select Language, Image, Video or Speech. Selecting a category or sub-tab does not call an API or train a model.
2. Click **Fetch [category] data** once. The app runs the ETL pipeline for every dataset in that category. For example, one Speech fetch refreshes Text-to-Speech, Speech-to-Speech and Speech-to-Text datasets.
3. Select a prediction sub-tab and explicitly click **Train Model**. Each target has its own preprocessing and regression model. Speech-to-Speech is one sub-tab with a target selector for TAU Voice, BBA and FDB; each target trains a separate model from the same `speech_s2s` dataset.
4. Enter model details and click **Generate Prediction**.
5. Download prediction history as CSV or PDF.

If one dataset in a category fails, the app reports that dataset. A task can be trained only when its own required dataset(s) were successfully fetched. It does not silently substitute an old snapshot for a failed live request.

## API credentials

Copy `.env.example` to `.env` and add your existing credentials:

```env
OPENROUTER_API_KEY=your_openrouter_key
ARTIFICIAL_ANALYSIS_API_KEY=your_artificial_analysis_key
AI_MODELS_DB_PATH=
```

The OpenRouter public model list may work without a key, but Artificial Analysis datasets require its API key. Never commit `.env` or share it in a project ZIP.

## Run on Windows

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Task datasets

| Category | Datasets refreshed in one fetch |
|---|---|
| Language | `llm_catalog`, `llm_benchmarks` |
| Image | `image_t2i`, `image_edit` |
| Video | `video_t2v`, `video_i2v`, `video_t2v_audio`, `video_i2v_audio` |
| Speech | `speech_tts`, `speech_s2s`, `speech_stt` |

## Prediction features and limitations

Language Intelligence uses benchmark-side fields from Artificial Analysis data: creator, input and output price, speed, time to first token, and cost per task. The OpenRouter catalog IDs do not reliably match the benchmark IDs, so the two tables are not joined.

For Image, Video and Speech tasks, the user enters a creator and a model name. The model uses two name-derived feature groups: a tier (Mini, Fast, Turbo, Pro, Max or Standard) and keyword flags such as "pro", "audio", "realtime" and "hd". These are transparent rules, not verified technical specifications. The full model name is not a feature, because every name is unique.

Each task has its own pipeline (preprocessing, then model). Training follows this protocol:

1. The usable rows are split once into 80% training and 20% held-out test, with a fixed random seed.
2. Nested cross-validation on the training rows checks reliability. The outer loop scores the whole procedure; a `GridSearchCV` over the settings in `SEARCH_GRID` (`src/modeling.py`) runs inside each outer fold.
3. The grid search on the training rows chooses the final settings, which are refit on all usable rows.
4. The held-out test set is scored once against a median baseline and reported. It does not decide reliability.

A task is marked reliable only if it has at least 30 usable rows, beats the median baseline on average across cross-validation folds, and beats it on at least 70% of folds. Unreliable tasks show no prediction. The app reports cross-validated MAE for the model and the baseline, the share of folds won, and test MAE against the baseline.

Training takes roughly 1 to 3 minutes per task and blocks the app while it runs. Treat predictions as exploratory estimates: the data is small, and the feature sets and settings were chosen after looking at cross-validation results, so the reported numbers are optimistic.

## Running tests

With the virtual environment active:

```powershell
pip install -r requirements-dev.txt
pytest
```

The full model tests take about 10 minutes because they train every task.

## Data and artifacts

- `data/raw/`: timestamped API snapshots.
- `data/processed/`: transformed CSV exports.
- `data/ai_intelligence.db`: latest task tables and ETL run history.
- `models/<task>/model.joblib`: trained estimator and preprocessing pipeline, created after the user trains a task.
- `models/<task>/metadata.json`: training metadata and evaluation metrics.

Prediction history is session-based and can be downloaded as CSV/PDF; it is not uploaded to a remote service.
