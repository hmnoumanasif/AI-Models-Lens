"""Task-specific regression training, evaluation, persistence and inference.

Protocol for each task (read this before trusting any number):

1. Split the usable rows ONCE into a training set (80%) and a held-out test set (20%).
   The test set is not touched again until step 4.
2. Reliability check, on the TRAINING rows only: nested cross-validation.
   - Outer loop: estimates how well the whole procedure generalises.
   - Inner loop (GridSearchCV): chooses hyperparameters using only the outer training folds.
   The model must beat a median baseline on the same outer folds, on average AND on
   most folds, and the task must have at least MIN_ROWS usable rows.
3. Final model: GridSearchCV on the training rows, then the best settings are refitted
   on all usable rows, so the saved model uses all the data.
4. Test set: scored ONCE, against the median baseline, and reported. It is not used to
   pick settings, features or the reliability verdict.

Every preprocessing step (imputer, scaler, one-hot encoder) lives inside the pipeline,
so it is fitted only on the rows of each training fold.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2          # share of usable rows kept aside as the held-out test set
MIN_ROWS = 30            # below this, a fold-based comparison is too noisy to publish
MIN_FOLD_WIN_SHARE = 0.7 # judgement call: the model must beat the baseline on this share of outer folds
OUTER_FOLDS = 5          # nested CV: outer loop
OUTER_REPEATS = 2        # more repeats = steadier estimate, but slower
INNER_FOLDS = 5          # nested CV: inner loop, inside GridSearchCV
IDENTITY_CATEGORIES = {"Image", "Video", "Speech"}   # tasks that only know creator + model name

# The search space: which models to try and which settings to try for each.
# "model__alpha" means: the setting "alpha" of the pipeline step named "model".
SEARCH_GRID = [
    {"model": [Ridge()],
     "model__alpha": [0.1, 1, 10, 100]},
    {"model": [RandomForestRegressor(random_state=RANDOM_STATE)],
     "model__n_estimators": [100, 200],
     "model__max_depth": [3, None]},
    {"model": [GradientBoostingRegressor(random_state=RANDOM_STATE)],
     "model__n_estimators": [100, 200],
     "model__learning_rate": [0.05, 0.1],
     "model__max_depth": [2, 3]},
]

# Name-based descriptors. Each is a transparent rule a user can reproduce by hand.
# The first matching tier wins.
TIER_RULES = [("Mini", r"\bmini\b|\blite\b"), ("Fast", r"\bfast\b|\bspeed\b"),
              ("Turbo", r"\bturbo\b"), ("Pro", r"\bpro\b"), ("Max", r"\bmax\b|\bultra\b")]
NAME_FLAGS = {
    "name_has_pro": r"\bpro\b", "name_has_mini": r"\bmini\b",
    "name_has_turbo": r"\bturbo\b", "name_has_max": r"\bmax\b",
    "name_has_fast": r"\bfast\b", "name_has_audio": r"audio|speech|voice",
    "name_has_realtime": r"real.?time|live", "name_has_hd": r"\bhd\b|1080p|4k",
}
NAME_FEATURES = list(NAME_FLAGS) + ["model_tier"]


# ----------------------------------------------------------------- the tasks
@dataclass(frozen=True)
class Task:
    key: str
    category: str
    label: str
    datasets: tuple[str, ...]
    target: str
    algorithm: str
    features: tuple[str, ...]
    description: str


def _identity_task(key, category, label, dataset, target, what):
    """Arena and speech tables only know the creator and the model name."""
    return Task(key, category, label, (dataset,), target, "GridSearchCV", ("creator", "model_name"),
                f"Estimate the {what} from creator and model-name characteristics.")


TASKS = {
    "language_intelligence": Task(
        "language_intelligence", "Language", "Intelligence Index", ("llm_catalog", "llm_benchmarks"),
        "intelligence_index", "GridSearchCV",
        ("creator", "input_price_per_million", "output_price_per_million", "pricing_status",
         "output_tokens_per_second", "time_to_first_token_seconds", "cost_per_task_usd"),
        "Estimate the Artificial Analysis Intelligence Index from benchmark-side pricing, speed and creator."),
    "image_t2i": _identity_task("image_t2i", "Image", "Text to Image", "image_t2i", "elo", "Text-to-Image Arena Elo score"),
    "image_edit": _identity_task("image_edit", "Image", "Image Editing", "image_edit", "elo", "Image Editing Arena Elo score"),
    "video_t2v": _identity_task("video_t2v", "Video", "Text to Video (Silent)", "video_t2v", "elo", "silent Text-to-Video Arena Elo score"),
    "video_i2v": _identity_task("video_i2v", "Video", "Image to Video (Silent)", "video_i2v", "elo", "silent Image-to-Video Arena Elo score"),
    "video_t2v_audio": _identity_task("video_t2v_audio", "Video", "Text to Video (Audio)", "video_t2v_audio", "elo", "audio Text-to-Video Arena Elo score"),
    "video_i2v_audio": _identity_task("video_i2v_audio", "Video", "Image to Video (Audio)", "video_i2v_audio", "elo", "audio Image-to-Video Arena Elo score"),
    "speech_tts": _identity_task("speech_tts", "Speech", "Text to Speech", "speech_tts", "elo", "Text-to-Speech Arena Elo score"),
    "speech_s2s_tau": _identity_task("speech_s2s_tau", "Speech", "Speech to Speech — TAU Voice", "speech_s2s", "tau_voice_score", "TAU voice score"),
    "speech_s2s_bba": _identity_task("speech_s2s_bba", "Speech", "Speech to Speech — BBA", "speech_s2s", "bba_score", "BBA score"),
    "speech_s2s_fdb": _identity_task("speech_s2s_fdb", "Speech", "Speech to Speech — FDB", "speech_s2s", "fdb_score", "FDB score"),
    "speech_stt": _identity_task("speech_stt", "Speech", "Speech to Text", "speech_stt", "aa_wer_index",
                                 "Artificial Analysis word error rate index (lower is better)"),
}


def combine_task_data(task: Task, datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The table a task is trained on: always its last dataset.
    For the language task that is the benchmark table. The OpenRouter catalog and
    the benchmark table use different model IDs, so they are deliberately not joined."""
    return datasets[task.datasets[-1]].copy()


# ------------------------------------------------------------------ features
def _name_features(frame: pd.DataFrame, task: Task) -> pd.DataFrame:
    """Add name-based columns for identity tasks. Other tasks pass through unchanged."""
    out = frame.copy()
    if task.category not in IDENTITY_CATEGORIES:
        return out
    if "model_name" in out:
        names = out["model_name"].fillna("").astype(str).str.lower()
    else:
        names = pd.Series("", index=out.index)
    out["model_tier"] = np.select([names.str.contains(p, regex=True) for _, p in TIER_RULES],
                                  [label for label, _ in TIER_RULES], default="Standard")
    for column, pattern in NAME_FLAGS.items():
        out[column] = names.str.contains(pattern, regex=True).astype(int)
    return out


def _feature_columns(task: Task, frame: pd.DataFrame) -> list[str]:
    """Columns the model uses.
    model_name is NOT one of them: each name is unique, so one-hot encoding it
    would only let the model memorise rows. Only the descriptors derived from it are used."""
    features = [c for c in task.features
                if c != "model_name" and c in frame.columns and frame[c].notna().any()]
    if task.category in IDENTITY_CATEGORIES:
        features += [c for c in NAME_FEATURES if c in frame.columns]
    return features


def _pipeline(frame: pd.DataFrame, features: list[str], model):
    """Preprocessing + model in one Pipeline. Returns (pipeline, numeric columns, categorical columns)."""
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in features if c not in numeric]
    steps = []
    if numeric:
        steps.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                           ("scale", StandardScaler())]), numeric))
    if categorical:
        steps.append(("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    pipeline = Pipeline([("preprocess", ColumnTransformer(steps, remainder="drop")), ("model", model)])
    return pipeline, numeric, categorical


def _search(X: pd.DataFrame) -> GridSearchCV:
    """GridSearchCV over SEARCH_GRID. The pipeline's placeholder model is replaced by the grid,
    and the preprocessing is refitted inside every inner fold."""
    pipeline, _, _ = _pipeline(X, list(X.columns), Ridge())
    return GridSearchCV(pipeline, SEARCH_GRID,
                        cv=KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE),
                        scoring="neg_mean_absolute_error")


# ------------------------------------------------------------------ training
def _training_table(task: Task, datasets: dict[str, pd.DataFrame]):
    frame = _name_features(combine_task_data(task, datasets), task)
    if task.target not in frame.columns:
        raise ValueError(f"Target column '{task.target}' is missing from the selected dataset.")
    input_fields = [c for c in task.features if c in frame.columns and frame[c].notna().any()]
    features = _feature_columns(task, frame)
    if not features:
        raise ValueError("No configured input features are available in this dataset.")
    table = frame[features + [task.target]].copy()
    table[task.target] = pd.to_numeric(table[task.target], errors="coerce")
    table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=[task.target])
    table = table.dropna(subset=features, how="all")
    return table, input_fields, features


def _cv_reliability(X_train: pd.DataFrame, y_train: pd.Series, n_usable: int):
    """Nested CV on the TRAINING rows only. Returns (metrics, reliable, reason)."""
    outer = RepeatedKFold(n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)
    model_mae = -cross_val_score(_search(X_train), X_train, y_train, cv=outer,
                                 scoring="neg_mean_absolute_error")
    # The baseline ignores its inputs, so a constant column is enough and avoids string checks.
    baseline_mae = -cross_val_score(DummyRegressor(strategy="median"), np.zeros((len(y_train), 1)), y_train,
                                    cv=outer, scoring="neg_mean_absolute_error")
    win_share = float(np.mean(model_mae < baseline_mae))

    reasons = []
    if n_usable < MIN_ROWS:
        reasons.append(f"only {n_usable} usable rows (at least {MIN_ROWS} are needed)")
    if model_mae.mean() >= baseline_mae.mean():
        reasons.append("the model does not beat the median baseline in cross-validation")
    elif win_share < MIN_FOLD_WIN_SHARE:
        reasons.append(f"the model beats the baseline on only {win_share:.0%} of folds "
                       f"(at least {MIN_FOLD_WIN_SHARE:.0%} are needed)")
    metrics = {
        "cv_scheme": f"nested: {OUTER_REPEATS} x {OUTER_FOLDS}-fold outer, {INNER_FOLDS}-fold GridSearchCV inside, on training rows",
        "cv_folds_total": int(len(model_mae)),
        "cv_mae_mean": float(model_mae.mean()),
        "cv_mae_std": float(model_mae.std()),
        "baseline_cv_mae_mean": float(baseline_mae.mean()),
        "baseline_cv_mae_std": float(baseline_mae.std()),
        "share_of_folds_beating_baseline": win_share,
    }
    return metrics, not reasons, "; ".join(reasons) or "passes all checks"


def train_task(task: Task, datasets: dict[str, pd.DataFrame]):
    """Split, check reliability with nested CV, grid-search, score the held-out test set once,
    refit the chosen settings on all usable rows, save, and return the metadata."""
    table, input_fields, features = _training_table(task, datasets)
    if len(table) < 2 * OUTER_FOLDS:
        raise ValueError(f"Only {len(table)} usable labelled rows; at least {2 * OUTER_FOLDS} are needed.")

    X, y = table[features], table[task.target].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    # 1) Reliability: nested CV on the training rows. The test rows are not used here.
    cv_metrics, reliable, reason = _cv_reliability(X_train, y_train, n_usable=len(X))

    # 2) Grid search on the training rows; this picks the hyperparameters.
    search = _search(X_train)
    search.fit(X_train, y_train)
    chosen = search.best_estimator_
    best_model = search.best_params_["model"]
    hyperparameters = {k.replace("model__", ""): v for k, v in search.best_params_.items() if k != "model"}

    # 3) Held-out test set, scored ONCE, after every choice above is fixed.
    test_pred = chosen.predict(X_test)
    test_baseline = DummyRegressor(strategy="median").fit(np.zeros((len(y_train), 1)), y_train)
    test_base_pred = test_baseline.predict(np.zeros((len(y_test), 1)))
    test_mae = float(mean_absolute_error(y_test, test_pred))
    test_base_mae = float(mean_absolute_error(y_test, test_base_pred))

    # 4) Refit the chosen settings on ALL usable rows, so the saved model uses all the data.
    final = clone(chosen).fit(X, y)
    _, numeric, categorical = _pipeline(X, features, Ridge())

    metrics = {
        "usable_rows": int(len(X)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        **cv_metrics,
        "search_cv_mae": float(-search.best_score_),
        "test_mae": test_mae,
        "test_baseline_mae": test_base_mae,
        "test_beats_baseline": bool(test_mae < test_base_mae),
    }
    metadata = {
        "task_key": task.key, "task_label": task.label, "category": task.category, "target": task.target,
        "algorithm": type(best_model).__name__,
        "hyperparameters": hyperparameters,
        "features": features, "numeric_features": numeric, "categorical_features": categorical,
        "input_fields": input_fields,
        "reliable": reliable, "reason": reason,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    folder = MODEL_DIR / task.key
    folder.mkdir(parents=True, exist_ok=True)
    residuals = pd.DataFrame({"actual": y_test, "predicted": test_pred, "residual": y_test - test_pred})
    residuals.to_csv(folder / "test_residuals.csv", index=False)
    joblib.dump({"pipeline": final, "metadata": metadata}, folder / "model.joblib")
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    log.info("Trained %s: %s %s reliable=%s (%s)", task.key, metadata["algorithm"], hyperparameters, reliable, reason)
    return metadata


# ----------------------------------------------------------------- inference
def load_model(task: Task):
    """The saved artifact of a task, or None if it is missing or unreadable."""
    path = MODEL_DIR / task.key / "model.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        log.exception("Could not load the saved model %s", path)
        return None


def predict_task(task: Task, values: dict, artifact=None) -> float:
    """Predict the target for the values typed in the app.
    Refuses to predict if the task is not reliable or the inputs are incomplete."""
    artifact = artifact or load_model(task)
    if artifact is None:
        raise ValueError("This task has not been trained yet. Fetch live data and train the model first.")
    meta = artifact["metadata"]
    if not meta["reliable"]:
        raise ValueError(f"No reliable estimate for {task.label}: {meta['reason']}.")
    if task.category in IDENTITY_CATEGORIES and not str(values.get("model_name") or "").strip():
        raise ValueError("Enter a model name to get an estimate.")

    row = pd.DataFrame([{f: values.get(f) for f in meta["input_fields"]}])
    row = _name_features(row, task).reindex(columns=meta["features"])
    for column in meta["numeric_features"]:
        row[column] = pd.to_numeric(row[column], errors="coerce")
    return float(artifact["pipeline"].predict(row)[0])
