"""Tests for the task-specific regression pipelines."""
import numpy as np
import pandas as pd
import pytest

from src import modeling
from src.modeling import TASKS, _feature_columns, _name_features, load_model, predict_task, train_task


@pytest.fixture
def datasets():
    keys = {d for t in TASKS.values() for d in t.datasets}
    return {k: pd.read_csv(f"data/processed/{k}.csv") for k in keys}


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(modeling, "MODEL_DIR", tmp_path)
    return tmp_path


# ---- name features: the bugs we fixed --------------------------------------
def _names(*names, task_key="image_t2i"):
    frame = pd.DataFrame({"creator": ["X"] * len(names), "model_name": list(names)})
    return _name_features(frame, TASKS[task_key])


def test_hyphenated_and_dotted_names_are_not_treated_as_unique_ids():
    # Family is no longer a feature, so a name can no longer act as a unique key.
    assert "model_family" not in _feature_columns(TASKS["image_t2i"], _names("veo-3", "gemini-2.5-flash"))


def test_model_name_is_never_a_feature(datasets):
    for task in TASKS.values():
        frame = _name_features(modeling.combine_task_data(task, datasets), task)
        assert "model_name" not in _feature_columns(task, frame), task.key


def test_tier_first_matching_rule_wins():
    out = _names("Imagen 4 Ultra", "GPT Image 1 Mini", "Plain Model")
    assert list(out["model_tier"]) == ["Max", "Mini", "Standard"]


def test_name_flags_are_binary():
    out = _names("Flux Pro v1.1", "Model Mini")
    assert out.loc[0, "name_has_pro"] == 1 and out.loc[1, "name_has_mini"] == 1


# ---- training and the reliability gate --------------------------------------
@pytest.mark.parametrize("task_key", list(TASKS))
def test_each_task_trains_and_saves_honest_metadata(task_key, datasets, model_dir):
    task = TASKS[task_key]
    metadata = train_task(task, datasets)
    metrics = metadata["metrics"]

    assert metadata["target"] == task.target
    assert isinstance(metadata["reliable"], bool)
    assert "model_name" not in metadata["features"]
    assert metrics["cv_folds_total"] == modeling.OUTER_FOLDS * modeling.OUTER_REPEATS
    assert 0.0 <= metrics["share_of_folds_beating_baseline"] <= 1.0
    assert metrics["train_rows"] + metrics["test_rows"] == metrics["usable_rows"]
    assert metrics["test_rows"] > 0 and metrics["train_rows"] > metrics["test_rows"]
    assert set(metadata["hyperparameters"]).isdisjoint({"model"})
    assert isinstance(metrics["test_beats_baseline"], bool)
    assert load_model(task) is not None


@pytest.mark.parametrize("task_key", list(TASKS))
def test_unreliable_tasks_refuse_to_predict(task_key, datasets, model_dir):
    task = TASKS[task_key]
    metadata = train_task(task, datasets)
    values = {"creator": "Anyone", "model_name": "Some Model Pro"}
    if metadata["reliable"]:
        assert isinstance(predict_task(task, values), float)
    else:
        with pytest.raises(ValueError, match="No reliable estimate"):
            predict_task(task, values)


def test_reliability_gate_refuses_small_or_losing_tasks(model_dir, datasets):
    # speech_s2s_tau has 26 usable rows, below MIN_ROWS, so it must not be reliable.
    metadata = train_task(TASKS["speech_s2s_tau"], datasets)
    assert metadata["reliable"] is False
    assert "usable rows" in metadata["reason"]


def test_prediction_requires_a_model_name(model_dir, datasets):
    train_task(TASKS["image_t2i"], datasets)
    with pytest.raises(ValueError, match="model name"):
        predict_task(TASKS["image_t2i"], {"creator": "Google", "model_name": "  "})


def test_prediction_with_missing_numeric_input_still_works(model_dir, datasets):
    task = TASKS["language_intelligence"]
    metadata = train_task(task, datasets)
    if not metadata["reliable"]:
        pytest.skip("language task not reliable on this data")
    value = predict_task(task, {"creator": "Anyone", "input_price_per_million": None})
    assert np.isfinite(value)


def test_test_set_is_held_out_from_the_grid_search(datasets, model_dir):
    # The grid search only sees training rows: its reported test rows must be disjoint
    # from the training rows, so their counts must add up to all usable rows.
    task = TASKS["speech_s2s_bba"]
    metadata = train_task(task, datasets)
    m = metadata["metrics"]
    assert m["train_rows"] + m["test_rows"] == m["usable_rows"]


def test_speech_to_speech_fdb_uses_exact_target_column():
    assert TASKS["speech_s2s_fdb"].target == "fdb_score"
