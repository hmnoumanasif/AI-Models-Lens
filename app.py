"""AI Models Lens: category-level ETL with manually trained task-specific models."""
from __future__ import annotations

import io
import json
import logging
import html
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import setup_logging, get_api_key
from src.datasets import BY_ID, datasets_in
from src.loading.database import DatabaseError, read_dataset
from src.modeling import TASKS, Task, load_model, predict_task, train_task, combine_task_data
from src.pipeline import run_etl
from src.ui.styles import build_css
from src.ui.components import loader_html

setup_logging()
log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
FAVICON = ROOT / "assets" / "ai_model_lens.png"
st.set_page_config(page_title="AI Models Lens", page_icon=str(FAVICON) if FAVICON.exists() else "◉", layout="wide", initial_sidebar_state="expanded")


def brand_html():
    return '''<div class="brand"><svg class="logo" width="38" height="38" viewBox="0 0 40 40" role="img" aria-label="AI Model Lens logo"><rect width="40" height="40" rx="10" style="fill:var(--accent)"/><circle cx="20" cy="20" r="11" fill="none" stroke="var(--accent-ink)" stroke-width="2.5"/><circle cx="20" cy="20" r="4" fill="var(--warm)"/><path d="M20 5v5M20 30v5M5 20h5M30 20h5" stroke="var(--accent-ink)" stroke-width="2" stroke-linecap="round"/></svg><div><div class="brand-name">AI Model Lens</div><div class="brand-sub">Machine Learning Studio</div></div></div>'''

CATEGORIES = ["Language", "Image", "Video", "Speech"]
ETL_CATEGORY = {"Language": "Language Models", "Image": "Image", "Video": "Video", "Speech": "Speech"}
CATEGORY_DATASETS = {c: [d.id for d in datasets_in(ETL_CATEGORY[c])] for c in CATEGORIES}
CATEGORY_TASKS = {c: [t for t in TASKS.values() if t.category == c] for c in CATEGORIES}
DATASET_TITLES = {k: BY_ID[k].title for k in BY_ID}
SPEECH_S2S_KEYS = ["speech_s2s_tau", "speech_s2s_bba", "speech_s2s_fdb"]


def flip_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
    st.query_params["theme"] = st.session_state.theme

if "theme" not in st.session_state:
    st.session_state.theme = "dark" if st.query_params.get("theme") == "dark" else "light"
if "category" not in st.session_state:
    st.session_state.category = "Language"
if "task_key" not in st.session_state:
    st.session_state.task_key = CATEGORY_TASKS[st.session_state.category][0].key
for key, default in {"etl_status": {}, "trained_status": {}, "prediction_history": [], "needs_retrain": {}}.items():
    if key not in st.session_state:
        st.session_state[key] = default

mode = st.session_state.theme
st.markdown(build_css(mode), unsafe_allow_html=True)

# Category navigation is inert: changing a category never fetches or trains.
with st.container(key="topbar"):
    cols = st.columns(len(CATEGORIES) + 1)
    for col, name in zip(cols[:-1], CATEGORIES):
        if col.button(name, key=f"tab_{name}", type="primary" if name == st.session_state.category else "secondary"):
            st.session_state.category = name
            st.session_state.task_key = CATEGORY_TASKS[name][0].key
            st.rerun()
    cols[-1].button("Switch to bright mode" if mode == "dark" else "Switch to dark mode", key="theme_switch", on_click=flip_theme)

category = st.session_state.category
category_tasks = CATEGORY_TASKS[category]
category_dataset_ids = CATEGORY_DATASETS[category]

# Speech has exactly three sub-tabs; its three Speech-to-Speech targets share one sub-tab and dataset.
with st.sidebar:
    st.markdown(brand_html(), unsafe_allow_html=True)
    st.markdown('<div class="side-label">Views</div>', unsafe_allow_html=True)
    nav_items = [
        ("Overview", "overview"),
        ("Model providers", "providers"),
        ("Model inputs", "model-inputs"),
        ("Training & evaluation", "training"),
        ("Predictions", "predictions"),
        ("Prediction history", "prediction-history"),
        ("Pipeline status", "pipeline-status"),
    ]
    for index, (label, anchor) in enumerate(nav_items, start=1):
        st.markdown(
            f'<a class="side-nav-link" href="#{anchor}"><span>{index:02d}</span>{html.escape(label)}</a>',
            unsafe_allow_html=True,
        )
    st.markdown('<div class="side-rule"></div><div class="side-label">Data controls</div>', unsafe_allow_html=True)
    st.caption(f"One fetch updates all {len(category_dataset_ids)} dataset(s) used across the {category} category.")
    fetch_clicked = st.button(f"Fetch {category} data", key=f"fetch_{category}", type="primary", width="stretch")
    st.caption("Training is always a separate, manual action.")

# Prediction task selection is kept in the main workspace, beneath the category tabs.
if category == "Speech":
    speech_labels = ["Text to Speech", "Speech to Speech", "Speech to Text"]
    current_speech = ("Speech to Speech" if st.session_state.task_key in SPEECH_S2S_KEYS else
                      "Speech to Text" if st.session_state.task_key == "speech_stt" else "Text to Speech")
    selected_speech = st.selectbox("Prediction task", speech_labels, index=speech_labels.index(current_speech), key="speech_task_group")
    if selected_speech != current_speech:
        st.session_state.task_key = {"Text to Speech": "speech_tts", "Speech to Speech": "speech_s2s_tau", "Speech to Text": "speech_stt"}[selected_speech]
        st.rerun()
else:
    task_options = {item.label: item.key for item in category_tasks}
    current_label = next((label for label, key in task_options.items() if key == st.session_state.task_key), next(iter(task_options)))
    selected_label = st.selectbox("Prediction task", list(task_options), index=list(task_options).index(current_label), key=f"task_selector_{category}")
    if task_options[selected_label] != st.session_state.task_key:
        st.session_state.task_key = task_options[selected_label]
        st.rerun()

task: Task = TASKS[st.session_state.task_key]
if category == "Speech" and task.key in SPEECH_S2S_KEYS:
    metric_choice = st.selectbox("Speech-to-Speech prediction target", ["TAU Voice score", "BBA score", "FDB score"], index=SPEECH_S2S_KEYS.index(task.key), key="speech_s2s_metric")
    chosen_key = {"TAU Voice score": "speech_s2s_tau", "BBA score": "speech_s2s_bba", "FDB score": "speech_s2s_fdb"}[metric_choice]
    if chosen_key != st.session_state.task_key:
        st.session_state.task_key = chosen_key
        st.rerun()
    task = TASKS[st.session_state.task_key]

st.markdown('<div id="overview"></div>', unsafe_allow_html=True)
st.markdown(f'<div class="eyebrow">{category} / Machine Learning</div>', unsafe_allow_html=True)
st.title(task.label, anchor=False)
st.markdown(f'<div class="hero-sub">{task.description}</div>', unsafe_allow_html=True)

# One explicit ETL operation per category. Every dataset/sub-tab in that category is refreshed together.
if fetch_clicked:
    st.session_state.etl_status[category] = {}
    for item in category_tasks:
        st.session_state.needs_retrain[item.key] = True
    required_keys = {BY_ID[x].key_env for x in category_dataset_ids if BY_ID[x].key_required and BY_ID[x].key_env}
    missing = [key for key in sorted(required_keys) if not get_api_key(key)]
    if missing:
        st.error("Missing API credential(s): " + ", ".join(missing) + ". Add your existing keys to the local .env file and restart the app.")
    else:
        progress = st.empty()
        progress.markdown(loader_html(f"Fetching all {category} datasets and running the ETL pipeline…"), unsafe_allow_html=True)
        outcomes = {}
        for dataset_id in category_dataset_ids:
            ds = BY_ID[dataset_id]
            try:
                outcome = run_etl(ds, use_live=True, require_live=True)
                if not outcome["saved"]:
                    raise RuntimeError(outcome.get("save_error") or "Database save failed.")
                outcomes[dataset_id] = outcome
            except Exception as exc:
                log.exception("Category ETL failed for %s", dataset_id)
                outcomes[dataset_id] = {"error": str(exc)}
        progress.empty()
        st.session_state.etl_status[category] = outcomes
        if any("error" in outcome for outcome in outcomes.values()):
            st.error("The category update was not fully successful. Review dataset statuses below. Models are not trained automatically.")
        else:
            st.success(f"All {category} datasets were fetched, validated, transformed and loaded. You can now train each prediction task separately.")
        st.rerun()

# Load all datasets for the selected category from SQLite; reading never runs ETL.
category_data, dataset_infos = {}, {}
for dataset_id in category_dataset_ids:
    try:
        frame, info = read_dataset(BY_ID[dataset_id])
        if not frame.empty:
            category_data[dataset_id] = frame
            dataset_infos[dataset_id] = info or {}
    except DatabaseError as exc:
        log.warning("Could not read %s: %s", dataset_id, exc)

etl_outcomes = st.session_state.etl_status.get(category, {})
category_live_ready = (
    len(etl_outcomes) == len(category_dataset_ids)
    and bool(category_dataset_ids)
    and all("error" not in etl_outcomes.get(dataset_id, {}) for dataset_id in category_dataset_ids)
    and all(dataset_id in category_data for dataset_id in category_dataset_ids)
)
st.markdown('<div id="pipeline-status"></div>', unsafe_allow_html=True)
with st.expander(f"{category} data status", expanded=False):
    for dataset_id in category_dataset_ids:
        outcome = etl_outcomes.get(dataset_id)
        if outcome and "error" in outcome:
            st.error(f"{DATASET_TITLES[dataset_id]}: {outcome['error']}")
        elif outcome:
            info = outcome["info"]
            st.success(f"{DATASET_TITLES[dataset_id]}: {info['loaded_count']:,} records loaded from live API.")
        elif dataset_id in dataset_infos:
            info = dataset_infos[dataset_id]
            st.info(f"{DATASET_TITLES[dataset_id]}: {len(category_data[dataset_id]):,} stored records. Fetch this category to refresh live data.")
        else:
            st.warning(f"{DATASET_TITLES[dataset_id]}: no processed dataset found. Fetch category data first.")

# Each task trains only its own target/model, using the shared category refresh.
task_datasets = {dataset_id: category_data[dataset_id] for dataset_id in task.datasets if dataset_id in category_data}
task_data_ready = len(task_datasets) == len(task.datasets) and bool(task_datasets)
task_live_ready = (
    len(etl_outcomes) == len(category_dataset_ids)
    and all(dataset_id in etl_outcomes and "error" not in etl_outcomes[dataset_id] for dataset_id in task.datasets)
    and all(dataset_id in category_data for dataset_id in task.datasets)
)
st.markdown('<div id="training"></div><div class="subhead"><span class="subhead-title">Model training</span><span class="subhead-note">Explicit user action required</span></div>', unsafe_allow_html=True)
existing = load_model(task)
if existing:
    m = existing["metadata"]
    st.caption(f"Saved model available · {m['algorithm']} · trained {m['trained_at'][:19].replace('T', ' ')} UTC")
else:
    st.caption(f"Selected algorithm: {task.algorithm}. No trained model is available for this prediction target yet.")

train_col, info_col = st.columns([1, 2])
with train_col:
    train_clicked = st.button("Train Model", key=f"train_{task.key}", type="primary", width="stretch", disabled=not (task_live_ready and task_data_ready))
with info_col:
    if not task_live_ready:
        st.info(f"Fetch {category} data first. One category fetch supplies all its sub-tabs; only tasks whose required datasets succeeded can be trained.")
    elif not task_data_ready:
        st.warning("The required dataset for this prediction task is not available.")
    else:
        st.caption("This action preprocesses the selected task's dataset, trains only its model, evaluates it and saves the model artifact.")

if train_clicked:
    with st.spinner("Preprocessing the task dataset, training and evaluating the model…"):
        try:
            metadata = train_task(task, task_datasets)
            st.session_state.trained_status[task.key] = metadata
            st.session_state.needs_retrain[task.key] = False
            st.success("Training completed. This task's model and preprocessing pipeline have been saved.")
        except Exception as exc:
            log.exception("Model training failed for %s", task.key)
            st.error(f"Training could not be completed: {exc}")

artifact = load_model(task)
metadata = artifact["metadata"] if artifact else None
if artifact:
    metrics = metadata["metrics"]
    st.markdown('<div class="subhead"><span class="subhead-title">Training evaluation</span></div>', unsafe_allow_html=True)
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("CV MAE (model)", f"{metrics['cv_mae_mean']:.4g}")
    kpi_cols[1].metric("CV MAE (median baseline)", f"{metrics['baseline_cv_mae_mean']:.4g}")
    kpi_cols[2].metric("Folds beating baseline", f"{metrics['share_of_folds_beating_baseline']:.0%}")
    kpi_cols[3].metric("Usable rows", f"{metrics['usable_rows']:,}")
    if metadata["reliable"]:
        st.success("The model beats the median baseline across cross-validation folds. This is not a guarantee of future performance.")
    else:
        st.warning(f"No reliable estimate for this task: {metadata['reason']}.")
    st.caption(f"{metrics['cv_scheme']} · Target: {metadata['target']} · Inputs used for training: {', '.join(metadata.get('input_fields', metadata['features']))}")

st.markdown('<div id="providers"></div><div id="predictions"></div><div id="model-inputs"></div><div class="subhead"><span class="subhead-title">Make a prediction</span><span class="subhead-note">Available after successful training</span></div>', unsafe_allow_html=True)
if not artifact:
    st.info("Train this prediction task first. Predictions are disabled until its model is available.")
elif st.session_state.needs_retrain.get(task.key, False):
    st.warning("New live data has been fetched for this category. Retrain this task before making predictions.")
elif not metadata["reliable"]:
    st.info("Predictions are disabled because this task did not pass the reliability checks above.")
else:
    values = {}
    combined = combine_task_data(task, task_datasets) if task_data_ready else pd.DataFrame()
    with st.form(f"prediction_form_{task.key}"):
        if "model_name" in metadata.get("input_fields", []):
            creators = sorted(combined.get("creator", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
            c1, c2 = st.columns(2)
            with c1:
                values["creator"] = st.selectbox("Creator / Provider", creators if creators else ["Unknown"])
            with c2:
                values["model_name"] = st.text_input("Model name", placeholder="e.g. Example Model Pro 2.0")
            st.caption("Name-based features (tier and keyword indicators) are derived from the model name. The arena endpoints do not provide verified resolution, latency or hardware specifications, so those are not used as inputs.")
        else:
            input_features = metadata["features"]
            form_cols = st.columns(2)
            for index, feature in enumerate(input_features):
                col = form_cols[index % 2]
                series = combined[feature] if feature in combined else pd.Series(dtype="object")
                if feature in metadata["numeric_features"]:
                    numeric = pd.to_numeric(series, errors="coerce").dropna()
                    default = float(numeric.median()) if not numeric.empty else 0.0
                    low = float(numeric.min()) if not numeric.empty else 0.0
                    high = float(numeric.max()) if not numeric.empty else max(default * 2, 1.0)
                    with col:
                        values[feature] = st.number_input(feature.replace("_", " ").title(), value=default, help=f"Observed training-data range: {low:.4g} to {high:.4g}")
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist()) if not series.empty else []
                    with col:
                        if feature in ("is_multimodal", "accepts_image", "accepts_audio", "accepts_video", "accepts_file"):
                            options = ["False", "True"]
                        if options:
                            values[feature] = st.selectbox(feature.replace("_", " ").title(), options, index=0)
                            if options == ["False", "True"]:
                                values[feature] = values[feature] == "True"
                        else:
                            values[feature] = st.text_input(feature.replace("_", " ").title())
        submitted = st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)
    if submitted:
        try:
            if not values.get("model_name", "").strip() and "model_name" in values:
                st.error("Please enter a model name.")
            else:
                predicted = predict_task(task, values, artifact=artifact)
                result = {
                    "prediction_id": len(st.session_state.prediction_history) + 1,
                    "category": task.category, "task": task.label, "target": task.target,
                    "predicted_value": predicted, "algorithm": metadata["algorithm"],
                    "trained_at": metadata["trained_at"], "predicted_at": datetime.now(timezone.utc).isoformat(),
                    "inputs": json.dumps(values, default=str),
                }
                st.session_state.prediction_history.insert(0, result)
                st.success(f"Estimated {task.target}: {predicted:,.5g}")
                st.caption("This is a model-based estimate, not an official benchmark result.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# Downloadable prediction records. No user account or remote result storage is required.
if st.session_state.prediction_history:
    st.markdown('<div id="prediction-history"></div>', unsafe_allow_html=True)
    st.markdown('<div class="subhead"><span class="subhead-title">Prediction history</span><span class="subhead-note">This browser session</span></div>', unsafe_allow_html=True)
    history = pd.DataFrame(st.session_state.prediction_history)
    visible_history = history[["category", "task", "target", "predicted_value", "algorithm", "predicted_at"]]
    # Render an HTML table so every cell and the header inherit the active app theme.
    headers = ["Category", "Prediction task", "Target", "Predicted value", "Algorithm", "Predicted at"]
    table_parts = ['<div class="history-table-wrap"><table class="history-table"><thead><tr>']
    table_parts.extend(f'<th>{html.escape(label)}</th>' for label in headers)
    table_parts.append('</tr></thead><tbody>')
    for row in visible_history.itertuples(index=False, name=None):
        table_parts.append('<tr>')
        for value in row:
            if isinstance(value, float):
                rendered = f"{value:,.5g}"
            else:
                rendered = str(value)
            table_parts.append(f'<td>{html.escape(rendered)}</td>')
        table_parts.append('</tr>')
    table_parts.append('</tbody></table></div>')
    st.markdown(''.join(table_parts), unsafe_allow_html=True)
    csv_bytes = history.to_csv(index=False).encode("utf-8-sig")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", data=csv_bytes, file_name="ai_model_lens_predictions.csv", mime="text/csv", use_container_width=True)
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
        styles = __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()
        story = [Paragraph("AI Models Lens — Prediction Report", styles["Title"]), Spacer(1, 8), Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]), Spacer(1, 12)]
        rows = [["Category", "Task", "Target", "Prediction", "Algorithm", "Predicted at"]]
        for row in st.session_state.prediction_history:
            rows.append([str(row["category"]), str(row["task"]), str(row["target"]), f"{row['predicted_value']:.6g}", str(row["algorithm"]), str(row["predicted_at"])[:19]])
        table = Table(rows, repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12806C")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#DAD4C5")), ("FONTSIZE", (0,0), (-1,-1), 7), ("VALIGN", (0,0), (-1,-1), "TOP"), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2EFE7")])]))
        story.extend([table, Spacer(1, 10), Paragraph("Predictions are estimates generated by a machine-learning model and are not official benchmark results.", styles["Italic"])])
        doc.build(story)
        c2.download_button("Download PDF", data=pdf_buffer.getvalue(), file_name="ai_model_lens_predictions.pdf", mime="application/pdf", use_container_width=True)
    except ImportError:
        c2.warning("Install reportlab to enable PDF exports.")

st.markdown('<div class="attribution">AI Model Lens · Data sources: OpenRouter and Artificial Analysis. Benchmark data remains subject to the providers’ terms.</div>', unsafe_allow_html=True)
