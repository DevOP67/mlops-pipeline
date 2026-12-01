"""Monitor: score a batch of flows and check it for drift against the training data."""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.client import ApiClient, ApiError, reference_path  # noqa: E402
from dashboard.ui import page_setup, require_model  # noqa: E402
from src.monitoring.io import REFERENCE_PREDICTION, DriftInputError, read_current, read_reference  # noqa: E402

page_setup("Monitor")
st.title("Monitor")
st.caption(
    "Upload traffic -- a CIC-IDS-style CSV, a parquet file, or the API's prediction log (PREDICTION_LOG_PATH JSONL). "
    "It is scored in batches and compared against the sample of training data the served model learned from."
)

client = ApiClient()
model = require_model(client)
feature_names = [f["name"] for f in model["features"]]

upload = st.file_uploader("Traffic file", type=["csv", "parquet", "jsonl"])
max_rows = st.number_input("Max rows to use", 100, 50_000, 5_000, step=500)
if upload is None:
    st.stop()

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / upload.name
    path.write_bytes(upload.getvalue())
    try:
        current = read_current(path, normalize="slug")
    except DriftInputError as exc:
        st.error(str(exc))
        st.stop()

if len(current) > max_rows:
    current = current.sample(int(max_rows), random_state=0)

missing = [f for f in feature_names if f not in current.columns]
st.write(
    f"**{len(current):,} rows**, {len(current.columns)} columns · "
    f"{len(feature_names) - len(missing)} of the model's features present"
)
if missing:
    st.warning(
        f"Missing {len(missing)} feature(s), e.g. {missing[:5]}. "
        "Batch scoring needs all of them; drift uses what is present."
    )

score_tab, drift_tab = st.tabs(["Batch predictions", "Drift report"])

with score_tab:
    if missing:
        st.info("Cannot score without every feature column.")
    elif st.button("Score batch", type="primary"):
        clean = current[feature_names].apply(pd.to_numeric, errors="coerce")
        clean = clean.replace([float("inf"), float("-inf")], pd.NA).dropna()
        dropped = len(current) - len(clean)
        try:
            with st.spinner(f"Scoring {len(clean):,} flows..."):
                predictions = client.predict_batch(clean.to_dict(orient="records"))
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
        labels = pd.Series([p["prediction"] for p in predictions], name="prediction")
        flagged = sum(1 for p in predictions if p.get("out_of_distribution"))
        a, b, c = st.columns(3)
        a.metric("Scored", f"{len(predictions):,}")
        b.metric("Non-benign", f"{(labels.str.upper() != 'BENIGN').mean():.1%}")
        c.metric("Out of training range", f"{flagged / max(len(predictions), 1):.1%}")
        if dropped:
            st.caption(f"{dropped} rows with missing/non-finite values were skipped, as in training.")
        st.bar_chart(labels.value_counts())
        if REFERENCE_PREDICTION in current.columns:
            st.caption("The file also carries logged predictions; compare against the column above.")

with drift_tab:
    ref_file = reference_path()
    if not ref_file.exists():
        st.info(
            f"No reference sample at `{ref_file}`. It ships in the model release bundle; set ARTIFACTS_DIR "
            "to the folder the bundle was extracted into."
        )
        st.stop()
    threshold = st.slider("Max share of drifted features", 0.05, 0.9, 0.3, 0.05)
    if st.button("Run drift check", type="primary"):
        from src.pipeline.drift import run_drift

        reference = read_reference(ref_file)
        with tempfile.TemporaryDirectory() as out, st.spinner("Running Evidently..."):
            try:
                summary = run_drift(reference, current, max_drift_share=threshold, out_dir=out)
            except DriftInputError as exc:
                st.error(str(exc))
                st.stop()
            html = Path(summary.html_path).read_text(encoding="utf-8")

        verdict = st.error if summary.drift_detected else st.success
        verdict(
            f"{'Drift detected' if summary.drift_detected else 'No significant drift'}: "
            f"{summary.n_drifted}/{summary.n_columns} features drifted (share {summary.drift_share:.2f}, "
            f"threshold {threshold:.2f})."
        )
        if summary.drifted_columns:
            st.write("Drifted: " + ", ".join(f"`{c}`" for c in summary.drifted_columns))
        st.download_button("Download HTML report", html, file_name="drift_report.html", mime="text/html")
        components.html(html, height=900, scrolling=True)
