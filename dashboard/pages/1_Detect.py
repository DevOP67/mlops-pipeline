"""Detect: score one network flow and explain the decision."""

import json
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.client import ApiClient, ApiError  # noqa: E402
from dashboard.ui import page_setup, require_model  # noqa: E402

page_setup("Detect")
st.title("Detect")
st.caption("Score a single flow. The explanation shows which features pushed the model toward its answer.")

client = ApiClient()
model = require_model(client)
feature_names = [f["name"] for f in model["features"]]
examples = model.get("examples") or []


def parse_csv_row(text: str) -> dict:
    """Either 'header\\nvalues' (any column order, raw CIC headers fine) or bare values in feature order."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) >= 2:
        frame = pd.read_csv(StringIO("\n".join(lines[:2])))
        from src.utils.text import slugify

        frame.columns = [slugify(c) for c in frame.columns]
        return {k: v for k, v in frame.iloc[0].to_dict().items() if k in feature_names}
    values = [v.strip() for v in lines[0].split(",")]
    if len(values) != len(feature_names):
        raise ValueError(f"Expected {len(feature_names)} comma-separated values, got {len(values)}")
    return {name: float(v) for name, v in zip(feature_names, values)}


mode = st.radio("Input", ["Example from the test set", "Paste JSON", "Paste CSV row"], horizontal=True)
payload: dict | None = None

if mode == "Example from the test set":
    if not examples:
        st.warning("This model shipped no example rows. Use JSON or CSV input.")
    else:
        labels = [f"{i + 1}. true label: {e['label']}" for i, e in enumerate(examples)]
        pick = st.selectbox("Held-out flow", range(len(examples)), format_func=lambda i: labels[i])
        payload = dict(examples[pick]["features"])
        with st.expander("Feature values"):
            st.dataframe(pd.Series(payload, name="value"), use_container_width=True)
elif mode == "Paste JSON":
    seed = json.dumps(examples[0]["features"], indent=1) if examples else "{}"
    text = st.text_area("JSON object of feature values", seed, height=260)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
else:
    st.caption(
        f"Paste a header line plus one data line (raw CIC-IDS2017 export headers are fine), "
        f"or one line of {len(feature_names)} values in the API's feature order."
    )
    text = st.text_area("CSV", height=140)
    if text.strip():
        try:
            payload = parse_csv_row(text)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not parse the row: {exc}")

top_k = st.slider("Features to explain", 3, 15, 8)

if st.button("Analyze flow", type="primary", disabled=payload is None):
    explained = True
    try:
        with st.spinner("Scoring..."):
            result = client.explain(payload, top_k=top_k)
    except ApiError as exc:
        if exc.status == 501:
            explained = False
            result = client.predict(payload)
        elif exc.status == 422:
            st.error("The API rejected the input (validation failed).")
            st.json(exc.detail)
            st.stop()
        else:
            st.error(str(exc))
            st.stop()

    probabilities = result.get("probabilities") or {}
    confidence = max(probabilities.values()) if probabilities else None
    label = result["prediction"]
    is_benign = str(label).upper() == "BENIGN"

    left, right = st.columns([1, 2])
    with left:
        (st.success if is_benign else st.error)(f"### {label}")
        if confidence is not None:
            st.metric("Confidence", f"{confidence:.1%}")
            st.progress(min(max(confidence, 0.0), 1.0))
        st.caption(f"latency {result.get('latency_ms', 0):.1f} ms · model `{result['model']['name']}`")
    with right:
        if probabilities:
            probs = pd.Series(probabilities, name="probability").sort_values(ascending=False)
            st.bar_chart(probs, horizontal=True)

    for warning in result.get("warnings") or []:
        st.warning(f"Out of training range: {warning}")

    st.subheader("Why")
    if not explained:
        st.info("This model does not support exact explanations (/explain returned 501). Prediction only.")
    else:
        exp = result["explanation"]
        top = pd.DataFrame(exp["top_features"])
        st.caption(
            f"Exact TreeSHAP contributions toward **{exp['explained_class']}**, in raw-score (log-odds) units. "
            f"Base value {exp['base_value']:.3f} + all contributions = {exp['raw_score']:.3f}. "
            "Positive pushes toward this class, negative pushes away."
        )
        chart = top.set_index("feature")[["contribution"]].iloc[::-1]
        st.bar_chart(chart, horizontal=True)
        lead = top.iloc[0]
        st.markdown(
            f"The strongest factor was **{lead['feature']} = {lead['value']:g}**, which pushed the model "
            f"{'toward' if lead['contribution'] >= 0 else 'away from'} *{exp['explained_class']}* "
            f"by {abs(lead['contribution']):.3f}."
        )
        st.dataframe(top, use_container_width=True, hide_index=True)
