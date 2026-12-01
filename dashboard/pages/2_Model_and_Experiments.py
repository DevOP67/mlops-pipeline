"""Model & Experiments: what the served model is, how it scored, and how it got here."""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.client import ApiClient, bundle_json, mlflow_runs  # noqa: E402
from dashboard.ui import api_links, page_setup, require_model  # noqa: E402

page_setup("Model & Experiments")
st.title("Model & Experiments")

client = ApiClient()
model = require_model(client)

st.markdown(
    f"**{model['name']}** · trained {model.get('created_at', '?')[:19]} UTC · "
    f"git `{(model.get('git_sha') or 'unknown')[:10]}` · source `{model.get('source')}`"
)
api_links(client.base_url, os.getenv("MLFLOW_UI_URL"))

tab_eval, tab_imp, tab_runs, tab_schema = st.tabs(
    ["Evaluation", "Global importance", "Experiment runs", "Input schema"]
)

with tab_eval:
    metrics = model.get("metrics") or {}
    if metrics:
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f"{value:.4f}")

    bundle_metrics = bundle_json("metrics.json") or {}
    per_class = bundle_metrics.get("per_class")
    if per_class:
        st.subheader("Per-class report")
        st.caption("Recall on the rare attack classes is the number that matters for an IDS.")
        rows = {k: v for k, v in per_class.items() if isinstance(v, dict) and k not in ("macro avg", "weighted avg")}
        frame = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
        frame["support"] = frame["support"].astype(int)
        st.dataframe(
            frame.sort_values("support"),
            use_container_width=True,
            column_config={
                c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f")
                for c in ("precision", "recall", "f1-score")
            },
        )

    cm = bundle_json("confusion_matrix.json")
    if cm:
        st.subheader("Confusion matrix")
        st.caption("Rows: true class. Columns: predicted class. Held-out split, real class mix.")
        matrix = pd.DataFrame(cm["matrix"], index=cm["labels"], columns=cm["labels"])
        # No pandas Styler here: background_gradient needs matplotlib, which the
        # dashboard image deliberately does not install.
        as_share = st.toggle("Show as share of each true class (row-normalised)", value=True)
        if as_share:
            shares = matrix.div(matrix.sum(axis=1).where(lambda s: s > 0), axis=0).fillna(0.0)
            st.dataframe(
                shares,
                use_container_width=True,
                column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.3f")
                    for c in shares.columns
                },
            )
        else:
            st.dataframe(matrix, use_container_width=True)

    if not per_class and not cm:
        st.info(
            "Per-class report and confusion matrix come from the model release bundle "
            "(ARTIFACTS_DIR). They are not available in this deployment."
        )

with tab_imp:
    imp = model.get("global_importance") or {}
    if not imp:
        st.info("This model has no global attributions (only LightGBM models are explained).")
    else:
        st.caption(
            f"Mean |SHAP| over {imp['n_rows']} held-out flows ({imp['method']}, {imp['output_space']}). "
            "How much each feature moves the model's output on average -- not a causal claim."
        )
        scope = st.selectbox("Scope", ["overall"] + sorted(imp["per_class"]))
        values = imp["overall"] if scope == "overall" else imp["per_class"][scope]
        n = st.slider("Top features", 5, min(40, len(values)), min(15, len(values)))
        series = pd.Series(values, name="mean |SHAP|").head(n).iloc[::-1]
        st.bar_chart(series, horizontal=True)

with tab_runs:
    runs, source = mlflow_runs()
    if source.startswith("live"):
        st.success(f"Live MLflow tracking server ({source[6:]}).")
    elif source == "snapshot":
        st.info(
            "No tracking server is reachable from this deployment, so this is the snapshot of recent runs "
            "packaged with the model release. Run `docker compose up` locally for the live MLflow UI."
        )
    if not runs:
        st.warning("No experiment runs available.")
    else:
        rows = []
        for r in runs:
            row = {
                "run": r["run_id"][:8],
                "started": datetime.fromtimestamp(r["start_time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "status": r["status"],
            }
            row.update({f"m:{k}": v for k, v in r["metrics"].items()})
            row.update({f"p:{k.split('__')[-1]}": v for k, v in r["params"].items() if "__class" not in k})
            rows.append(row)
        frame = pd.DataFrame(rows)
        metric_cols = [c for c in frame.columns if c.startswith("m:")]
        if metric_cols:
            pick = st.selectbox(
                "Metric over time",
                metric_cols,
                index=metric_cols.index("m:f1_macro") if "m:f1_macro" in metric_cols else 0,
            )
            st.line_chart(frame.iloc[::-1].set_index("started")[pick])
        st.dataframe(frame, use_container_width=True, hide_index=True)

with tab_schema:
    st.caption("Request fields for POST /predict and /explain, with the ranges seen in training.")
    schema = pd.DataFrame(
        [
            {
                "feature": f["name"],
                "dtype": f["dtype"],
                "train min": f["training_range"][0],
                "train max": f["training_range"][1],
            }
            for f in model["features"]
        ]
    )
    st.dataframe(schema, use_container_width=True, hide_index=True)
