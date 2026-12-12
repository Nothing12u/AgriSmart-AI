"""Model Evaluation: reads the metrics written by real training runs. Nothing is hard-coded."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from src.ui import get_crop_metrics, page_title


def _metrics_table(d: dict) -> pd.DataFrame:
    return pd.DataFrame({k: [v] for k, v in d.items()}).T.rename(columns={0: "value"}).round(4)


def render() -> None:
    page_title("Model Evaluation", "All numbers come from executed training runs (docs/results/*.json).")
    m = get_crop_metrics()
    t1, t2 = st.tabs(["Crop model", "Disease model"])
    with t1:
        if not m:
            st.info("No evaluation yet. Run `python scripts/train_crop_model.py`.")
        else:
            sp = m["split"]
            st.markdown(f"**Best model:** `{m['best_model']}` · trained {m['created_utc']} · seed {sp['seed']}.  \n"
                        f"**Split:** {sp['method']} — {sp['train_rows']:,} train rows / {sp['train_districts']} districts, "
                        f"{sp['test_rows']:,} test rows / {sp['test_districts']} unseen districts.  \n"
                        f"**Classes:** {m['classes']['classes_kept']} modelled; {m['classes']['classes_dropped']} rare crops "
                        f"(< {m['classes']['min_rows']} rows, {m['classes']['rows_dropped_pct']:.2f}% of rows) excluded.")
            t, b = m["test_metrics"], m["baseline_test_metrics"]
            st.subheader("Held-out test districts")
            st.dataframe(pd.DataFrame({"Model": t, "Majority-class baseline": b}).round(4))
            st.subheader("Model comparison (grouped 5-fold CV by district, training split)")
            rows = [{"model": n, **{k.replace("_mean", ""): v for k, v in c.items() if k.endswith("_mean")}} for n, c in m["cv_by_district_on_train"].items() if c]
            st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
            s = m.get("stress_test_leave_state_out")
            if s:
                st.subheader("Stress test: leave-state-out (5 folds)")
                st.dataframe(pd.DataFrame([{k.replace("_mean", ""): v for k, v in s.items() if k.endswith("_mean")}]).round(4), hide_index=True)
                st.caption("Predicting for states never seen in training is much harder; this is the realistic lower bound for geographic transfer.")
            pc = pd.DataFrame(m["per_class"]).T.rename_axis("crop").reset_index().sort_values("f1")
            st.subheader("Per-class performance")
            st.plotly_chart(px.bar(pc, x="f1", y="crop", orientation="h", hover_data=["precision", "recall", "support", "train_rows"],
                                   color_discrete_sequence=["#2E7D32"], height=max(400, 22 * len(pc))))
            st.dataframe(pc.round(3), hide_index=True)
            cm = np.array(m["confusion_matrix"]["matrix"]); labs = m["confusion_matrix"]["labels"]
            n = st.slider("Confusion matrix: show N most frequent test classes", 5, len(labs), min(15, len(labs)))
            idx = np.argsort(-cm.sum(1))[:n]
            sub = cm[np.ix_(idx, idx)]
            norm = sub / np.maximum(sub.sum(1, keepdims=True), 1)
            st.plotly_chart(px.imshow(norm, x=[labs[i] for i in idx], y=[labs[i] for i in idx], color_continuous_scale="Greens",
                                      labels=dict(x="Predicted", y="Actual", color="Row share"), height=650, title="Row-normalised confusion matrix"))
            imp = pd.DataFrame(m["permutation_importance"]).head(15)
            st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", error_x="std", color_discrete_sequence=["#8D6E63"],
                                   title="Permutation importance (accuracy drop on held-out districts)").update_yaxes(autorange="reversed"))
            st.caption("Season dominates because crop calendars differ strongly between Kharif and Rabi. " + " ".join(m["notes"]))
    with t2:
        p = settings.RESULTS_DIR / "disease_model_metrics.json"
        if not p.exists():
            st.info("No disease-model evaluation yet. Run `python scripts/train_disease_model.py` (see Installation guide).")
        else:
            d = json.loads(p.read_text())
            st.markdown(f"**Backbone:** {d['backbone']} (ImageNet-pretrained: {d['imagenet_pretrained']}) · {d['image_size']}px · {d['images_used']:,} of {d['images_available']:,} images · splits {d['split_sizes']}")
            st.dataframe(_metrics_table(d["test_metrics"]))
            st.caption(d["caveat"] + f" Leaf grouping: {d['grouping']}")
            pc = pd.DataFrame(d["per_class"]).T.rename_axis("class").reset_index().sort_values("f1")
            st.plotly_chart(px.bar(pc, x="f1", y="class", orientation="h", color_discrete_sequence=["#2E7D32"], height=900))
