"""Plant Disease Detection: validated upload, preprocessing, CNN inference, explanation."""
from __future__ import annotations

import importlib.util
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from src import disease_model as dm
from src import storage
from src.ui import disclaimer, page_title


def render() -> None:
    page_title("Plant Disease Detection", "Upload a clear photo of a single leaf (PlantVillage-trained CNN).")
    disclaimer("disease")
    if importlib.util.find_spec("tensorflow") is None:
        st.warning("TensorFlow is not installed, so this optional module is disabled. All other modules work.", icon="📦")
        st.code("pip install -r requirements-dl.txt", language="bash")
        return
    if not dm.disease_model_available():
        st.warning("No trained disease model found.", icon="🧠")
        st.code("python scripts/download_datasets.py --plantvillage\npython scripts/train_disease_model.py", language="bash")
        return
    up = st.file_uploader(f"Leaf image (JPG/PNG, max {settings.MAX_UPLOAD_MB:g} MB)", type=list(settings.ALLOWED_IMAGE_TYPES))
    st.caption("The image is processed in memory and is not saved.")
    if up is not None:
        try:
            img = dm.validate_upload(up.getvalue(), up.name)
        except dm.ImageValidationError as e:
            st.error(str(e), icon="🚫")
            return
        a, b = st.columns(2)
        a.image(img, caption=f"{up.name} ({img.size[0]}×{img.size[1]})")
        for w in dm.quality_warnings(img):
            st.warning(w, icon="⚠️")
        with st.spinner("Analysing…"):
            res = dm.predict_image(img)
        top = res["top"]
        with b:
            st.markdown(f"### {top[0]['plant']}: {top[0]['condition']}")
            st.metric("Confidence", f"{top[0]['probability']:.1%}")
            if res["low_confidence"]:
                st.warning("Low confidence. Retake the photo (single leaf, plain background, good light) and consult an expert.", icon="⚠️")
            fig = px.bar(pd.DataFrame(top), x="probability", y="condition", orientation="h", range_x=[0, 1], color_discrete_sequence=["#2E7D32"])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig)
        info = res["info"]
        if info:
            st.subheader(info["name"])
            st.write(info["explanation"])
            c = st.columns(3)
            for col, title, key in zip(c, ("Possible symptoms", "Prevention", "Suggested next steps"), ("symptoms", "prevention", "next_steps")):
                col.markdown(f"**{title}**")
                for s in info[key]:
                    col.markdown(f"- {s}")
        else:
            st.info("No explanation text is available for this class.")
        st.caption("Preliminary result. Verify with an agricultural expert before acting.")
        storage.log_event("disease", f"{top[0]['plant']}: {top[0]['condition']} ({top[0]['probability']:.0%})")
    mp = settings.RESULTS_DIR / "disease_model_metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        t = m["test_metrics"]
        with st.expander("Model evaluation (held-out, leaf-grouped test split)"):
            st.write(f"Accuracy {t['accuracy']:.1%} · macro-F1 {t['macro_f1']:.2f} · top-3 {t['top3_accuracy']:.1%} · {m['classes'].__len__()} classes · "
                     f"ImageNet-pretrained: {m['imagenet_pretrained']} · images used: {m['images_used']:,} of {m['images_available']:,}")
            st.caption(m["caveat"])
