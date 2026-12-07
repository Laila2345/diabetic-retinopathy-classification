"""Streamlit interface: upload a fundus image, see the predicted grade, the probabilities and Grad-CAM."""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retina.config import DISCLAIMER  # noqa: E402
from retina.predict import Predictor, load_image  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.keras"))

st.set_page_config(page_title="Dépistage de la rétinopathie diabétique", page_icon="👁️", layout="wide")
st.title("👁️ Classification de la rétinopathie diabétique")
st.caption("ResNet50 + transfer learning · 5 stades de sévérité · explication Grad-CAM")
st.warning(DISCLAIMER)


@st.cache_resource(show_spinner="Chargement du modèle…")
def predictor() -> Predictor:
    return Predictor(MODEL_PATH)


try:
    model = predictor()
except FileNotFoundError as exc:
    st.error(f"Modèle introuvable. {exc}")
    st.stop()

uploaded = st.file_uploader("Image du fond d'œil (PNG ou JPG)", type=["png", "jpg", "jpeg"])
if uploaded:
    try:
        image = load_image(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    with st.spinner("Analyse…"):
        result = model.predict(image)
        heatmap = model.gradcam(image, result["prediction"]["grade"])
    best = result["prediction"]
    st.subheader(f"Résultat : {best['label']} — {best['probability']:.1%}")
    col1, col2, col3 = st.columns(3)
    col1.image(image, caption="Image analysée", width=300)
    col2.image(heatmap, caption="Grad-CAM : zones qui ont le plus influencé la décision", width=300)
    with col3:
        st.write("**Probabilités par stade**")
        for row in sorted(result["probabilities"], key=lambda r: r["grade"]):
            st.progress(row["probability"], text=f"{row['grade']} · {row['label']} : {row['probability']:.1%}")
