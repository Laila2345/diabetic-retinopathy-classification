"""Streamlit interface: analyse a fundus image (grade, probabilities, Grad-CAM), browse the history, see the model's scores."""

import hashlib
import json
import os
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retina.config import CLASS_LABELS_FR, CLASS_NAMES, DISCLAIMER  # noqa: E402
from retina.history import History  # noqa: E402
from retina.predict import Predictor, load_image  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.keras"))
DOCS = ROOT / "docs"

SEVERITY = [  # (colour, short label, advice) for grades 0..4
    ("#10b981", "Sain", "Aucun signe de rétinopathie détecté. Contrôle annuel recommandé chez le patient diabétique."),
    ("#84cc16", "Léger", "Micro-anévrismes possibles. Surveillance rapprochée (6 à 12 mois)."),
    ("#f59e0b", "Modéré", "Lésions modérées. Avis ophtalmologique conseillé dans les prochains mois."),
    ("#f97316", "Sévère", "Lésions étendues. Consultation ophtalmologique rapide recommandée."),
    ("#ef4444", "Proliférant", "Néovascularisation suspectée. Consultation ophtalmologique urgente."),
]

st.set_page_config(page_title="RetinaScan · Rétinopathie diabétique", page_icon="👁️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: #f6f8fb; }
.block-container { padding-top: 1.6rem; max-width: 1200px; }
header[data-testid="stHeader"] { background: transparent; }
.hero { background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0e7490 100%); border-radius: 22px;
        padding: 30px 34px; color: #fff; margin-bottom: 18px; box-shadow: 0 18px 40px -18px rgba(15,23,42,.55); }
.hero h1 { font-size: 2.05rem; font-weight: 800; margin: 0 0 6px 0; color: #fff; letter-spacing: -0.02em; }
.hero p { margin: 0; color: #cbd5e1; font-size: 1rem; }
.chips { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #e2e8f0;
        padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 500; }
.card { background: #fff; border-radius: 18px; padding: 20px 22px; border: 1px solid #e5e9f0;
        box-shadow: 0 6px 22px -14px rgba(15,23,42,.25); margin-bottom: 14px; }
.result { display: flex; align-items: center; gap: 18px; }
.ring { width: 92px; height: 92px; border-radius: 50%; display: grid; place-items: center; flex-shrink: 0; }
.ring span { background: #fff; width: 72px; height: 72px; border-radius: 50%; display: grid; place-items: center;
             font-weight: 800; font-size: 1.15rem; color: #0f172a; }
.badge { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .78rem; font-weight: 700;
         color: #fff; letter-spacing: .02em; }
.result h2 { margin: 6px 0 4px 0; font-size: 1.45rem; font-weight: 700; color: #0f172a; }
.muted { color: #64748b; font-size: .9rem; }
.bar-row { margin: 10px 0; }
.bar-label { display: flex; justify-content: space-between; font-size: .88rem; color: #334155; margin-bottom: 4px; }
.bar-track { background: #eef2f7; border-radius: 999px; height: 10px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.kpi { background: #fff; border: 1px solid #e5e9f0; border-radius: 16px; padding: 16px 18px; }
.kpi .v { font-size: 1.7rem; font-weight: 800; color: #0f172a; }
.kpi .l { color: #64748b; font-size: .82rem; font-weight: 500; }
.hist { display: flex; align-items: center; gap: 14px; padding: 10px 4px; border-bottom: 1px solid #eef2f7; }
.hist img { width: 56px; height: 56px; border-radius: 12px; object-fit: cover; }
.hist .name { font-weight: 600; color: #0f172a; font-size: .92rem; }
.disclaimer { background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; border-radius: 12px;
              padding: 10px 14px; font-size: .85rem; margin-bottom: 16px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: #fff; border: 1px solid #e5e9f0; border-radius: 12px 12px 0 0;
                               padding: 8px 18px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #1e3a8a; border-bottom: 3px solid #1e3a8a; }
[data-testid="stFileUploader"] section { border-radius: 16px; border: 2px dashed #94a3b8; background: #fff; }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <h1>👁️ RetinaScan</h1>
  <p>Dépistage assisté de la rétinopathie diabétique à partir d'une image du fond d'œil.</p>
  <div class="chips"><span class="chip">ResNet50 · transfer learning</span><span class="chip">5 stades de sévérité</span>
  <span class="chip">Explication Grad-CAM</span><span class="chip">Historique SQLite</span></div>
</div>
<div class="disclaimer">⚠️ {escape(DISCLAIMER)}</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle…")
def predictor() -> Predictor:
    return Predictor(MODEL_PATH)


@st.cache_resource
def history() -> History:
    return History()


def probability_bars(probabilities) -> str:
    rows = []
    for row in sorted(probabilities, key=lambda r: r["grade"]):
        colour = SEVERITY[row["grade"]][0]
        rows.append(f"""<div class="bar-row"><div class="bar-label"><span>{row['grade']} · {escape(row['label'])}</span>
<b>{row['probability']:.1%}</b></div><div class="bar-track"><div class="bar-fill"
style="width:{row['probability'] * 100:.1f}%;background:{colour}"></div></div></div>""")
    return "".join(rows)


def result_card(best) -> str:
    colour, short, advice = SEVERITY[best["grade"]]
    pct = best["probability"] * 100
    return f"""<div class="card result">
<div class="ring" style="background:conic-gradient({colour} {pct:.1f}%, #eef2f7 0)"><span>{pct:.0f}%</span></div>
<div><span class="badge" style="background:{colour}">Stade {best['grade']} · {short}</span>
<h2>{escape(best['label'])}</h2><div class="muted">{advice}</div></div></div>"""


def kpi(value, label) -> str:
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


tab_analyse, tab_history, tab_model = st.tabs(["🔬 Analyse", "🕘 Historique", "📊 Performances du modèle"])

with tab_analyse:
    try:
        model = predictor()
    except FileNotFoundError as exc:
        st.error(f"Modèle introuvable. {exc}")
        model = None
    save = st.toggle("Enregistrer l'analyse dans l'historique", value=True)
    uploaded = st.file_uploader("Déposez une image du fond d'œil", type=["png", "jpg", "jpeg", "webp"])
    if uploaded and model is not None:
        data = uploaded.getvalue()
        try:
            image = load_image(data)
        except ValueError as exc:
            st.error(str(exc))
            image = None
    if uploaded and model is not None and image is not None:
        key = hashlib.sha1(data).hexdigest()
        cached = st.session_state.get("last")
        if not cached or cached["key"] != key:
            with st.spinner("Analyse de l'image…"):
                result = model.predict(image)
                heatmap = model.gradcam(image, result["prediction"]["grade"])
            if save:
                history().add(uploaded.name, result, image)
            cached = st.session_state["last"] = {"key": key, "result": result, "heatmap": heatmap}
        result, heatmap = cached["result"], cached["heatmap"]

        st.markdown(result_card(result["prediction"]), unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1, 1.15], gap="medium")
        with col1:
            st.image(image, caption="Image analysée", use_container_width=True)
        with col2:
            st.image(heatmap, caption="Grad-CAM : zones qui ont guidé la décision", use_container_width=True)
        with col3:
            st.markdown(f'<div class="card"><b>Probabilités par stade</b>{probability_bars(result["probabilities"])}</div>',
                        unsafe_allow_html=True)
    if not uploaded:
        st.markdown('<div class="card muted">Formats acceptés : PNG, JPG, WEBP. L\'image est redimensionnée en '
                    '224×224 px puis classée en 5 stades ; la carte Grad-CAM montre les régions de la rétine '
                    'qui ont le plus influencé la prédiction.</div>', unsafe_allow_html=True)

with tab_history:
    store = history()
    stats = store.stats()
    by_grade = stats["by_grade"]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi(stats["total"], "Analyses réalisées"), unsafe_allow_html=True)
    k2.markdown(kpi(by_grade[0], "Sans rétinopathie"), unsafe_allow_html=True)
    k3.markdown(kpi(by_grade[1] + by_grade[2], "À surveiller (stades 1–2)"), unsafe_allow_html=True)
    k4.markdown(kpi(by_grade[3] + by_grade[4], "Urgents (stades 3–4)"), unsafe_allow_html=True)

    entries = store.list(limit=100, with_thumbnails=True)
    if not entries:
        st.info("Aucune analyse pour l'instant : déposez une image dans l'onglet Analyse.")
    else:
        st.write("")
        rows = []
        for e in entries:
            colour, short, _ = SEVERITY[e["grade"]]
            when = datetime.fromisoformat(e["created_at"]).strftime("%d/%m/%Y %H:%M")
            thumb = f'<img src="data:image/jpeg;base64,{e["thumbnail"]}">' if e["thumbnail"] else ""
            rows.append(f"""<div class="hist">{thumb}<div style="flex:1"><div class="name">{escape(e['filename'])}</div>
<div class="muted">{when} UTC · n°{e['id']}</div></div><span class="badge" style="background:{colour}">{short}</span>
<b style="width:64px;text-align:right">{e['confidence']:.1%}</b></div>""")
        st.markdown(f'<div class="card">{"".join(rows)}</div>', unsafe_allow_html=True)

        export = [{k: v for k, v in e.items() if k != "thumbnail"} for e in entries]
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("⬇️ Exporter (JSON)", json.dumps(export, ensure_ascii=False, indent=2),
                           file_name="historique-analyses.json", mime="application/json")
        if c2.button("🗑️ Vider l'historique"):
            store.clear()
            st.session_state.pop("last", None)
            st.rerun()

with tab_model:
    metrics_file = DOCS / "metrics.json"
    if not metrics_file.exists():
        st.info("Les métriques apparaissent ici après l'entraînement (docs/metrics.json).")
    else:
        m = json.loads(metrics_file.read_text())
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi(f"{m['accuracy']:.1%}", "Accuracy (test)"), unsafe_allow_html=True)
        k2.markdown(kpi(f"{m['macro_auc']:.3f}", "AUC macro (test)"), unsafe_allow_html=True)
        k3.markdown(kpi(f"{m['macro_f1']:.3f}", "F1 macro (test)"), unsafe_allow_html=True)
        k4.markdown(kpi(m["test_images"], "Images de test jamais vues"), unsafe_allow_html=True)
        st.write("")
        table = [{"Stade": f"{i} · {CLASS_LABELS_FR[n]}", "Précision": f"{m['per_class'][n]['precision']:.1%}",
                  "Rappel": f"{m['per_class'][n]['recall']:.1%}", "F1": f"{m['per_class'][n]['f1']:.1%}",
                  "AUC": f"{m['per_class'][n]['auc']:.3f}", "Images": m["per_class"][n]["support"]}
                 for i, n in enumerate(CLASS_NAMES)]
        st.dataframe(table, hide_index=True, use_container_width=True)
        figures = DOCS / "figures"
        c1, c2 = st.columns(2)
        for col, name, caption in ((c1, "confusion_matrix.png", "Matrice de confusion"),
                                   (c2, "roc_curves.png", "Courbes ROC un-contre-tous")):
            if (figures / name).exists():
                col.image(str(figures / name), caption=caption, use_container_width=True)
        if (figures / "training_curves.png").exists():
            st.image(str(figures / "training_curves.png"), caption="Courbes d'apprentissage",
                     use_container_width=True)
