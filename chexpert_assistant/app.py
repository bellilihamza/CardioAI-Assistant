"""
Assistant IA – Diagnostic de Cardiomégalie sur Radiographies Thoraciques
========================================================================
Application Streamlit complète avec :
  - Classification ResNet18 (Normal / Cardiomégalie)
  - Calcul du Ratio Cardio-Thoracique (CTR)
  - Visualisation Grad-CAM
  - Génération de rapport PDF
  - Historique de session
  - Mode Patient / Médecin
  - Bilingue Français / Anglais
"""

import os
import sys
import datetime
import io

import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── Chemin du projet ─────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Imports projet ────────────────────────────────────────────────────────────
from models.classifier    import load_model, predict, apply_gradcam_overlay
from utils.ctr_calculator import calculate_ctr
from utils.image_processing import load_image, enhance_xray, resize_for_display, numpy_to_pil
from utils.report_generator import generate_pdf
from templates.advice_templates import get_advice


# =============================================================================
# CONFIGURATION STREAMLIT
# =============================================================================
st.set_page_config(
    page_title="Assistant Cardiomégalie – IA",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# CHARGEMENT CSS
# =============================================================================
def load_css():
    css_path = os.path.join(PROJECT_ROOT, "static", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()


# =============================================================================
# TRADUCTIONS
# =============================================================================
T = {
    "fr": {
        "title":         "🫀 Assistant Diagnostic – Cardiomégalie",
        "subtitle":      "Intelligence Artificielle pour l'analyse de radiographies thoraciques",
        "upload_label":  "📂 Téléverser une radiographie thoracique",
        "upload_hint":   "Formats acceptés : JPG, PNG, DICOM (converti)",
        "analyze_btn":   "🔍 Analyser la radiographie",
        "analyzing":     "Analyse en cours...",
        "tab_diag":      "📋 Diagnostic",
        "tab_ctr":       "📐 Mesures CTR",
        "tab_gradcam":   "🔥 Grad-CAM",
        "tab_hist":      "📜 Historique",
        "download_pdf":  "📄 Télécharger le rapport PDF",
        "patient_name":  "Nom du patient",
        "mode_label":    "Mode d'affichage",
        "mode_patient":  "👤 Patient",
        "mode_doctor":   "👨‍⚕️ Médecin",
        "lang_label":    "Langue",
        "sidebar_title": "Paramètres",
        "prob_label":    "Probabilité",
        "ctr_label":     "Ratio CTR",
        "severity":      "Sévérité",
        "heart_width":   "Largeur cœur",
        "thorax_width":  "Largeur thorax",
        "history_title": "Historique des consultations",
        "no_history":    "Aucune consultation enregistrée.",
        "image_preview": "Aperçu de la radiographie",
        "enhanced_img":  "Image améliorée",
        "annot_img":     "Mesures CTR",
        "gradcam_img":   "Carte Grad-CAM",
        "recommendations": "Recommandations",
        "causes":        "Causes possibles",
        "tests":         "Examens recommandés",
        "disclaimer":    "⚠️ Ce système est une aide au diagnostic. Consultez un médecin pour confirmation.",
        "checkpoint":    "Chemin du modèle (.pth)",
        "no_image":      "⬆️ Veuillez téléverser une radiographie thoracique pour commencer l'analyse.",
        "ctr_interp":    "Interprétation du CTR",
        "doctor_note":   "Note clinique",
    },
    "en": {
        "title":         "🫀 Cardiomegaly Diagnostic Assistant",
        "subtitle":      "AI-powered chest X-ray analysis tool",
        "upload_label":  "📂 Upload a chest X-ray",
        "upload_hint":   "Accepted formats: JPG, PNG",
        "analyze_btn":   "🔍 Analyse X-ray",
        "analyzing":     "Analysing...",
        "tab_diag":      "📋 Diagnosis",
        "tab_ctr":       "📐 CTR Measurements",
        "tab_gradcam":   "🔥 Grad-CAM",
        "tab_hist":      "📜 History",
        "download_pdf":  "📄 Download PDF Report",
        "patient_name":  "Patient name",
        "mode_label":    "Display mode",
        "mode_patient":  "👤 Patient",
        "mode_doctor":   "👨‍⚕️ Doctor",
        "lang_label":    "Language",
        "sidebar_title": "Settings",
        "prob_label":    "Probability",
        "ctr_label":     "CTR Ratio",
        "severity":      "Severity",
        "heart_width":   "Heart width",
        "thorax_width":  "Thorax width",
        "history_title": "Consultation history",
        "no_history":    "No consultations recorded.",
        "image_preview": "X-ray preview",
        "enhanced_img":  "Enhanced image",
        "annot_img":     "CTR Measurements",
        "gradcam_img":   "Grad-CAM Map",
        "recommendations": "Recommendations",
        "causes":        "Possible causes",
        "tests":         "Recommended tests",
        "disclaimer":    "⚠️ This system assists diagnosis. Consult a doctor for confirmation.",
        "checkpoint":    "Model path (.pth)",
        "no_image":      "⬆️ Please upload a chest X-ray to begin analysis.",
        "ctr_interp":    "CTR Interpretation",
        "doctor_note":   "Clinical note",
    },
}


# =============================================================================
# SESSION STATE
# =============================================================================
if "history"      not in st.session_state: st.session_state.history      = []
if "lang"         not in st.session_state: st.session_state.lang         = "fr"
if "mode"         not in st.session_state: st.session_state.mode         = "patient"
if "last_result"  not in st.session_state: st.session_state.last_result  = None
if "patient_name" not in st.session_state: st.session_state.patient_name = "Anonyme"


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">🫀</div>
        <div class="sidebar-title">CardioAI Assistant</div>
        <div class="sidebar-subtitle">v1.0 · Powered by ResNet18</div>
        <hr class="sidebar-divider">
        """, unsafe_allow_html=True)

        lang_choice = st.selectbox(
            t("lang_label"),
            ["Français 🇫🇷", "English 🇬🇧"],
            index=0 if st.session_state.lang == "fr" else 1,
            key="lang_select",
        )
        st.session_state.lang = "fr" if "Français" in lang_choice else "en"

        mode_choice = st.radio(
            t("mode_label"),
            [t("mode_patient"), t("mode_doctor")],
            index=0 if st.session_state.mode == "patient" else 1,
            key="mode_radio",
        )
        st.session_state.mode = "patient" if t("mode_patient") in mode_choice else "doctor"

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        patient_name = st.text_input(
            t("patient_name"),
            value=st.session_state.patient_name,
            placeholder="Nom Prénom",
            key="pt_name_input",
        )
        st.session_state.patient_name = patient_name or "Anonyme"

        # Chemin checkpoint (mode médecin uniquement)
        if st.session_state.mode == "doctor":
            st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
            checkpoint = st.text_input(
                t("checkpoint"),
                value="",
                placeholder="models/best_model.pth",
                key="ckpt_input",
            )
            st.session_state.checkpoint = checkpoint
        else:
            st.session_state.checkpoint = ""

        # Infos système
        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
        with st.expander("ℹ️ À propos" if st.session_state.lang == "fr" else "ℹ️ About"):
            st.markdown("""
**Modèle :** ResNet18 fine-tuné  
**Dataset :** CheXpert (2 000 images)  
**Résolution :** 128×128  
**Précision :** ~85 %  
**CTR :** Méthode Canny + contours  

---
*Développé dans le cadre d'un projet de Deep Learning*
            """)


def t(key: str) -> str:
    """Shortcut de traduction."""
    return T[st.session_state.lang].get(key, key)


# =============================================================================
# HEADER
# =============================================================================
def render_header():
    st.markdown(f"""
    <div class="app-header">
        <h1>{t("title")}</h1>
        <p>{t("subtitle")}</p>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# UPLOAD SECTION
# =============================================================================
def render_upload() -> Image.Image | None:
    col_up, col_prev = st.columns([1, 1], gap="large")

    with col_up:
        st.markdown(f'<div class="section-title">{t("upload_label")}</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader(
            label="",
            type=["jpg", "jpeg", "png"],
            help=t("upload_hint"),
            key="file_uploader",
        )

        if uploaded:
            pil_img = load_image(uploaded.read())
            with col_prev:
                st.markdown(f'<div class="section-title">{t("image_preview")}</div>',
                            unsafe_allow_html=True)
                display_img = resize_for_display(pil_img, 400)
                st.image(display_img, use_container_width=True)
            return pil_img

    if not uploaded:
        with col_prev:
            st.markdown(f"""
            <div class="card" style="text-align:center; padding:60px 20px; color:#8fa3b8;">
                <div style="font-size:4rem; margin-bottom:16px;">🫀</div>
                <p style="font-size:1rem;">{t("no_image")}</p>
            </div>
            """, unsafe_allow_html=True)
    return None


# =============================================================================
# ANALYSE PRINCIPALE
# =============================================================================
def run_analysis(pil_image: Image.Image, checkpoint_path: str = "") -> dict:
    """Lance l'analyse complète et retourne un dict de résultats."""
    # 1. Modèle
    model = load_model(checkpoint_path if checkpoint_path else None)

    # 2. Prédiction + Grad-CAM
    pred = predict(model, pil_image)

    # 3. Overlay Grad-CAM
    gradcam_overlay = apply_gradcam_overlay(pil_image, pred["cam"])

    # 4. CTR
    ctr_result = calculate_ctr(pil_image)

    # 5. Conseils médicaux
    advice = get_advice(pred["class_idx"], ctr_result.ctr,
                        lang=st.session_state.lang)

    return {
        "prediction":     pred,
        "gradcam_overlay": gradcam_overlay,
        "ctr":            ctr_result,
        "advice":         advice,
        "timestamp":      datetime.datetime.now(),
        "patient_name":   st.session_state.patient_name,
        "pil_image":      pil_image,
    }


# =============================================================================
# AFFICHAGE DIAGNOSTIC
# =============================================================================
def render_diagnosis(result: dict):
    pred   = result["prediction"]
    advice = result["advice"]
    ctr    = result["ctr"]

    is_cardio = pred["class_idx"] == 1
    prob      = pred["probability"] * 100
    card_cls  = "card-cardio" if is_cardio else "card-normal"
    badge_cls = "diag-badge-cardio" if is_cardio else "diag-badge-normal"
    bar_cls   = "prob-bar-fill-red" if is_cardio else "prob-bar-fill"
    emoji     = advice["emoji"]

    # ── Badge diagnostic ──────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="card {card_cls}" style="text-align:center;">
        <span class="diag-badge {badge_cls}">{emoji}  {advice['status']}</span>
        <p style="font-size:1rem; margin:10px 0 4px 0;">{advice['message']}</p>
        <p style="font-size:0.85rem; color:#5a6a7e;">{advice['ctr_message']}</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Probabilité ───────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"""
        <div style="margin:8px 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                <span style="font-weight:600;">{t("prob_label")}</span>
                <span style="font-weight:700; color:{'#f44336' if is_cardio else '#1a8e5c'};">{prob:.1f}%</span>
            </div>
            <div class="prob-bar-container">
                <div class="prob-bar-fill {bar_cls}" style="width:{prob:.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Métriques ─────────────────────────────────────────────────────────────
    st.markdown("")
    mc1, mc2, mc3, mc4 = st.columns(4)
    ctr_color = "#f44336" if ctr.ctr >= 0.5 else "#1a8e5c"

    metrics = [
        (t("ctr_label"),     f"{ctr.ctr:.3f}", ctr_color),
        (t("severity"),      ctr.severity,      "#f57c00" if ctr.severity != "Normal" else "#1a8e5c"),
        (t("heart_width"),   f"{ctr.heart_width} px", "#0056b3"),
        (t("thorax_width"),  f"{ctr.thorax_width} px", "#0056b3"),
    ]
    for col, (label, val, color) in zip([mc1, mc2, mc3, mc4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color:{color};">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Recommandations ───────────────────────────────────────────────────────
    st.markdown("")
    col_r, col_i = st.columns([1, 1], gap="large")

    with col_r:
        st.markdown(f'<div class="section-title">💊 {t("recommendations")}</div>',
                    unsafe_allow_html=True)
        for rec in advice.get("recommendations", []):
            st.markdown(f"&nbsp;&nbsp;→ {rec}")

        # Causes (mode médecin ou cardiomégalie)
        if "possible_causes" in advice and (st.session_state.mode == "doctor" or is_cardio):
            st.markdown("")
            st.markdown(f'<div class="section-title">🔍 {t("causes")}</div>',
                        unsafe_allow_html=True)
            for c in advice["possible_causes"]:
                st.markdown(f"&nbsp;&nbsp;• {c}")

    with col_i:
        # Examens complémentaires (mode médecin)
        if "additional_tests" in advice and st.session_state.mode == "doctor":
            st.markdown(f'<div class="section-title">🧪 {t("tests")}</div>',
                        unsafe_allow_html=True)
            for t_item in advice["additional_tests"]:
                st.markdown(f"&nbsp;&nbsp;🔬 {t_item}")

        # Avertissement
        warn_color = "#fdecea" if is_cardio else "#e8f7f1"
        warn_border = "#f44336" if is_cardio else "#1a8e5c"
        st.markdown(f"""
        <div style="background:{warn_color}; border-left:4px solid {warn_border};
                    border-radius:8px; padding:14px 16px; margin-top:12px;">
            <p style="margin:0; font-size:0.88rem; font-weight:500;">{advice['warning']}</p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# AFFICHAGE CTR
# =============================================================================
def render_ctr(result: dict):
    ctr    = result["ctr"]
    pil_img = result["pil_image"]

    col_img, col_info = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown(f'<div class="section-title">📐 {t("annot_img")}</div>',
                    unsafe_allow_html=True)
        annot_pil = numpy_to_pil(ctr.annotated_image)
        st.image(annot_pil, use_container_width=True)

    with col_info:
        st.markdown(f'<div class="section-title">📊 {t("ctr_interp")}</div>',
                    unsafe_allow_html=True)

        # Jauge CTR
        ctr_val = ctr.ctr
        gauge_color = (
            "#1a8e5c" if ctr_val < 0.50 else
            "#f57c00" if ctr_val < 0.55 else
            "#e53935" if ctr_val < 0.60 else
            "#b71c1c"
        )
        pct = min(ctr_val / 0.7 * 100, 100)

        st.markdown(f"""
        <div class="card" style="text-align:center;">
            <div class="metric-value" style="color:{gauge_color}; font-size:2.5rem;">
                {ctr_val:.3f}
            </div>
            <div class="metric-label">Cardiothoracic Ratio</div>
            <div class="prob-bar-container" style="margin-top:14px;">
                <div class="prob-bar-fill" style="width:{pct:.1f}%; background:{gauge_color};"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#8fa3b8; margin-top:4px;">
                <span>0.0</span>
                <span style="color:{gauge_color}; font-weight:700;">▲ {ctr_val:.3f}</span>
                <span>0.7+</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Table des seuils
        st.markdown(f"""
        | CTR | Interprétation | Sévérité |
        |-----|---------------|----------|
        | < 0.50  | ✅ Normal          | Normal   |
        | 0.50–0.55 | ⚠️ Léger         | Léger    |
        | 0.55–0.60 | ⚠️ Modéré        | Modéré   |
        | > 0.60  | 🔴 Sévère          | Sévère   |
        """)

        st.markdown("---")
        st.markdown(f"""
        **{t('heart_width')} :** `{ctr.heart_width} px`  
        **{t('thorax_width')} :** `{ctr.thorax_width} px`  
        **{t('severity')} :** `{ctr.severity}`
        """)


# =============================================================================
# AFFICHAGE GRAD-CAM
# =============================================================================
def render_gradcam(result: dict):
    pred    = result["prediction"]
    cam_arr = result["gradcam_overlay"]
    pil_img = result["pil_image"]

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(f'<div class="section-title">{t("image_preview")}</div>',
                    unsafe_allow_html=True)
        st.image(pil_img.convert("RGB"), use_container_width=True)

    with col2:
        st.markdown(f'<div class="section-title">{t("gradcam_img")}</div>',
                    unsafe_allow_html=True)
        st.image(cam_arr, use_container_width=True)

    with col3:
        st.markdown('<div class="section-title">🎨 Colormap</div>',
                    unsafe_allow_html=True)
        # Afficher la heatmap seule
        raw_cam = pred["cam"]
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(pil_img.convert("L"), cmap="gray")
        cam_up = np.array(
            Image.fromarray((raw_cam * 255).astype(np.uint8)).resize(
                pil_img.size, Image.BILINEAR
            )
        ) / 255.0
        ax.imshow(cam_up, cmap="jet", alpha=0.5)
        ax.axis("off")
        fig.tight_layout(pad=0)
        st.pyplot(fig)
        plt.close(fig)

    # Explication Grad-CAM
    st.markdown("""
    ---
    > **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) : les zones en **rouge/jaune** 
    > correspondent aux régions qui ont le plus influencé la décision du modèle. 
    > Les zones **bleues** ont peu contribué au diagnostic.
    """)


# =============================================================================
# HISTORIQUE
# =============================================================================
def render_history():
    history = st.session_state.history
    st.markdown(f'<div class="section-title">📜 {t("history_title")}</div>',
                unsafe_allow_html=True)

    if not history:
        st.info(t("no_history"))
        return

    for i, h in enumerate(reversed(history[-5:])):
        is_c    = h["class_idx"] == 1
        emoji   = "🔴" if is_c else "✅"
        color   = "#fdecea" if is_c else "#e8f7f1"
        border  = "#f44336" if is_c else "#1a8e5c"
        ts      = h["timestamp"].strftime("%d/%m/%Y %H:%M")
        prob    = h["probability"] * 100

        st.markdown(f"""
        <div style="background:{color}; border-left:4px solid {border};
                    border-radius:8px; padding:12px 16px; margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-weight:700;">{emoji}  {h['class_name']}</span>
                <span style="font-size:0.78rem; color:#8fa3b8;">{ts}</span>
            </div>
            <div style="font-size:0.85rem; margin-top:4px; color:#5a6a7e;">
                Patient : {h['patient_name']}  |  Prob. : {prob:.1f}%  |  CTR : {h['ctr']:.3f}  |  {h['severity']}
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# EXPORT PDF
# =============================================================================
def render_pdf_export(result: dict):
    if result is None:
        return

    st.markdown("")
    col_pdf, _ = st.columns([1, 2])
    with col_pdf:
        if st.button(t("download_pdf"), key="pdf_btn", use_container_width=True):
            with st.spinner("Génération du rapport PDF..."):
                try:
                    pdf_bytes = generate_pdf(
                        patient_name   = result["patient_name"],
                        prediction     = result["prediction"],
                        ctr_result     = result["ctr"],
                        pil_image      = result["pil_image"],
                        annotated_image = result["ctr"].annotated_image,
                        gradcam_image  = result["gradcam_overlay"],
                        advice         = result["advice"],
                        lang           = st.session_state.lang,
                    )
                    st.download_button(
                        label    = "💾 Sauvegarder le PDF",
                        data     = pdf_bytes,
                        file_name = f"rapport_{result['patient_name'].replace(' ', '_')}_{result['timestamp'].strftime('%Y%m%d_%H%M')}.pdf",
                        mime     = "application/pdf",
                        key      = "pdf_download",
                    )
                    st.success("✅ Rapport PDF généré avec succès !")
                except Exception as e:
                    st.error(f"Erreur PDF : {e}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    render_sidebar()
    render_header()

    st.markdown("---")

    # ── Upload ────────────────────────────────────────────────────────────────
    pil_image = render_upload()

    if pil_image is None:
        return

    # ── Bouton Analyser ───────────────────────────────────────────────────────
    st.markdown("")
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        analyze_clicked = st.button(
            t("analyze_btn"),
            key="analyze_btn",
            use_container_width=True,
        )

    if not analyze_clicked and st.session_state.last_result is None:
        return

    # ── Analyse ───────────────────────────────────────────────────────────────
    if analyze_clicked:
        checkpoint = getattr(st.session_state, "checkpoint", "")

        with st.spinner(t("analyzing")):
            try:
                result = run_analysis(pil_image, checkpoint_path=checkpoint)
                st.session_state.last_result = result

                # Ajout à l'historique
                st.session_state.history.append({
                    "class_idx":   result["prediction"]["class_idx"],
                    "class_name":  result["prediction"]["class_name"],
                    "probability": result["prediction"]["probability"],
                    "ctr":         result["ctr"].ctr,
                    "severity":    result["ctr"].severity,
                    "timestamp":   result["timestamp"],
                    "patient_name": result["patient_name"],
                })

            except Exception as e:
                st.error(f"❌ Erreur lors de l'analyse : {e}")
                st.exception(e)
                return

    result = st.session_state.last_result
    if result is None:
        return

    # ── Onglets résultats ─────────────────────────────────────────────────────
    st.markdown("---")
    tab_diag, tab_ctr, tab_cam, tab_hist = st.tabs([
        t("tab_diag"), t("tab_ctr"), t("tab_gradcam"), t("tab_hist")
    ])

    with tab_diag:
        render_diagnosis(result)
        render_pdf_export(result)

    with tab_ctr:
        render_ctr(result)

    with tab_cam:
        render_gradcam(result)

    with tab_hist:
        render_history()

    # ── Disclaimer ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center; font-size:0.78rem; color:#8fa3b8; padding:8px 0;">
        {t("disclaimer")}
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
