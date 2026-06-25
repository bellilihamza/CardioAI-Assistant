"""
Génération de rapports médicaux PDF avec FPDF2.
"""

from __future__ import annotations

import io
import os
import datetime
import numpy as np
from PIL import Image

from fpdf import FPDF

# Couleurs
C_BLUE   = (0,   86, 179)
C_GREEN  = (26, 142,  92)
C_RED    = (220,  50,  50)
C_GRAY   = (100, 100, 100)
C_LGRAY  = (240, 240, 240)
C_BLACK  = (30,  30,  30)
C_WHITE  = (255, 255, 255)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pil_to_tmp(pil_img: Image.Image, path: str) -> str:
    """Sauvegarde temporairement une image PIL et retourne le chemin."""
    pil_img.save(path)
    return path


def _np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))


# ---------------------------------------------------------------------------
# Classe PDF
# ---------------------------------------------------------------------------

class MedicalPDF(FPDF):
    def __init__(self, patient_name: str = "Anonyme",
                 lang: str = "fr", **kwargs):
        super().__init__(**kwargs)
        self.patient_name = patient_name
        self.lang = lang
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(15, 15, 15)

    # ------------------------------------------------------------------
    def header(self):
        # Bande bleue en haut
        self.set_fill_color(*C_BLUE)
        self.rect(0, 0, 210, 22, "F")

        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*C_WHITE)
        self.set_y(6)
        self.cell(0, 10,
                  "🫀  Assistant IA – Diagnostic de Cardiomégalie",
                  align="C")
        self.ln(16)

        # Sous-header gris
        self.set_fill_color(*C_LGRAY)
        self.rect(0, 22, 210, 8, "F")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*C_GRAY)
        self.set_y(24)
        self.cell(0, 4,
                  f"Rapport généré le {datetime.datetime.now().strftime('%d/%m/%Y à %H:%M')}  |  Patient : {self.patient_name}",
                  align="C")
        self.ln(10)

    def footer(self):
        self.set_y(-18)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(*C_GRAY)
        self.cell(0, 4,
                  "⚠️  Ce rapport est une aide au diagnostic – il ne remplace pas l'avis d'un médecin qualifié.",
                  align="C")
        self.ln(4)
        self.cell(0, 4,
                  f"Page {self.page_no()}", align="C")

    # ------------------------------------------------------------------
    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*C_BLUE)
        self.set_fill_color(*C_LGRAY)
        self.cell(0, 8, f"  {title}", fill=True, ln=True)
        self.ln(2)

    def body_text(self, text: str, color=C_BLACK):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*color)
        self.multi_cell(0, 6, text)
        self.ln(1)

    def bullet(self, text: str, color=C_BLACK):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*color)
        self.cell(8)
        self.multi_cell(0, 6, f"• {text}")


# ---------------------------------------------------------------------------
# Génération du rapport
# ---------------------------------------------------------------------------

def generate_pdf(
    patient_name: str,
    prediction: dict,
    ctr_result,         # CTRResult
    pil_image: Image.Image,
    annotated_image: np.ndarray | None = None,
    gradcam_image: np.ndarray | None = None,
    advice: dict | None = None,
    lang: str = "fr",
) -> bytes:
    """
    Génère le rapport médical complet en PDF.

    Returns
    -------
    bytes : contenu du fichier PDF
    """
    import tempfile, os

    tmp_dir = tempfile.mkdtemp()

    pdf = MedicalPDF(patient_name=patient_name, lang=lang,
                     orientation="P", unit="mm", format="A4")
    pdf.add_page()

    # ------------------------------------------------------------------
    # 1. RÉSULTAT PRINCIPAL
    # ------------------------------------------------------------------
    is_cardio = prediction["class_idx"] == 1
    prob      = prediction["probability"] * 100
    color     = C_RED if is_cardio else C_GREEN

    pdf.section_title("📋 RÉSULTAT DU DIAGNOSTIC")

    status_text = "⚠️  CARDIOMÉGALIE DÉTECTÉE" if is_cardio else "✅  CŒUR NORMAL"
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*color)
    pdf.cell(0, 10, status_text, align="C", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*C_GRAY)
    pdf.cell(0, 6,
             f"Probabilité : {prob:.1f}%   |   Classe : {prediction['class_name']}",
             align="C", ln=True)
    pdf.ln(4)

    # Barre de probabilité
    bar_x, bar_y, bar_w, bar_h = 30, pdf.get_y(), 150, 6
    pdf.set_fill_color(230, 230, 230)
    pdf.rect(bar_x, bar_y, bar_w, bar_h, "F")
    pdf.set_fill_color(*color)
    pdf.rect(bar_x, bar_y, bar_w * (prob / 100), bar_h, "F")
    pdf.set_y(bar_y + bar_h + 4)
    pdf.ln(4)

    # ------------------------------------------------------------------
    # 2. CTR
    # ------------------------------------------------------------------
    pdf.section_title("📐 RATIO CARDIO-THORACIQUE (CTR)")

    ctr_color = C_RED if ctr_result.ctr >= 0.5 else C_GREEN
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*ctr_color)
    pdf.cell(0, 8, f"CTR = {ctr_result.ctr:.3f}", align="C", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*C_BLACK)
    rows = [
        ("Largeur du cœur",   f"{ctr_result.heart_width} px"),
        ("Largeur du thorax", f"{ctr_result.thorax_width} px"),
        ("Sévérité estimée",  ctr_result.severity),
        ("Seuil normal",      "CTR < 0.50"),
    ]
    for label, val in rows:
        pdf.cell(90, 6, label + " :", border=0)
        pdf.cell(0,  6, val,          border=0, ln=True)
    pdf.ln(4)

    # ------------------------------------------------------------------
    # 3. IMAGES
    # ------------------------------------------------------------------
    pdf.section_title("🖼️  IMAGES ANALYSÉES")

    # Image originale
    orig_path = os.path.join(tmp_dir, "orig.jpg")
    _pil_to_tmp(pil_image.convert("RGB").resize((256, 256)), orig_path)

    # Image annotée (CTR)
    annot_path = None
    if annotated_image is not None:
        annot_path = os.path.join(tmp_dir, "annot.jpg")
        _np_to_pil(annotated_image).resize((256, 256)).save(annot_path)

    # Grad-CAM
    cam_path = None
    if gradcam_image is not None:
        cam_path = os.path.join(tmp_dir, "cam.jpg")
        _np_to_pil(gradcam_image).resize((256, 256)).save(cam_path)

    # Disposition des images
    img_y = pdf.get_y()
    imgs  = [(orig_path, "Radiographie originale"),
             (annot_path, "Mesures CTR"),
             (cam_path, "Carte Grad-CAM")]

    col = 0
    positions = [(15, img_y), (75, img_y), (135, img_y)]
    for (path, caption), (px, py) in zip(imgs, positions):
        if path and os.path.exists(path):
            pdf.image(path, x=px, y=py, w=55, h=55)
            pdf.set_xy(px, py + 56)
            pdf.set_font("Helvetica", "I", 7)
            pdf.set_text_color(*C_GRAY)
            pdf.cell(55, 4, caption, align="C")
        col += 1
    pdf.set_y(img_y + 65)
    pdf.ln(4)

    # ------------------------------------------------------------------
    # 4. RECOMMANDATIONS
    # ------------------------------------------------------------------
    if advice:
        pdf.section_title("💊 RECOMMANDATIONS MÉDICALES")
        pdf.body_text(advice.get("message", ""))

        recs = advice.get("recommendations", [])
        if recs:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*C_BLACK)
            pdf.cell(0, 6, "Recommandations :", ln=True)
            for r in recs:
                pdf.bullet(r, color=C_BLACK)
            pdf.ln(2)

        causes = advice.get("possible_causes", [])
        if causes:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, "Causes possibles :", ln=True)
            for c in causes:
                pdf.bullet(c, color=C_RED)
            pdf.ln(2)

        tests = advice.get("additional_tests", [])
        if tests:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, "Examens complémentaires recommandés :", ln=True)
            for t in tests:
                pdf.bullet(t)
            pdf.ln(2)

    # ------------------------------------------------------------------
    # 5. AVERTISSEMENT & SIGNATURE
    # ------------------------------------------------------------------
    pdf.add_page()
    pdf.section_title("⚠️  AVERTISSEMENT LÉGAL")
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(*C_GRAY)
    pdf.multi_cell(0, 5,
        "Ce rapport a été généré automatiquement par un système d'intelligence artificielle "
        "à des fins d'aide au diagnostic. Il ne constitue pas un avis médical définitif et "
        "ne remplace en aucun cas la consultation d'un professionnel de santé qualifié. "
        "Les résultats doivent être interprétés par un médecin radiologue ou cardiologue. "
        "En cas de doute, consultez immédiatement votre médecin traitant.")
    pdf.ln(8)

    # Zone signature
    pdf.section_title("✍️  ZONE DE SIGNATURE")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*C_BLACK)

    sig_y = pdf.get_y()
    # Colonne médecin
    pdf.set_xy(20, sig_y)
    pdf.cell(80, 6, "Médecin validateur :", ln=False)
    pdf.set_xy(100, sig_y)
    pdf.cell(90, 6, "Date de validation :", ln=True)

    # Lignes de signature
    sig_y2 = pdf.get_y() + 20
    pdf.line(20, sig_y2, 90, sig_y2)
    pdf.line(100, sig_y2, 190, sig_y2)
    pdf.set_y(sig_y2 + 2)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*C_GRAY)
    pdf.set_x(20)
    pdf.cell(70, 4, "Signature & Cachet")
    pdf.set_x(100)
    pdf.cell(0, 4, "Date / Heure")
    pdf.ln(10)

    # ------------------------------------------------------------------
    # Export bytes
    # ------------------------------------------------------------------
    pdf_bytes = bytes(pdf.output())

    # Nettoyage des fichiers temporaires
    for f in [orig_path, annot_path, cam_path]:
        if f and os.path.exists(f):
            try:
                os.remove(f)
            except Exception:
                pass
    try:
        os.rmdir(tmp_dir)
    except Exception:
        pass

    return pdf_bytes
