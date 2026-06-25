"""
Calcul du Ratio Cardio-Thoracique (CTR) par traitement d'image.
Utilise la segmentation par seuillage + contours Canny.
"""

import cv2
import numpy as np
from PIL import Image
from dataclasses import dataclass


@dataclass
class CTRResult:
    ctr: float
    heart_width: int
    thorax_width: int
    heart_bbox: tuple          # (x, y, w, h)
    thorax_x_left: int
    thorax_x_right: int
    severity: str              # "Normal" | "Léger" | "Modéré" | "Sévère"
    annotated_image: np.ndarray


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _pil_to_gray(pil_image: Image.Image) -> np.ndarray:
    """Convertit une image PIL en niveaux de gris numpy."""
    return np.array(pil_image.convert("L"))


def _preprocess(gray: np.ndarray) -> np.ndarray:
    """Normalisation + amélioration du contraste (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


# ---------------------------------------------------------------------------
# Segmentation du Thorax
# ---------------------------------------------------------------------------

def segment_thorax(gray: np.ndarray) -> tuple[int, int]:
    """
    Estime la largeur du thorax en cherchant les bords gauche / droit
    sur la moitié inférieure de la radiographie.

    Returns
    -------
    (x_left, x_right) : coordonnées des bords
    """
    h, w = gray.shape
    roi   = gray[h // 3 : 2 * h // 3, :]   # bande médiane

    # Colonne de pixels : on cherche les premières colonnes non-noires
    col_means = roi.mean(axis=0)
    threshold = col_means.max() * 0.15

    left_cols  = np.where(col_means > threshold)[0]
    if len(left_cols) == 0:
        return 0, w

    x_left  = int(left_cols[0])
    x_right = int(left_cols[-1])
    return x_left, x_right


# ---------------------------------------------------------------------------
# Segmentation du Cœur
# ---------------------------------------------------------------------------

def segment_heart(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Segmente la région cardiaque (centre de la radiographie).

    Returns
    -------
    (x, y, w, h) de la bounding box du cœur, ou None si non trouvé.
    """
    h, w = gray.shape

    # ROI : moitié centrale horizontale, 1/4–3/4 vertical
    y1, y2 = h // 4, int(3 * h / 4)
    x1, x2 = w // 4, int(3 * w / 4)
    roi     = gray[y1:y2, x1:x2]

    # Amélioration du contraste
    enhanced = _preprocess(roi)

    # Seuillage adaptatif
    blur = cv2.GaussianBlur(enhanced, (9, 9), 0)
    _, thresh = cv2.threshold(blur, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Opérations morphologiques pour nettoyer
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel, iterations=1)

    # Contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # On prend le plus grand contour (supposé être le cœur)
    largest = max(contours, key=cv2.contourArea)
    rx, ry, rw, rh = cv2.boundingRect(largest)

    # Recentrage dans l'image globale
    gx = x1 + rx
    gy = y1 + ry
    return gx, gy, rw, rh


# ---------------------------------------------------------------------------
# Calcul du CTR
# ---------------------------------------------------------------------------

def calculate_ctr(pil_image: Image.Image) -> CTRResult:
    """
    Calcule le Ratio Cardio-Thoracique (CTR) d'une radiographie.

    CTR = largeur_cœur / largeur_thorax
    • < 0.50  → Normal
    • 0.50–0.55 → Léger
    • 0.55–0.60 → Modéré
    • > 0.60  → Sévère
    """
    gray        = _pil_to_gray(pil_image)
    enhanced    = _preprocess(gray)

    # --- Thorax ---
    x_left, x_right = segment_thorax(enhanced)
    thorax_width     = max(x_right - x_left, 1)

    # --- Cœur ---
    heart_bbox = segment_heart(enhanced)
    if heart_bbox is None:
        # Fallback : estimation grossière (30 % de la largeur)
        hx = int(gray.shape[1] * 0.35)
        hy = int(gray.shape[0] * 0.35)
        hw = int(gray.shape[1] * 0.30)
        hh = int(gray.shape[0] * 0.30)
        heart_bbox = (hx, hy, hw, hh)

    hx, hy, hw, hh = heart_bbox
    heart_width = hw

    ctr = heart_width / thorax_width

    # --- Sévérité ---
    if ctr < 0.50:
        severity = "Normal"
    elif ctr < 0.55:
        severity = "Léger"
    elif ctr < 0.60:
        severity = "Modéré"
    else:
        severity = "Sévère"

    # --- Dessin des mesures ---
    annotated = draw_measurements(pil_image, heart_bbox, x_left, x_right,
                                   thorax_width, heart_width, ctr)

    return CTRResult(
        ctr=round(ctr, 3),
        heart_width=heart_width,
        thorax_width=thorax_width,
        heart_bbox=heart_bbox,
        thorax_x_left=x_left,
        thorax_x_right=x_right,
        severity=severity,
        annotated_image=annotated,
    )


# ---------------------------------------------------------------------------
# Dessin des annotations
# ---------------------------------------------------------------------------

def draw_measurements(pil_image: Image.Image,
                       heart_bbox: tuple,
                       x_left: int, x_right: int,
                       thorax_width: int, heart_width: int,
                       ctr: float) -> np.ndarray:
    """
    Dessine les mesures (bounding box cœur + largeurs) sur l'image.

    Returns
    -------
    np.ndarray RGB annoté
    """
    img_np = np.array(pil_image.convert("RGB")).copy()
    h, w   = img_np.shape[:2]

    hx, hy, hw, hh = heart_bbox

    # --- Bounding box du cœur (rouge) ---
    cv2.rectangle(img_np, (hx, hy), (hx + hw, hy + hh),
                  (220, 50, 50), 2)

    # --- Contour du cœur (ellipse approximée, rouge) ---
    cx, cy = hx + hw // 2, hy + hh // 2
    cv2.ellipse(img_np, (cx, cy), (hw // 2, hh // 2), 0, 0, 360,
                (255, 80, 80), 2)

    # --- Lignes de mesure du thorax (bleu) ---
    mid_y = h // 2
    cv2.line(img_np, (x_left, mid_y - 5), (x_right, mid_y - 5),
             (50, 120, 220), 2)
    cv2.line(img_np, (x_left, mid_y - 15), (x_left, mid_y + 5),
             (50, 120, 220), 2)
    cv2.line(img_np, (x_right, mid_y - 15), (x_right, mid_y + 5),
             (50, 120, 220), 2)

    # --- Ligne de mesure du cœur (vert) ---
    heart_mid_y = hy + hh // 2
    cv2.line(img_np, (hx, heart_mid_y + 8), (hx + hw, heart_mid_y + 8),
             (50, 200, 100), 2)

    # --- Labels texte ---
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, w / 600)
    thickness  = max(1, w // 300)

    cv2.putText(img_np,
                f"Thorax: {thorax_width}px",
                (x_left + 4, mid_y - 18),
                font, font_scale, (50, 120, 220), thickness, cv2.LINE_AA)

    cv2.putText(img_np,
                f"Coeur: {heart_width}px",
                (hx + 4, heart_mid_y + 24),
                font, font_scale, (50, 200, 100), thickness, cv2.LINE_AA)

    # --- CTR dans un bandeau en bas ---
    color = (50, 180, 80) if ctr < 0.5 else (200, 50, 50)
    cv2.rectangle(img_np, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(img_np,
                f"CTR = {ctr:.3f}",
                (10, h - 10),
                font, font_scale * 1.1, color, thickness + 1, cv2.LINE_AA)

    return img_np
