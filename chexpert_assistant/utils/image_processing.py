"""
Prétraitement des images pour le pipeline de diagnostic.
"""

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io


def load_image(file_bytes: bytes) -> Image.Image:
    """Charge une image depuis des bytes et retourne une PIL.Image RGB."""
    img = Image.open(io.BytesIO(file_bytes))
    if img.mode not in ("RGB", "L", "RGBA"):
        img = img.convert("RGB")
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background
    return img


def enhance_xray(pil_image: Image.Image) -> Image.Image:
    """
    Améliore le contraste et la netteté d'une radiographie.
    Retourne une PIL.Image RGB.
    """
    gray = pil_image.convert("L")

    # Amélioration du contraste
    contrast_enhancer = ImageEnhance.Contrast(gray)
    enhanced = contrast_enhancer.enhance(1.5)

    # Légère netteté
    sharpness_enhancer = ImageEnhance.Sharpness(enhanced)
    sharpened = sharpness_enhancer.enhance(1.3)

    return sharpened.convert("RGB")


def resize_for_display(pil_image: Image.Image,
                        max_size: int = 512) -> Image.Image:
    """Redimensionne l'image pour l'affichage (conserve le ratio)."""
    w, h = pil_image.size
    if max(w, h) <= max_size:
        return pil_image
    ratio = max_size / max(w, h)
    new_w, new_h = int(w * ratio), int(h * ratio)
    return pil_image.resize((new_w, new_h), Image.LANCZOS)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convertit un tableau numpy (H,W,3) uint8 en PIL.Image."""
    return Image.fromarray(arr.astype(np.uint8))
