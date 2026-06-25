"""
Modèle ResNet18 pour la classification de cardiomégalie.
Fine-tuné sur CheXpert avec Grad-CAM pour la visualisation.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
import streamlit as st


# --- Prétraitement ImageNet ---
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=3),   # RX = niveaux de gris → 3 canaux
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

CLASS_NAMES = ["Normal", "Cardiomégalie"]


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

class CardioResNet18(nn.Module):
    """ResNet18 fine-tuné pour la détection de cardiomégalie (2 classes)."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # On retire la tête de classification originale
        self.features = nn.Sequential(*list(backbone.children())[:-2])   # → (B, 512, 4, 4)
        self.avgpool  = backbone.avgpool                                   # adaptive avg pool → (B, 512, 1, 1)
        self.dropout  = nn.Dropout(p=dropout)
        self.fc       = nn.Linear(512, num_classes)

        # Hook pour Grad-CAM
        self._gradients: list = []
        self._activations: list = []

    def _save_gradient(self, grad):
        self._gradients.append(grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._gradients.clear()
        self._activations.clear()

        feat = self.features(x)

        # Enregistrement des activations pour Grad-CAM
        feat.register_hook(self._save_gradient)
        self._activations.append(feat)

        out = self.avgpool(feat)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

    def get_activation_map(self, class_idx: int) -> np.ndarray:
        """Retourne la carte Grad-CAM pour la classe donnée."""
        if not self._gradients or not self._activations:
            raise RuntimeError("Lancez d'abord une passe forward.")

        gradients  = self._gradients[-1]     # (B, 512, H, W)
        activations = self._activations[-1]  # (B, 512, H, W)

        # Weights = moyenne spatiale des gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (B, 512, 1, 1)
        cam = (weights * activations).sum(dim=1).squeeze()   # (H, W)
        cam = torch.relu(cam).detach().cpu().numpy()

        # Normalisation 0-1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam


# ---------------------------------------------------------------------------
# Chargement & Inférence
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str | None = None) -> CardioResNet18:
    """
    Charge le modèle ResNet18.
    Si un checkpoint est fourni, charge les poids entraînés.
    Sinon, retourne le backbone ImageNet (pour démonstration).
    """
    model = CardioResNet18()

    if checkpoint_path and os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu")
        # Gère les checkpoints enregistrés avec ou sans wrapper
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        print(f"[INFO] Checkpoint chargé : {checkpoint_path}")
    else:
        print("[INFO] Aucun checkpoint trouvé – utilisation des poids ImageNet.")

    model.eval()
    return model


def predict(model: CardioResNet18, pil_image: Image.Image) -> dict:
    """
    Effectue la prédiction sur une image PIL.

    Returns
    -------
    dict avec :
        - class_idx   : 0 = Normal, 1 = Cardiomégalie
        - class_name  : str
        - probability : float (probabilité de la classe prédite)
        - probs       : list[float] (prob pour chaque classe)
        - cam         : np.ndarray  (carte Grad-CAM 4×4 ou upsampled)
    """
    tensor = TRANSFORM(pil_image).unsqueeze(0)   # (1, 3, 128, 128)
    tensor.requires_grad_()

    with torch.enable_grad():
        logits = model(tensor)                    # (1, 2)
        probs  = torch.softmax(logits, dim=1)     # (1, 2)
        class_idx = probs.argmax(dim=1).item()

        # Backprop pour Grad-CAM
        model.zero_grad()
        logits[0, class_idx].backward()

    cam = model.get_activation_map(class_idx)

    return {
        "class_idx":   class_idx,
        "class_name":  CLASS_NAMES[class_idx],
        "probability": float(probs[0, class_idx]),
        "probs":       [float(p) for p in probs[0]],
        "cam":         cam,
    }


def apply_gradcam_overlay(pil_image: Image.Image, cam: np.ndarray,
                           alpha: float = 0.45) -> np.ndarray:
    """
    Superpose la carte Grad-CAM (colormap jet) sur l'image originale.

    Returns
    -------
    np.ndarray RGB (H, W, 3)
    """
    import cv2

    img_np = np.array(pil_image.convert("RGB"))
    h, w   = img_np.shape[:2]

    # Upsample la CAM à la taille de l'image
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap     = cv2.applyColorMap(
        (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap_rgb + (1 - alpha) * img_np).astype(np.uint8)
    return overlay
