"""Générateur de changements d'éclairage contrôlés et déterministes.

Images float32 RGB dans [0, 1]. Niveau 0 = image inchangée, niveau 5 = changement le plus fort.
"""
import cv2
import numpy as np

PHOTOMETRIC = ("gamma", "brightness", "contrast", "temperature", "shading")   # éclairage
GEOMETRIC = ("blur", "perspective")                                           # hors éclairage (limites, QR6)
MAX_LEVEL = 5


def apply_shift(image: np.ndarray, family: str, level: float, seed: int = 0) -> np.ndarray:
    if family == "none" or level == 0:
        return image
    s = level / MAX_LEVEL
    x = image.astype(np.float32)
    h, w = x.shape[:2]
    if family == "gamma":                       # gamma 1 -> 3 : tons moyens assombris
        x = np.power(x, 1 + 2 * s)
    elif family == "brightness":                # intensité de la lampe 100 % -> 35 %
        x = x * (1 - 0.65 * s)
    elif family == "contrast":                  # contraste 100 % -> 30 %
        mean = x.mean(axis=(0, 1), keepdims=True)
        x = (x - mean) * (1 - 0.7 * s) + mean
    elif family == "temperature":               # lumière plus chaude : rouge +30 %, bleu -30 %
        x = x * np.array([1 + 0.3 * s, 1, 1 - 0.3 * s], np.float32)
    elif family == "shading":                   # ombre en dégradé (direction fixée par la graine)
        angle = np.random.default_rng(seed).uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = np.cos(angle) * xx / (w - 1) + np.sin(angle) * yy / (h - 1)
        ramp = (proj - proj.min()) / (proj.max() - proj.min())
        x = x * (1 - 0.75 * s * ramp)[..., None]
    elif family == "blur":
        x = cv2.GaussianBlur(x, (0, 0), 4 * s)
    elif family == "perspective":
        x = cv2.warpPerspective(x, _perspective(s, h, w), (w, h), borderMode=cv2.BORDER_REFLECT)
    else:
        raise ValueError(f"Famille inconnue : {family}")
    return np.clip(x, 0, 1)


def shift_mask(mask: np.ndarray, family: str, level: float) -> np.ndarray:
    """Seule la perspective déplace les défauts : on déforme le masque de la même façon."""
    if family != "perspective" or level == 0:
        return mask
    h, w = mask.shape
    return cv2.warpPerspective(mask, _perspective(level / MAX_LEVEL, h, w), (w, h), flags=cv2.INTER_NEAREST)


def _perspective(s: float, h: int, w: int) -> np.ndarray:
    d = 0.12 * s
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d * w, d * h], [w * (1 - d / 2), 0], [w, h], [0, h * (1 - d / 2)]])
    return cv2.getPerspectiveTransform(src, dst)
