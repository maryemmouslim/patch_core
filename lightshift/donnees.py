"""Données MVTec AD : découpage en trois lots et chargement des images.

MVTec fournit déjà train/ (images normales) et test/ (normales + défauts). On ajoute un troisième lot :
- bank  : train/good, sert à construire la banque mémoire de PatchCore ;
- calib : quelques images train/good mises de côté. Seules images « cibles » autorisées pour B2/B3
          et pour fixer le seuil. Jamais dans la banque, jamais dans le test ;
- test  : tout le dossier test/, utilisé uniquement pour mesurer.
Le découpage est enregistré dans un fichier CSV et ne change plus ensuite.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # normalisation ImageNet
STD = np.array([0.229, 0.224, 0.225], np.float32)


def create_split(root, calib_size: int = 50, seed: int = 0) -> pd.DataFrame:
    """Une ligne par image : catégorie, chemin (relatif à root), lot, label (0 normal / 1 défaut), type de défaut."""
    root = Path(root)
    rows = []
    for category in sorted(p.name for p in root.iterdir() if (p / "train").is_dir()):
        train = sorted((root / category / "train" / "good").glob("*.png"))
        n_calib = min(calib_size, len(train) // 3)
        calib = set(np.random.default_rng(seed).permutation(len(train))[:n_calib])
        for i, path in enumerate(train):
            rows.append((category, path, "calib" if i in calib else "bank", 0, "good"))
        for path in sorted((root / category / "test").glob("*/*.png")):
            defect = path.parent.name
            rows.append((category, path, "test", int(defect != "good"), defect))
    df = pd.DataFrame(rows, columns=["category", "path", "lot", "label", "defect"])
    df["path"] = df.path.map(lambda p: p.relative_to(root).as_posix())
    return df


def load_split(path) -> pd.DataFrame:
    return pd.read_csv(path)


def check_split(df: pd.DataFrame) -> None:
    """Vérifie qu'aucune image n'est dans deux lots et que le test ne contient que des images de test/."""
    assert not df.path.duplicated().any(), "une image apparaît dans deux lots"
    assert df[df.lot != "test"].path.str.contains("/train/good/").all(), "banque/calib hors de train/good"
    assert df[df.lot == "test"].path.str.contains("/test/").all(), "test hors du dossier test/"


def summary(df: pd.DataFrame) -> pd.DataFrame:
    table = df.assign(test_good=(df.lot == "test") & (df.label == 0), test_defect=df.label == 1)
    return table.groupby("category").agg(
        bank=("lot", lambda s: (s == "bank").sum()), calib=("lot", lambda s: (s == "calib").sum()),
        test_good=("test_good", "sum"), test_defect=("test_defect", "sum"),
        defect_types=("defect", lambda s: ", ".join(sorted(set(s) - {"good"})))).reset_index()


def prepare(image: Image.Image, size: int = 256, crop: int = 224) -> np.ndarray:
    """Redimensionne, recadre au centre ; renvoie un tableau float32 RGB dans [0, 1]."""
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return _center_crop(np.asarray(image, np.float32) / 255, crop)


def load_image(root, rel_path: str, size: int = 256, crop: int = 224) -> np.ndarray:
    return prepare(Image.open(Path(root) / rel_path), size, crop)


def load_mask(root, rel_path: str, size: int = 256, crop: int = 224) -> np.ndarray:
    """Masque du défaut (0/1) ; masque vide pour une image normale."""
    path = Path(root) / rel_path
    mask_path = path.parents[2] / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
    if not mask_path.exists():
        return np.zeros((crop, crop), np.uint8)
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return _center_crop((np.asarray(mask) > 127).astype(np.uint8), crop)


def to_tensor(images: list) -> torch.Tensor:
    x = (np.stack(images) - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().contiguous()


def _center_crop(array: np.ndarray, crop: int) -> np.ndarray:
    h, w = array.shape[:2]
    top, left = (h - crop) // 2, (w - crop) // 2
    return array[top:top + crop, left:left + crop]
