"""Détecteur prêt à l'emploi pour l'API et l'application : PatchCore vanilla et méthode proposée côte à côte.

Méthode proposée = PatchCore + B2 (normalisation d'instance, choisie à l'étape 4) + B3 (seuil conforme).
  - au démarrage : banque construite sur le lot « bank » d'une catégorie, seuil source calculé sur le lot calib ;
  - /calibrate : n images normales du nouvel éclairage -> nouveau seuil B3 (n >= 9 pour α = 0,1) ;
  - /predict : score, décision et carte de chaleur.
La banque est mise en cache dans modeles/ pour que les redémarrages soient rapides.
"""
import io
import math
import time

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

from . import ROOT, load_config
from .b2_alignement import Alignment
from .donnees import load_image, load_split, prepare
from .metriques import conformal_threshold
from .patchcore import PatchCore

METHODS = ("vanilla", "proposee")


class Detector:
    def __init__(self, category="bottle", coreset=0.01, cfg=None, cache_dir=None):
        self.cfg = cfg = cfg or load_config()
        self.category, self.alpha = category, cfg["alpha"]
        self.model = PatchCore(**{**cfg["patchcore"], "coreset": coreset}, batch_size=cfg["batch_size"],
                               out_size=cfg["crop"])
        cache = (cache_dir or ROOT / "modeles") / f"{category}_coreset{coreset}.pt"
        if cache.exists():
            state = torch.load(cache)
        else:
            split = load_split(cfg["split_file"])
            sub = split[split.category == category]
            load = lambda lot: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"])
                                for p in sub[sub.lot == lot].path]
            bank_images, calib = load("bank"), load("calib")
            self.model.fit(bank_images, cfg["source_sample"])
            align = Alignment("instance").fit_source(self.model.source_sample)
            state = {"bank": self.model.bank, "source_sample": self.model.source_sample, "grid": self.model.grid,
                     "instance_bank": self.model.build_bank(self.model.embed(bank_images), align, len(self.model.bank))}
            self._set(state)
            calib_emb = self.model.embed(calib)
            state["source_threshold"] = {m: conformal_threshold(self._score(m, calib_emb, maps=False)[0], self.alpha)
                                         for m in METHODS}
            cache.parent.mkdir(exist_ok=True)
            torch.save(state, cache)
        self._set(state)
        self.source_threshold = state["source_threshold"]
        self.b3_threshold = {m: None for m in METHODS}
        self.calibration_size = 0
        self.stats = {"predictions": 0, "defauts": 0, "latences_ms": []}

    def _set(self, state):
        self.model.bank, self.model.source_sample, self.model.grid = state["bank"], state["source_sample"], state["grid"]
        self.setups = {"vanilla": (None, state["bank"]),
                       "proposee": (Alignment("instance").fit_source(state["source_sample"]), state["instance_bank"])}

    def _score(self, method, emb, maps=True):
        transform, bank = self.setups[method]
        return self.model.score(emb, maps=maps, transform=transform, bank=bank)

    def threshold(self, method):
        """Seuil B3 si une calibration a été faite, sinon seuil source (éclairage d'origine)."""
        b3 = self.b3_threshold[method]
        return self.source_threshold[method] if b3 is None else b3

    def predict(self, images, method="proposee", maps=True):
        t0 = time.perf_counter()
        scores, heat = self._score(method, self.model.embed(images), maps)
        self.stats["latences_ms"] += [(time.perf_counter() - t0) * 1000 / len(images)] * len(images)
        threshold = self.threshold(method)
        decisions = scores > threshold
        self.stats["predictions"] += len(images)
        self.stats["defauts"] += int(decisions.sum())
        return scores, decisions, heat, threshold

    def calibrate(self, images):
        """B3 : n images normales du nouvel éclairage -> seuil conforme. Refuse si n est trop petit."""
        n_min = math.ceil(1 / self.alpha) - 1
        if len(images) < n_min:
            raise ValueError(f"Il faut au moins {n_min} images normales pour α = {self.alpha} (reçu : {len(images)}).")
        emb = self.model.embed(images)
        for m in METHODS:
            self.b3_threshold[m] = conformal_threshold(self._score(m, emb, maps=False)[0], self.alpha)
        self.calibration_size = len(images)
        return {"n": len(images), "alpha": self.alpha, "seuils": dict(self.b3_threshold)}

    def reset_calibration(self):
        self.b3_threshold = {m: None for m in METHODS}
        self.calibration_size = 0


def read_image(data: bytes, cfg) -> np.ndarray:
    return prepare(Image.open(io.BytesIO(data)), cfg["image_size"], cfg["crop"])


def heatmap_png(image: np.ndarray, heat: np.ndarray, vmax: float) -> bytes:
    """Carte de chaleur superposée à l'image, en PNG."""
    color = colormaps["inferno"](np.clip(heat / max(vmax, 1e-6), 0, 1))[..., :3]
    blend = (0.55 * image + 0.45 * color).clip(0, 1)
    buffer = io.BytesIO()
    Image.fromarray((blend * 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()
