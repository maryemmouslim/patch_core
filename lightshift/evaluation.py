"""Moteur d'évaluation commun aux étapes 6 et 7.

Un « montage » (setup) est une combinaison de briques qui change les SCORES : vanilla, b1, b2a, b2b, b2c,
b1+b2b... Chaque montage donne deux méthodes : avec le seuil source, et avec le seuil B3 (« +b3 »).
B3 ne change que le seuil : il n'a pas besoin de son propre calcul de scores.

    exp = Experiment(cfg, load_category(cfg, split, "bottle"), ["vanilla", "b2b"], coreset=0.01)
    rows = exp.run([("gamma", 3), ("brightness", 3)])
"""
import gc
import time
from dataclasses import dataclass

import numpy as np
import torch

from .b1_banque import augment
from .b2_alignement import Alignment
from .decalages import apply_shift, shift_mask
from .donnees import load_image, load_mask
from .metriques import (au_pro, average_precision, conformal_threshold, f1_at, f1_oracle, false_positive_rate,
                        image_auroc, pixel_auroc)
from .patchcore import PatchCore

B2_MODES = {"b2a": "adabn", "b2b": "instance", "b2c": "coral"}


def parse_setup(setup: str):
    """'b1+b2b' -> (True, 'instance') : utilise-t-il la banque B1, et quel alignement B2."""
    parts = setup.split("+")
    unknown = set(parts) - {"vanilla", "b1", *B2_MODES}
    if unknown:
        raise ValueError(f"Montage inconnu : {setup}")
    return "b1" in parts, next((B2_MODES[p] for p in parts if p in B2_MODES), "none")


def method_names(setup: str):
    """Noms des deux méthodes d'un montage : seuil source et seuil B3."""
    return setup, ("b3" if setup == "vanilla" else f"{setup}+b3")


@dataclass
class Category:
    name: str
    bank: list
    calib: list
    test: list
    labels: np.ndarray
    masks: list


def load_category(cfg, split, category) -> Category:
    sub = split[split.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    test = sub[sub.lot == "test"]
    return Category(category, load(sub[sub.lot == "bank"].path), load(sub[sub.lot == "calib"].path),
                    load(test.path), test.label.to_numpy(),
                    [load_mask(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in test.path])


class Experiment:
    def __init__(self, cfg, data: Category, setups, coreset, seed=0, layers=None, b1_families=None):
        self.cfg, self.data, self.setups, self.seed = cfg, data, list(setups), seed
        params = {**cfg["patchcore"], "coreset": coreset, "seed": seed}
        if layers:
            params["layers"] = layers
        self.model = model = PatchCore(**params, batch_size=cfg["batch_size"], out_size=cfg["crop"])
        t0 = time.perf_counter()
        model.fit(data.bank, cfg["source_sample"])
        n_select = len(model.bank)
        times = {(False, False): time.perf_counter() - t0}        # temps de construction de chaque banque
        parsed = {s: parse_setup(s) for s in self.setups}
        self.aligners = {m: Alignment(m, cfg["coral_shrinkage"]).fit_source(model.source_sample)
                         for m in {mode for _, mode in parsed.values()}}

        # Banques : (B1 ?, normalisation d'instance ?) -> coreset de même taille que la banque vanilla
        banks = {(False, False): model.bank}
        needed = {(b1, mode == "instance") for b1, mode in parsed.values()}
        if (False, True) in needed:
            t1 = time.perf_counter()
            banks[(False, True)] = model.build_bank(model.embed(data.bank), self.aligners["instance"], n_select)
            times[(False, True)] = time.perf_counter() - t1
        if any(b1 for b1, _ in needed):
            families = b1_families or cfg["b1_families"]
            t1 = time.perf_counter()
            emb = [model.embed(data.bank)]
            for c in range(cfg["b1_copies"]):              # copies générées et encodées par blocs (mémoire)
                for i in range(0, len(data.bank), 32):
                    copies = augment(data.bank[i:i + 32], families, 1, cfg["b1_level_range"],
                                     seed=cfg["b1_seed"] + 1000 * seed + 100 * c + i)
                    emb.append(model.embed(copies))
            emb = torch.cat(emb)
            copies_time = time.perf_counter() - t1                  # génération + encodage des copies
            if (True, False) in needed:
                t1 = time.perf_counter()
                banks[(True, False)] = model.build_bank(emb, n_select=n_select)
                times[(True, False)] = copies_time + time.perf_counter() - t1
            if (True, True) in needed:
                t1 = time.perf_counter()
                banks[(True, True)] = model.build_bank(emb, self.aligners["instance"], n_select)
                times[(True, True)] = copies_time + time.perf_counter() - t1
            del emb
        self.banks = {s: banks[(b1, mode == "instance")] for s, (b1, mode) in parsed.items()}
        self.align = {s: self.aligners[mode] for s, (_, mode) in parsed.items()}
        self.build_time = time.perf_counter() - t0
        self.bank_time = {s: times[(b1, mode == "instance")] for s, (b1, mode) in parsed.items()}
        gc.collect()

        # Seuil source de chaque montage : lot calib, éclairage d'origine, aucune image cible
        calib_emb = model.embed(data.calib)
        self.source_threshold = {s: conformal_threshold(self.score(s, calib_emb, None, maps=False)[0], cfg["alpha"])
                                 for s in self.setups}

    # ------------------------------------------------------------------ briques élémentaires
    def shift(self, images, family, level):
        return [apply_shift(im, family, level, seed=self.cfg["split_seed"]) for im in images]

    def embed_condition(self, family, level):
        """Patchs du test et du lot calib décalés, et masques décalés, pour une condition d'éclairage."""
        test_emb = self.model.embed(self.shift(self.data.test, family, level))
        calib_emb = self.model.embed(self.shift(self.data.calib, family, level))
        masks = np.stack([shift_mask(m, family, level) for m in self.data.masks])
        return test_emb, calib_emb, masks

    def target_indices(self, n, draw=0):
        rng = np.random.default_rng(self.cfg["split_seed"] + 1000 * draw)
        return rng.choice(len(self.data.calib), size=min(n, len(self.data.calib)), replace=False)

    def score(self, setup, emb, target_emb, maps=True):
        """Scores d'un montage ; B2 a et c s'ajustent sur target_emb (images normales cibles), si fournies."""
        align = self.align[setup]
        if target_emb is not None and len(target_emb):
            align.fit_target(target_emb.reshape(-1, target_emb.shape[-1]).float())
        try:
            return self.model.score(emb, maps=maps, transform=align, bank=self.banks[setup])
        finally:
            align.reset_target()

    def evaluate(self, setup, test_emb, target_emb, masks=None):
        """Métriques d'un montage, avec seuil source et avec seuil B3 (sur target_emb)."""
        alpha, labels = self.cfg["alpha"], self.data.labels
        t0 = time.perf_counter()
        scores, maps = self.score(setup, test_emb, target_emb, maps=masks is not None)
        latency = (time.perf_counter() - t0) / len(scores) * 1000
        target_scores = (self.score(setup, target_emb, target_emb, maps=False)[0]
                         if target_emb is not None and len(target_emb) else [])
        common = {"image_auroc": image_auroc(labels, scores), "ap": average_precision(labels, scores),
                  "f1_oracle": f1_oracle(labels, scores), "score_ms_par_image": latency,
                  "score_normales_moyen": float(np.mean(scores[labels == 0]))}
        if masks is not None:
            common.update(pixel_auroc=pixel_auroc(masks, maps), au_pro=au_pro(masks, maps))
        rows = []
        for method, threshold in zip(method_names(setup),
                                     [self.source_threshold[setup], conformal_threshold(target_scores, alpha)]):
            fpr = false_positive_rate(labels, scores, threshold)
            rows.append({**common, "method": method, "seuil": threshold, "f1": f1_at(labels, scores, threshold),
                         "fpr": fpr, "fpr_gap": abs(fpr - alpha)})
        return rows, scores

    # ------------------------------------------------------------------ boucle standard
    def run(self, conditions, n_target=None, pixel=True, verbose=True):
        n_target = self.cfg["n_target"] if n_target is None else n_target
        rows = []
        for family, level in conditions:
            test_emb, calib_emb, masks = self.embed_condition(family, level)
            target_emb = calib_emb[self.target_indices(n_target, draw=self.seed)]
            for setup in self.setups:
                r, _ = self.evaluate(setup, test_emb, target_emb, masks if pixel else None)
                rows += [{"category": self.data.name, "family": family, "level": level, "seed": self.seed,
                          "n_target": n_target, **x} for x in r]
            if verbose:
                for x in rows[-2 * len(self.setups):]:
                    print(f"  {self.data.name:10} {family:11} niv. {level}  {x['method']:10} "
                          f"AUROC {x['image_auroc']:.3f}  F1 {x['f1']:.3f}  fausses alarmes {x['fpr']:.0%}", flush=True)
            del test_emb, calib_emb, masks
            gc.collect()
        return rows
