"""Étape 7 (semaine 11) : limites, analyse d'échecs, comparaison à un modèle de nature différente.

    python -m etape7.run geometrique   # QR6 : flou et perspective (niveaux de test, 15 catégories)
    python -m etape7.run derive        # B3 calibré au niveau a, l'éclairage continue de dériver jusqu'au niveau b
    python -m etape7.run rd            # Reverse Distillation (réduite, CPU) sous les mêmes éclairages
    python -m etape7.analyse           # verdict QR6, échangeabilité, échecs, comparaison

MVTec AD 2 (éclairages réels) n'est pas disponible localement : voir le rapport (validation externe à faire).
"""
import argparse
import gc

import numpy as np
import pandas as pd

from lightshift import ROOT, load_config
from lightshift.decalages import apply_shift, shift_mask
from lightshift.donnees import check_split, load_split
from lightshift.evaluation import Experiment, load_category
from lightshift.metriques import (au_pro, conformal_threshold, f1_at, false_positive_rate, image_auroc,
                                  pixel_auroc)
from lightshift.reverse_distillation import ReverseDistillation
from lightshift.suivi import log_run

OUT = ROOT / "etape7" / "resultats"


def resume(path):
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def geometrique(cfg, split, categories):
    path = OUT / "geometrique.csv"
    rows = resume(path)
    done = {r["category"] for r in rows}
    conditions = [(f, l) for f in cfg["geometric_families"] for l in cfg["test_levels"]]
    for category in [c for c in categories if c not in done]:
        exp = Experiment(cfg, load_category(cfg, split, category), ["vanilla", "b2b", "b1+b2b"], cfg["main_coreset"])
        rows += exp.run(conditions)
        pd.DataFrame(rows).to_csv(path, index=False)
        del exp
        gc.collect()
    return path


def derive(cfg, split, categories):
    """Échangeabilité de B3 : les images cibles sont prises au niveau a, le test est au niveau b > a."""
    path = OUT / "derive.csv"
    rows = []
    for category in categories:
        exp = Experiment(cfg, load_category(cfg, split, category), ["vanilla", "b2b"], cfg["main_coreset"])
        for family in cfg["pilot_families"]:
            embs = {l: exp.embed_condition(family, l)[:2] for l in sorted({l for p in cfg["drift_pairs"] for l in p})}
            for a, b in cfg["drift_pairs"]:
                target = embs[a][1][exp.target_indices(cfg["n_target"])]
                for setup in exp.setups:
                    r, _ = exp.evaluate(setup, embs[b][0], target)
                    rows += [{"category": category, "family": family, "niveau_calibration": a, "niveau_test": b, **x}
                             for x in r if x["method"].endswith("b3")]
            del embs
            gc.collect()
        print(f"  {category} : dérive terminée", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        del exp
        gc.collect()
    return path


def rd(cfg, split, categories):
    path = OUT / "reverse_distillation.csv"
    rows = resume(path)
    done = {r["category"] for r in rows}
    conditions = [("none", 0)] + [(f, l) for f in cfg["pilot_families"] for l in cfg["test_levels"]]
    for category in [c for c in categories if c not in done]:
        data = load_category(cfg, split, category)
        print(f"  {category} : entraînement de Reverse Distillation", flush=True)
        model = ReverseDistillation(epochs=cfg["rd_epochs"]).fit(data.bank)
        source = conformal_threshold(model.predict(data.calib, maps=False)[0], cfg["alpha"])
        rng = np.random.default_rng(cfg["split_seed"])
        target_idx = rng.choice(len(data.calib), size=min(cfg["n_target"], len(data.calib)), replace=False)
        for family, level in conditions:
            shift = lambda ims: [apply_shift(im, family, level, seed=cfg["split_seed"]) for im in ims]
            scores, maps = model.predict(shift(data.test))
            target = model.predict(shift([data.calib[i] for i in target_idx]), maps=False)[0]
            masks = np.stack([shift_mask(m, family, level) for m in data.masks])
            common = {"category": category, "family": family, "level": level,
                      "image_auroc": image_auroc(data.labels, scores), "pixel_auroc": pixel_auroc(masks, maps),
                      "au_pro": au_pro(masks, maps)}
            for method, t in [("rd", source), ("rd+b3", conformal_threshold(target, cfg["alpha"]))]:
                fpr = false_positive_rate(data.labels, scores, t)
                rows.append({**common, "method": method, "f1": f1_at(data.labels, scores, t), "fpr": fpr,
                             "fpr_gap": abs(fpr - cfg["alpha"])})
            print(f"  {category:10} {family:11} niv. {level}  RD AUROC {common['image_auroc']:.3f}  "
                  f"fausses alarmes {rows[-2]['fpr']:.0%} -> avec B3 {rows[-1]['fpr']:.0%}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        del model, data
        gc.collect()
    return path


COMMANDS = {"geometrique": geometrique, "derive": derive, "rd": rd}


def main():
    parser = argparse.ArgumentParser(description="Étape 7 : limites")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args()
    cfg = load_config()
    split = load_split(cfg["split_file"])
    check_split(split)
    OUT.mkdir(parents=True, exist_ok=True)
    categories = cfg["all_categories"] if args.command == "geometrique" else cfg["pilot_categories"]
    path = COMMANDS[args.command](cfg, split, categories)
    log_run(f"etape7_{args.command}", {"categories": ",".join(categories), "coreset": cfg["main_coreset"]}, {}, [path])
    print(f"\nRésultats : {path}")


if __name__ == "__main__":
    main()
