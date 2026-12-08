"""Étape 5 (semaine 8) : B1, banque invariante, seule et combinée à B2 et B3.

    python -m etape5.run                               # après l'étape 4 (utilise proposed_b2 de config.yaml)
    python -m etape5.run --categories bottle --quick   # vérification rapide (coreset 1 %)
    python -m etape5.run --leave-one-out               # en plus : B1 sur un type d'éclairage jamais ajouté

Comme à l'étape 4, uniquement les niveaux de VALIDATION (2 et 4) ; les niveaux de test restent cachés.

Méthodes : vanilla, b3, b1, b1+b3, b2, b2+b3, b1+b2, b1+b2+b3 (b2 = variante choisie à l'étape 4).
La banque B1 a la même taille que la banque vanilla : un gain ne peut pas venir d'une banque plus grosse.
Le niveau 0 (éclairage d'origine) vérifie que B1 ne rend pas la banque trop tolérante aux vrais défauts.
Résultats dans etape5/resultats/ : resultats.csv, synthese.csv (et famille_exclue.csv avec --leave-one-out).
"""
import argparse
import gc

import numpy as np
import pandas as pd
import torch

from lightshift import ROOT, load_config
from lightshift.b1_banque import augment
from lightshift.b2_alignement import Alignment
from lightshift.decalages import apply_shift, shift_mask
from lightshift.donnees import check_split, load_image, load_mask, load_split
from lightshift.metriques import (au_pro, conformal_threshold, f1_at, f1_oracle, false_positive_rate,
                                  image_auroc, pixel_auroc)
from lightshift.patchcore import PatchCore

ORDER = ["vanilla", "b3", "b1", "b1+b3", "b2", "b2+b3", "b1+b2", "b1+b2+b3"]


def evaluate_category(cfg, split, category, b2_mode, eval_families, b1_families, levels, coreset, with_b2=True):
    sub = split[split.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    bank_images, calib = load(sub[sub.lot == "bank"].path), load(sub[sub.lot == "calib"].path)
    test = sub[sub.lot == "test"]
    test_images, labels = load(test.path), test.label.to_numpy()
    masks = [load_mask(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in test.path]

    # 1. Banques. B1 : patchs des images d'origine + patchs des copies ré-éclairées, même taille finale.
    model = PatchCore(**{**cfg["patchcore"], "coreset": coreset}, batch_size=cfg["batch_size"], out_size=cfg["crop"])
    model.fit(bank_images, cfg["source_sample"])
    n_select = len(model.bank)
    align = Alignment(b2_mode, cfg["coral_shrinkage"]).fit_source(model.source_sample)
    bank_emb = model.embed(bank_images)
    copies = augment(bank_images, b1_families, cfg["b1_copies"], cfg["b1_level_range"], cfg["b1_seed"])
    b1_emb = torch.cat([bank_emb, model.embed(copies)])
    del copies, bank_images
    gc.collect()
    instance = align if b2_mode == "instance" else None      # seule la variante instance change la banque
    setups = {"vanilla": (None, model.bank), "b1": (None, model.build_bank(b1_emb, n_select=n_select))}
    if with_b2:
        setups["b2"] = (align, model.build_bank(bank_emb, instance, n_select) if instance else model.bank)
        setups["b1+b2"] = (align, model.build_bank(b1_emb, instance, n_select) if instance else setups["b1"][1])
    del bank_emb, b1_emb
    gc.collect()

    # 2. Seuil source (lot calib, éclairage d'origine) ; 3. images cibles pour B2 et B3 (tirées du lot calib)
    calib_emb = model.embed(calib)
    source_threshold = {name: conformal_threshold(model.score(calib_emb, maps=False, transform=t, bank=b)[0],
                                                  cfg["alpha"]) for name, (t, b) in setups.items()}
    del calib_emb
    target_idx = np.random.default_rng(cfg["split_seed"]).choice(
        len(calib), size=min(cfg["n_target"], len(calib)), replace=False)
    target = [calib[i] for i in target_idx]

    rows = []
    for family, level in [("none", 0)] + [(f, l) for f in eval_families for l in levels]:
        shift = lambda images: [apply_shift(im, family, level, seed=cfg["split_seed"]) for im in images]
        test_emb, target_emb = model.embed(shift(test_images)), model.embed(shift(target))
        shifted_masks = np.stack([shift_mask(m, family, level) for m in masks])
        align.fit_target(target_emb.reshape(-1, target_emb.shape[-1]).float())
        for name, (transform, bank) in setups.items():
            scores, maps = model.score(test_emb, transform=transform, bank=bank)
            target_scores = model.score(target_emb, maps=False, transform=transform, bank=bank)[0]
            common = {"category": category, "family": family, "level": level,
                      "image_auroc": image_auroc(labels, scores), "pixel_auroc": pixel_auroc(shifted_masks, maps),
                      "au_pro": au_pro(shifted_masks, maps), "f1_oracle": f1_oracle(labels, scores)}
            for method, threshold in [(name, source_threshold[name]),
                                      ("b3" if name == "vanilla" else f"{name}+b3",
                                       conformal_threshold(target_scores, cfg["alpha"]))]:
                rows.append({**common, "method": method, "seuil": threshold,
                             "f1": f1_at(labels, scores, threshold),
                             "fpr": false_positive_rate(labels, scores, threshold)})
            del maps
        align.reset_target()
        for r in rows[-2 * len(setups):]:
            print(f"  {category:8} {family:11} niveau {level}  {r['method']:9} AUROC {r['image_auroc']:.3f}  "
                  f"AU-PRO {r['au_pro']:.3f}  F1 {r['f1']:.3f}  fausses alarmes {r['fpr']:.0%}")
        del test_emb, target_emb
        gc.collect()
    return rows


def analyse(cfg, df, out):
    origin = df[df.family == "none"].groupby("method")[["image_auroc", "au_pro"]].mean()
    shifted = df[df.family != "none"].copy()
    shifted["fpr_gap"] = (shifted.fpr - cfg["alpha"]).abs()
    synthese = shifted.groupby("method")[["image_auroc", "pixel_auroc", "au_pro", "f1", "fpr", "fpr_gap"]].mean()
    synthese = synthese.join(origin.add_suffix("_origine")).reindex([m for m in ORDER if m in synthese.index]).round(3)
    synthese.to_csv(out / "synthese.csv")
    return synthese


def main():
    parser = argparse.ArgumentParser(description="Étape 5 : B1 (banque invariante)")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--quick", action="store_true", help="coreset 1 %%")
    parser.add_argument("--leave-one-out", action="store_true", help="contrôle sur une famille jamais ajoutée")
    parser.add_argument("--b2", help="variante B2 (sinon proposed_b2 de config.yaml)")
    args = parser.parse_args()
    cfg = load_config()
    b2_mode = args.b2 or cfg["proposed_b2"]
    if b2_mode not in ("adabn", "instance", "coral"):
        raise SystemExit("Lancez d'abord l'étape 4 et reportez la variante choisie dans proposed_b2 (config.yaml).")
    categories = args.categories or cfg["pilot_categories"]
    coreset = 0.01 if args.quick else cfg["patchcore"]["coreset"]
    out = ROOT / "etape5" / ("resultats_quick" if args.quick else "resultats")
    out.mkdir(parents=True, exist_ok=True)

    split = load_split(cfg["split_file"])
    check_split(split)
    rows = []
    for category in categories:
        rows += evaluate_category(cfg, split, category, b2_mode, cfg["pilot_families"], cfg["b1_families"],
                                  cfg["val_levels"], coreset)
        pd.DataFrame(rows).to_csv(out / "resultats.csv", index=False)

    synthese = analyse(cfg, pd.DataFrame(rows), out)
    print(f"\n=== Validation (niveaux {cfg['val_levels']}), B2 = {b2_mode} ===")
    print(synthese.to_string())
    gain = synthese.loc["b1+b2+b3", "image_auroc"] - synthese.loc["b2+b3", "image_auroc"]
    loss = synthese.loc["vanilla", "image_auroc_origine"] - synthese.loc["b1", "image_auroc_origine"]
    print(f"\nB1 ajoute {gain:+.3f} d'AUROC à B2+B3 sous changement d'éclairage ; "
          f"il coûte {loss:+.3f} d'AUROC sous l'éclairage d'origine.")

    if args.leave_one_out:      # B1 construit SANS la famille testée : généralise-t-il à un éclairage inconnu ?
        loo = []
        for category in categories:
            for family in cfg["pilot_families"]:
                others = [f for f in cfg["b1_families"] if f != family]
                r = evaluate_category(cfg, split, category, b2_mode, [family], others, cfg["val_levels"], coreset,
                                      with_b2=False)
                loo += [{**x, "famille_exclue": family} for x in r if x["family"] == family]
                pd.DataFrame(loo).to_csv(out / "famille_exclue.csv", index=False)
        loo = pd.DataFrame(loo)
        print("\n=== B1 sur une famille jamais ajoutée à la banque (AUROC moyenne) ===")
        print(loo[loo.method.isin(["vanilla", "b1"])].pivot_table("image_auroc", "famille_exclue", "method").round(3))
    print(f"\nRésultats : {out}")


if __name__ == "__main__":
    main()
