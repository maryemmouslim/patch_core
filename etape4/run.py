"""Étape 4 (semaines 6-7) : B2 (alignement des statistiques) et B3 (seuil conforme), choix de la variante B2.

    python -m etape4.run                               # bottle, carpet, screw ; niveaux de validation 2 et 4
    python -m etape4.run --categories bottle --quick   # vérification rapide (coreset 1 %)

On n'utilise ici QUE les niveaux de validation (2 et 4). Les niveaux de test (1, 3, 5) restent cachés
jusqu'à l'évaluation finale : sinon on choisirait la méthode sur les données qui servent à la juger.

Méthodes comparées :
  vanilla        PatchCore sans correction, seuil source (calculé sur le lot calib, éclairage d'origine)
  b2a / b2b / b2c  alignement adabn / instance / coral, seuil source
  b3             PatchCore sans correction, seuil conforme recalculé sur n images normales du nouvel éclairage
  b2x+b3         alignement + seuil conforme recalculé

Les n = 20 images « cibles » (normales, nouvel éclairage) sont tirées du lot calib : elles ne sont jamais dans le test.
Résultats dans etape4/resultats/ : resultats.csv, synthese.csv, choix.csv.
"""
import argparse
import gc

import numpy as np
import pandas as pd

from lightshift import ROOT, load_config
from lightshift.b2_alignement import Alignment
from lightshift.decalages import apply_shift, shift_mask
from lightshift.donnees import check_split, load_image, load_mask, load_split
from lightshift.metriques import (au_pro, conformal_threshold, f1_at, f1_oracle, false_positive_rate,
                                  image_auroc, pixel_auroc)
from lightshift.patchcore import PatchCore

SPACES = {"none": "vanilla", "adabn": "b2a", "instance": "b2b", "coral": "b2c"}   # alignement -> nom de méthode


def evaluate_category(cfg, split, category, families, levels, coreset):
    sub = split[split.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    bank_images, calib = load(sub[sub.lot == "bank"].path), load(sub[sub.lot == "calib"].path)
    test = sub[sub.lot == "test"]
    test_images, labels = load(test.path), test.label.to_numpy()
    masks = [load_mask(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in test.path]

    # 1. Banques : une banque brute (vanilla, adabn, coral) et une banque normalisée par instance (b2b)
    model = PatchCore(**{**cfg["patchcore"], "coreset": coreset}, batch_size=cfg["batch_size"], out_size=cfg["crop"])
    model.fit(bank_images, cfg["source_sample"])
    aligners = {m: Alignment(m, cfg["coral_shrinkage"]).fit_source(model.source_sample) for m in SPACES}
    banks = {m: model.bank for m in SPACES}
    banks["instance"] = model.build_bank(model.embed(bank_images), aligners["instance"])
    del bank_images
    gc.collect()

    # 2. Seuil source de chaque méthode : lot calib sous l'éclairage d'origine, aucune image cible
    calib_emb = model.embed(calib)
    source_threshold = {m: conformal_threshold(
        model.score(calib_emb, maps=False, transform=aligners[m], bank=banks[m])[0], cfg["alpha"]) for m in SPACES}
    del calib_emb

    # 3. Images cibles : n images normales du lot calib, toujours les mêmes (graine fixe)
    rng = np.random.default_rng(cfg["split_seed"])
    target_idx = rng.choice(len(calib), size=min(cfg["n_target"], len(calib)), replace=False)
    target = [calib[i] for i in target_idx]

    rows = []
    for family, level in [("none", 0)] + [(f, l) for f in families for l in levels]:
        shift = lambda images: [apply_shift(im, family, level, seed=cfg["split_seed"]) for im in images]
        test_emb, target_emb = model.embed(shift(test_images)), model.embed(shift(target))
        shifted_masks = np.stack([shift_mask(m, family, level) for m in masks])
        for space, name in SPACES.items():
            align = aligners[space]
            align.fit_target(target_emb.reshape(-1, target_emb.shape[-1]).float())
            scores, maps = model.score(test_emb, transform=align, bank=banks[space])
            target_scores = model.score(target_emb, maps=False, transform=align, bank=banks[space])[0]
            align.reset_target()
            common = {"category": category, "family": family, "level": level,
                      "image_auroc": image_auroc(labels, scores), "pixel_auroc": pixel_auroc(shifted_masks, maps),
                      "au_pro": au_pro(shifted_masks, maps), "f1_oracle": f1_oracle(labels, scores)}
            for method, threshold in [(name, source_threshold[space]),
                                      (("b3" if space == "none" else f"{name}+b3"),
                                       conformal_threshold(target_scores, cfg["alpha"]))]:
                rows.append({**common, "method": method, "seuil": threshold,
                             "f1": f1_at(labels, scores, threshold),
                             "fpr": false_positive_rate(labels, scores, threshold)})
            del maps
        for r in rows[-8:]:
            print(f"  {category:8} {family:11} niveau {level}  {r['method']:9} AUROC {r['image_auroc']:.3f}  "
                  f"AU-PRO {r['au_pro']:.3f}  F1 {r['f1']:.3f}  fausses alarmes {r['fpr']:.0%}")
        del test_emb, target_emb
        gc.collect()
    return rows


def analyse(cfg, df, out):
    shifted = df[df.family != "none"].copy()
    shifted["fpr_gap"] = (shifted.fpr - cfg["alpha"]).abs()         # écart au taux de fausses alarmes visé
    order = ["vanilla", "b2a", "b2b", "b2c", "b3", "b2a+b3", "b2b+b3", "b2c+b3"]
    synthese = (shifted.groupby("method")[["image_auroc", "pixel_auroc", "au_pro", "f1", "fpr", "fpr_gap", "f1_oracle"]]
                .mean().reindex(order).round(3))
    synthese.to_csv(out / "synthese.csv")

    # Choix de la variante B2 : meilleure AUROC image moyenne sur la validation (AU-PRO pour départager)
    b2 = synthese.loc[["b2a", "b2b", "b2c"]].sort_values(["image_auroc", "au_pro"], ascending=False)
    names = {"b2a": "adabn", "b2b": "instance", "b2c": "coral"}
    best = b2.index[0]
    choix = pd.DataFrame([{"variante_choisie": best, "mode": names[best],
                           "auroc_validation": b2.loc[best, "image_auroc"],
                           "gain_auroc_vs_vanilla": round(b2.loc[best, "image_auroc"] - synthese.loc["vanilla", "image_auroc"], 3),
                           "fpr_b3_moyen": synthese.loc["b3", "fpr"], "alpha": cfg["alpha"]}])
    choix.to_csv(out / "choix.csv", index=False)
    return synthese, choix


def main():
    parser = argparse.ArgumentParser(description="Étape 4 : B2 et B3 sur les niveaux de validation")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--quick", action="store_true", help="coreset 1 %%")
    args = parser.parse_args()
    cfg = load_config()
    categories = args.categories or cfg["pilot_categories"]
    coreset = 0.01 if args.quick else cfg["patchcore"]["coreset"]
    out = ROOT / "etape4" / ("resultats_quick" if args.quick else "resultats")
    out.mkdir(parents=True, exist_ok=True)
    assert not set(cfg["val_levels"]) & set(cfg["test_levels"]), "validation et test doivent être séparés"

    split = load_split(cfg["split_file"])
    check_split(split)
    rows, saved = [], out / "resultats.csv"
    if saved.exists():                                   # reprise : les catégories déjà terminées sont gardées
        rows = pd.read_csv(saved).to_dict("records")
        done = {r["category"] for r in rows}
        print(f"Reprise : déjà fait {sorted(done)}")
        categories = [c for c in categories if c not in done]
    for category in categories:
        rows += evaluate_category(cfg, split, category, cfg["pilot_families"], cfg["val_levels"], coreset)
        pd.DataFrame(rows).to_csv(out / "resultats.csv", index=False)      # sauvegarde au fil de l'eau

    synthese, choix = analyse(cfg, pd.DataFrame(rows), out)
    print("\n=== Moyenne sur les niveaux de validation (toutes familles, toutes catégories) ===")
    print(synthese.to_string())
    print("\n=== Choix de la variante B2 ===")
    print(choix.to_string(index=False))
    print(f"\n-> Reporter « proposed_b2: {choix.loc[0, 'mode']} » dans config.yaml.")
    print(f"   B3 : fausses alarmes moyennes {choix.loc[0, 'fpr_b3_moyen']:.0%} pour alpha = {cfg['alpha']:.0%}.")
    print(f"\nRésultats : {out}")


if __name__ == "__main__":
    main()
