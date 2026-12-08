"""Étape 3 (semaine 5) : étude pilote. PatchCore SANS correction, testé sous changements d'éclairage.

    python -m etape3.run                          # bottle, carpet, screw ; 5 familles x 5 niveaux
    python -m etape3.run --categories bottle --quick   # vérification rapide (coreset 1 %, niveaux 1, 3, 5)

QR1 : la dérive des statistiques internes du réseau (layer2, layer3) explique-t-elle la baisse de performance ?
QR2 : la dégradation est-elle surtout une perte de classement (AUROC) ou de calibration (F1 au seuil d'origine) ?

Pour chaque catégorie :
  1. banque construite sur le lot « bank » (éclairage d'origine) ;
  2. seuil source : seuil conforme (alpha) calculé sur le lot « calib » sous l'éclairage d'origine ;
  3. pour chaque famille et niveau : test décalé -> AUROC, AUROC pixel, AU-PRO, F1 et fausses alarmes au seuil
     source, F1 oracle ; lot calib décalé -> dérive des statistiques de canal (images normales, sans étiquette).
Résultats dans etape3/resultats/.
"""
import argparse
import gc

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lightshift import ROOT, load_config
from lightshift.decalages import apply_shift, shift_mask
from lightshift.donnees import check_split, load_image, load_mask, load_split
from lightshift.metriques import (au_pro, channel_drift, conformal_threshold, f1_at, f1_oracle,
                                  false_positive_rate, image_auroc, pixel_auroc)
from lightshift.patchcore import PatchCore


def evaluate_category(cfg, split, category, families, levels, coreset):
    sub = split[split.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    bank, calib = load(sub[sub.lot == "bank"].path), load(sub[sub.lot == "calib"].path)
    test = sub[sub.lot == "test"]
    test_images, labels = load(test.path), test.label.to_numpy()
    masks = [load_mask(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in test.path]

    model = PatchCore(**{**cfg["patchcore"], "coreset": coreset}, batch_size=cfg["batch_size"],
                      out_size=cfg["crop"]).fit(bank)
    calib_emb, ref_stats = model.embed(calib, with_stats=True)
    threshold = conformal_threshold(model.score(calib_emb, maps=False)[0], cfg["alpha"])
    del bank, calib_emb

    rows, scores_rows = [], []
    for family, level in [("none", 0)] + [(f, l) for f in families for l in levels]:
        shift = lambda images: [apply_shift(im, family, level, seed=cfg["split_seed"]) for im in images]
        scores, maps = model.predict(shift(test_images))
        _, stats = model.embed(shift(calib), with_stats=True)
        shifted_masks = np.stack([shift_mask(m, family, level) for m in masks])
        rows.append({
            "category": category, "family": family, "level": level,
            "image_auroc": image_auroc(labels, scores),
            "pixel_auroc": pixel_auroc(shifted_masks, maps), "au_pro": au_pro(shifted_masks, maps),
            "f1_source": f1_at(labels, scores, threshold), "fpr_source": false_positive_rate(labels, scores, threshold),
            "f1_oracle": f1_oracle(labels, scores), "seuil_source": threshold,
            "score_normales_moyen": float(scores[labels == 0].mean()),
            **{f"drift_{layer}": channel_drift(ref_stats[layer], stats[layer]) for layer in ref_stats}})
        scores_rows += [{"category": category, "family": family, "level": level, "path": p, "label": y, "score": s}
                        for p, y, s in zip(test.path, labels, scores)]
        r = rows[-1]
        print(f"  {category:8} {family:11} niveau {level} : AUROC {r['image_auroc']:.3f}  "
              f"F1 seuil source {r['f1_source']:.3f}  fausses alarmes {r['fpr_source']:.0%}")
        del maps
        gc.collect()
    return rows, scores_rows


def analyse(cfg, df, out):
    ref = df[df.family == "none"].set_index("category")
    shifted = df[df.family != "none"].copy()
    for metric in ["image_auroc", "au_pro", "f1_source", "f1_oracle"]:
        shifted[f"{metric}_drop"] = shifted.category.map(ref[metric]) - shifted[metric]

    # QR1 : corrélation de Spearman entre dérive et perte de performance, par couche
    qr1 = []
    for layer in ["drift_layer2", "drift_layer3"]:
        for target in ["image_auroc_drop", "au_pro_drop"]:
            for category, group in [("toutes", shifted), *shifted.groupby("category")]:
                rho, p = spearmanr(group[layer], group[target])
                qr1.append({"couche": layer.removeprefix("drift_"), "perte": target, "category": category,
                            "spearman": round(float(rho), 3), "p_value": round(float(p), 4), "points": len(group)})
    qr1 = pd.DataFrame(qr1)
    qr1.to_csv(out / "qr1_correlation.csv", index=False)

    # QR2 : baisse de classement (AUROC) vs baisse de calibration (F1 au seuil source), moyenne des catégories
    qr2 = shifted.groupby(["family", "level"])[
        ["image_auroc_drop", "f1_source_drop", "f1_oracle_drop", "fpr_source"]].mean().round(3).reset_index()
    qr2.to_csv(out / "qr2_classement_vs_calibration.csv", index=False)

    # Verdicts selon les critères fixés à l'étape 1
    overall = qr1[(qr1.category == "toutes") & (qr1.perte == "image_auroc_drop")].set_index("couche").spearman
    strongest = shifted[shifted.level == shifted.level.max()]
    auroc_drop, f1_drop = strongest.image_auroc_drop.mean(), strongest.f1_source_drop.mean()
    verdicts = pd.DataFrame([
        {"question": "QR1", "mesure": f"Spearman dérive/perte d'AUROC : layer2 {overall['layer2']}, layer3 {overall['layer3']}",
         "verdict": "soutenue" if (overall >= cfg["qr1_min_spearman"]).all() else "rejetée (ρ < seuil)"},
        {"question": "QR2", "mesure": f"niveau {shifted.level.max()} : baisse AUROC {auroc_drop:.3f} vs baisse F1 seuil source {f1_drop:.3f}",
         "verdict": "soutenue" if f1_drop > auroc_drop else "rejetée (l'AUROC baisse autant que le F1)"},
    ])
    verdicts.to_csv(out / "verdicts.csv", index=False)

    # Figures
    families = sorted(shifted.family.unique())
    fig, axes = plt.subplots(1, len(families), figsize=(4 * len(families), 3.5), sharey=True)
    for ax, family in zip(np.atleast_1d(axes), families):
        curve = pd.concat([ref.reset_index().assign(family=family), shifted[shifted.family == family]])
        curve = curve.groupby("level")[["image_auroc", "f1_source", "fpr_source"]].mean()
        curve.plot(ax=ax, marker="o", legend=ax is np.atleast_1d(axes)[0])
        ax.set_title(family), ax.set_xlabel("niveau"), ax.set_ylim(-0.02, 1.02)
    fig.suptitle("Classement (AUROC) vs calibration (F1 et fausses alarmes au seuil source)")
    fig.tight_layout()
    fig.savefig(out / "qr2_courbes.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, layer in zip(axes, ["drift_layer2", "drift_layer3"]):
        for family, group in shifted.groupby("family"):
            ax.scatter(group[layer], group.image_auroc_drop, label=family, s=18)
        ax.set_xlabel(f"dérive {layer.removeprefix('drift_')}"), ax.set_ylabel("perte d'AUROC image")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "qr1_derive.png", dpi=100)
    plt.close(fig)
    return qr1, qr2, verdicts


def main():
    parser = argparse.ArgumentParser(description="Étape 3 : étude pilote (QR1, QR2)")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--quick", action="store_true", help="coreset 1 %%, niveaux 1, 3, 5")
    args = parser.parse_args()
    cfg = load_config()
    categories = args.categories or cfg["pilot_categories"]
    levels = [1, 3, 5] if args.quick else cfg["pilot_levels"]
    coreset = 0.01 if args.quick else cfg["patchcore"]["coreset"]
    out = ROOT / "etape3" / ("resultats_quick" if args.quick else "resultats")
    out.mkdir(parents=True, exist_ok=True)

    split = load_split(cfg["split_file"])
    check_split(split)
    rows, scores_rows = [], []
    for category in categories:
        r, s = evaluate_category(cfg, split, category, cfg["pilot_families"], levels, coreset)
        rows += r
        scores_rows += s
        pd.DataFrame(rows).to_csv(out / "resultats.csv", index=False)      # sauvegarde au fil de l'eau
    pd.DataFrame(scores_rows).to_csv(out / "scores_par_image.csv", index=False)

    qr1, qr2, verdicts = analyse(cfg, pd.DataFrame(rows), out)
    print("\n=== QR1 : corrélation dérive / perte de performance (toutes catégories) ===")
    print(qr1[qr1.category == "toutes"].to_string(index=False))
    print("\n=== QR2 : baisse de classement vs baisse de calibration (moyenne des catégories) ===")
    print(qr2.to_string(index=False))
    print("\n=== Verdicts (critères de l'étape 1) ===")
    print(verdicts.to_string(index=False))
    print(f"\nRésultats : {out}")


if __name__ == "__main__":
    main()
