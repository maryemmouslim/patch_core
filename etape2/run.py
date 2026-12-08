"""Étape 2 (semaines 3-4) : données, générateur de changements d'éclairage, reproduction de PatchCore.

    python -m etape2.run                          # catégories de config.yaml (bottle, carpet, screw)
    python -m etape2.run --categories bottle --quick   # vérification rapide (coreset 1 %)

Ce que fait le script :
  1. Découpage : crée etape2/split.csv (banque / calib / test) la première fois, puis le relit tel quel.
  2. Générateur : enregistre une image de chaque famille d'éclairage, niveaux 0 à 5.
  3. Reproduction (GO/NO-GO 1) : PatchCore sous l'éclairage d'origine, selon deux protocoles :
       - "article" : banque = tout train/good, comme dans l'article ; c'est lui qu'on compare aux valeurs publiées ;
       - "projet"  : banque = train/good sans le lot calib, comme dans la suite du projet.
     Pour "projet", on contrôle aussi le seuil source : seuil conforme calculé sur le lot calib, puis taux de fausses
     alarmes réel sur les images normales du test (doit être proche de alpha).
Résultats dans etape2/resultats/.
"""
import argparse
import gc
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lightshift import ROOT, load_config
from lightshift.decalages import GEOMETRIC, PHOTOMETRIC, apply_shift
from lightshift.donnees import check_split, create_split, load_image, load_mask, load_split, summary
from lightshift.metriques import au_pro, conformal_threshold, false_positive_rate, image_auroc, pixel_auroc
from lightshift.patchcore import PatchCore

OUT = ROOT / "etape2" / "resultats"


def get_split(cfg) -> pd.DataFrame:
    path = Path(cfg["split_file"])
    if path.exists():
        df = load_split(path)
        print(f"Découpage relu depuis {path} (jamais recréé).")
    else:
        df = create_split(cfg["data_root"], cfg["calib_size"], cfg["split_seed"])
        df.to_csv(path, index=False)
        print(f"Découpage créé : {path}")
    check_split(df)
    return df


def preview_shifts(cfg, df, category):
    rel = df[(df.category == category) & (df.lot == "calib")].path.iloc[0]
    image = load_image(cfg["data_root"], rel, cfg["image_size"], cfg["crop"])
    families = PHOTOMETRIC + GEOMETRIC
    fig, axes = plt.subplots(len(families), 6, figsize=(12, 2 * len(families)))
    for row, family in enumerate(families):
        for level in range(6):
            ax = axes[row, level]
            ax.imshow(apply_shift(image, family, level, seed=cfg["split_seed"]))
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(f"niveau {level}", fontsize=9)
        axes[row, 0].set_ylabel(family)
    fig.tight_layout()
    fig.savefig(OUT / f"decalages_{category}.png", dpi=80)
    plt.close(fig)


def reproduce(cfg, df, category, coreset) -> list:
    sub = df[df.category == category]
    load = lambda paths: [load_image(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in paths]
    bank, calib = load(sub[sub.lot == "bank"].path), load(sub[sub.lot == "calib"].path)
    test = sub[sub.lot == "test"]
    test_images, labels = load(test.path), test.label.to_numpy()
    masks = np.stack([load_mask(cfg["data_root"], p, cfg["image_size"], cfg["crop"]) for p in test.path])
    rows = []
    for protocol, train in [("article", bank + calib), ("projet", bank)]:
        start = time.perf_counter()
        params = {**cfg["patchcore"], "coreset": coreset}
        model = PatchCore(**params, batch_size=cfg["batch_size"], out_size=cfg["crop"]).fit(train)
        scores, maps = model.predict(test_images)
        row = {"category": category, "protocol": protocol, "train_images": len(train),
               "bank_patches": len(model.bank), "image_auroc": image_auroc(labels, scores),
               "pixel_auroc": pixel_auroc(masks, maps), "au_pro": au_pro(masks, maps)}
        if protocol == "projet":
            threshold = conformal_threshold(model.predict(calib, maps=False)[0], cfg["alpha"])
            row.update(alpha=cfg["alpha"], seuil_source=threshold,
                       fpr_test_normales=false_positive_rate(labels, scores, threshold))
        row["time_s"] = round(time.perf_counter() - start, 1)
        rows.append(row)
        print(f"  {category} / {protocol} : AUROC image {row['image_auroc']:.4f} ({row['time_s']} s)")
        del model, maps
        gc.collect()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Étape 2 : données, décalages, reproduction de PatchCore")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--quick", action="store_true", help="coreset 1 %% pour vérifier rapidement")
    args = parser.parse_args()
    cfg = load_config()
    categories = args.categories or cfg["reproduction_categories"]
    coreset = 0.01 if args.quick else cfg["patchcore"]["coreset"]
    OUT.mkdir(parents=True, exist_ok=True)

    print("\n=== 1. Découpage des données ===")
    df = get_split(cfg)
    table = summary(df)
    table.to_csv(OUT / "donnees.csv", index=False)
    print(table.to_string(index=False))

    print("\n=== 2. Générateur de changements d'éclairage ===")
    for category in categories:
        preview_shifts(cfg, df, category)
    print(f"Images enregistrées : {OUT}/decalages_<catégorie>.png")

    print(f"\n=== 3. Reproduction de PatchCore (coreset {coreset:.0%}) ===")
    rows = []
    for category in categories:
        rows += reproduce(cfg, df, category, coreset)
    res = pd.DataFrame(rows)
    res["published_auroc"] = res.category.map(cfg["published_image_auroc"])
    res["ecart_points"] = (100 * res.image_auroc - res.published_auroc).round(2)
    name = "reproduction_quick.csv" if args.quick else "reproduction.csv"
    res.to_csv(OUT / name, index=False)
    print(res.round(4).to_string(index=False))

    article = res[res.protocol == "article"]
    if args.quick:
        print("\nMode rapide : pas de verdict GO/NO-GO (coreset réduit).")
    elif article.published_auroc.notna().all():
        ok = (article.ecart_points.abs() <= 1).all()
        print(f"\nGO/NO-GO 1 : {'GO' if ok else 'NO-GO'} (écart toléré : ±1 point d'AUROC image, protocole article)")
    else:
        print("\nGO/NO-GO 1 : recopier les valeurs publiées dans published_image_auroc (config.yaml).")


if __name__ == "__main__":
    main()
