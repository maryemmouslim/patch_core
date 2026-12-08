"""Étape 7 : analyse des limites.

    python -m etape7.analyse

Écrit etape7/resultats/analyse/ : verdicts.csv (QR6), echangeabilite.csv, derive.csv, echecs.csv,
comparaison_rd.csv, resume.md.
"""
import numpy as np
import pandas as pd

from lightshift import ROOT, load_config

P6 = ROOT / "etape6" / "resultats"
IN = ROOT / "etape7" / "resultats"
OUT = IN / "analyse"
PROPOSED = ["b2b+b3", "b1+b2b+b3"]


def recovery(df, clean):
    """Part de la perte d'AUROC de vanilla que la méthode rattrape (1 = tout, 0 = rien), conditions où vanilla perd > 1 pt."""
    v = df[df.method == "vanilla"].set_index(["category", "family", "level"]).image_auroc
    loss = v.index.get_level_values("category").map(clean) - v
    out = {}
    for m in PROPOSED:
        x = df[df.method == m].set_index(["category", "family", "level"]).image_auroc.reindex(v.index)
        keep = loss > 0.01
        out[m] = float(((x - v)[keep] / loss[keep]).median()) if keep.any() else np.nan
    return out, int(keep.sum())


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    alpha = cfg["alpha"]
    md, verdicts = ["# Étape 7 : limites\n"], []
    main_df = pd.read_csv(P6 / "principal.csv")
    clean = main_df[(main_df.family == "none") & (main_df.method == "vanilla")].set_index("category").image_auroc
    photo = main_df[main_df.family != "none"]

    # QR6 : décalages non photométriques
    path = IN / "geometrique.csv"
    if path.exists():
        geo = pd.read_csv(path)
        rec_photo, n_photo = recovery(photo, clean)
        rec_geo, n_geo = recovery(geo, clean)
        summary = pd.concat([photo.assign(type="photométrique"), geo.assign(type="géométrique")])
        summary = summary[summary.method.isin(["vanilla", "b3", "b2b", "b2b+b3", "b1+b2b+b3"])]
        table = summary.pivot_table(index=["type", "family"], columns="method", values=["image_auroc", "fpr"]).round(3)
        table.to_csv(OUT / "qr6_familles.csv")
        rec = pd.DataFrame({"photométrique": rec_photo, "géométrique": rec_geo}).round(3)
        rec.to_csv(OUT / "qr6_recuperation.csv")
        worse = rec_geo["b2b+b3"] < rec_photo["b2b+b3"]
        verdicts.append({"question": "QR6", "mesure": f"part de la perte d'AUROC rattrapée par b2b+b3 (médiane) : photométrique "
                         f"{rec_photo['b2b+b3']:.2f} ({n_photo} conditions), géométrique {rec_geo['b2b+b3']:.2f} ({n_geo} conditions)",
                         "verdict": "soutenue (la méthode récupère moins sous flou/perspective)" if worse
                         else "rejetée (la méthode récupère autant sous flou/perspective)"})
        md.append("## QR6 : flou et perspective\n\nPart de la perte d'AUROC de vanilla rattrapée (médiane) :\n")
        md.append(rec.to_markdown())
        md.append("\n\nAUROC et fausses alarmes par famille :\n")
        md.append(table.to_markdown())

    # Échangeabilité sans décalage : seuil source (lot calib = train/good) appliqué aux normales du test
    ex = main_df[(main_df.family == "none") & (main_df.method == "vanilla")][["category", "fpr"]]
    ex = ex.assign(probleme=ex.fpr > 2 * alpha).sort_values("fpr", ascending=False).round(3)
    ex.to_csv(OUT / "echangeabilite.csv", index=False)
    md.append(f"\n\n## Échangeabilité calib / test, éclairage d'origine (α = {alpha})\n\n"
              f"Fausses alarmes du seuil source sur les images normales du test. Au-delà de 2α, les images de "
              f"calibration (train/good) ne sont pas échangeables avec celles du test.\n")
    md.append(ex.to_markdown(index=False))

    # Dérive continue après la calibration
    path = IN / "derive.csv"
    if path.exists():
        d = pd.read_csv(path).groupby(["method", "niveau_calibration", "niveau_test"])[["fpr", "f1"]].mean().round(3)
        d.to_csv(OUT / "derive.csv")
        md.append("\n\n## B3 quand l'éclairage continue de dériver après la calibration\n\n"
                  "Images cibles prises au niveau a, test au niveau b. La garantie FPR ≤ α ne couvre pas ce cas.\n")
        md.append(d.to_markdown())

    # Analyse d'échecs de la méthode proposée
    keys = ["category", "family", "level"]
    v = photo[photo.method == "vanilla"].set_index(keys)
    m = photo[photo.method == "b2b+b3"].set_index(keys)
    fail = pd.DataFrame({"auroc_vanilla": v.image_auroc, "auroc_b2b_b3": m.image_auroc, "fpr_b2b_b3": m.fpr})
    fail["auroc_degradee"] = fail.auroc_b2b_b3 < fail.auroc_vanilla - 0.01
    fail["fausses_alarmes_hors_garantie"] = fail.fpr_b2b_b3 > 2 * alpha
    per_cat = fail.groupby("category")[["auroc_degradee", "fausses_alarmes_hors_garantie"]].mean().round(2)
    per_cat.to_csv(OUT / "echecs_par_categorie.csv")
    worst = fail.assign(ecart=fail.auroc_b2b_b3 - fail.auroc_vanilla).sort_values("ecart").head(10).round(3)
    worst.to_csv(OUT / "echecs_pires.csv")
    md.append("\n\n## Analyse d'échecs de b2b+b3 (part des conditions par catégorie)\n")
    md.append(per_cat.to_markdown())
    md.append("\n\nLes 10 conditions où b2b+b3 perd le plus d'AUROC par rapport à vanilla :\n")
    md.append(worst.to_markdown())

    # Modèle de nature différente
    path = IN / "reverse_distillation.csv"
    if path.exists():
        rd = pd.read_csv(path)
        pc = main_df[main_df.category.isin(rd.category.unique()) & main_df.method.isin(["vanilla", "b3", "b2b+b3"])]
        both = pd.concat([rd, pc])
        both["condition"] = np.where(both.family == "none", "origine", "décalée")
        comp = both.groupby(["method", "condition"])[["image_auroc", "au_pro", "fpr"]].mean().unstack().round(3)
        comp.to_csv(OUT / "comparaison_rd.csv")
        md.append("\n\n## Comparaison : Reverse Distillation réduite (ResNet-18, CPU) vs PatchCore\n")
        md.append(comp.to_markdown())

    md.append("\n\n## Non réalisé\n\n- MVTec AD 2 : données absentes (téléchargement sous licence, évaluation via serveur).\n"
              "- Anomalies logiques : MVTec AD n'en contient pas (MVTec LOCO serait nécessaire).\n"
              "- Méthode d'adaptation récente spécifique à la détection d'anomalies (ex. RoDA) : non réimplémentée.\n")
    verdicts = pd.DataFrame(verdicts)
    verdicts.to_csv(OUT / "verdicts.csv", index=False)
    if len(verdicts):
        md.insert(1, "## Verdict\n\n" + verdicts.to_markdown(index=False) + "\n")
    (OUT / "resume.md").write_text("\n".join(md), encoding="utf-8")
    print(verdicts.to_string(index=False))
    print(f"\nRésultats : {OUT}")


if __name__ == "__main__":
    main()
