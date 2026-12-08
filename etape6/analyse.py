"""Étape 6 : analyse statistique des expériences (niveaux de TEST).

    python -m etape6.analyse

Lit etape6/resultats/*.csv et écrit etape6/resultats/analyse/ :
  tableau_principal.csv   moyenne de chaque méthode + IC 95 % bootstrap (rééchantillonnage des catégories)
  par_categorie.csv       AUROC et fausses alarmes par catégorie : TOUTES les catégories, même les échecs
  par_niveau.csv          selon la sévérité (1, 3, 5)
  tests_wilcoxon.csv      tests appariés (unité : catégorie x famille x niveau)
  graines.csv, courbe_n.csv, ablations_*.csv, cout.csv
  verdicts.csv            QR3, QR4, QR5 et GO/NO-GO 2 selon les critères de l'étape 1
  figures *.png, resume.md
"""
import math

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lightshift import ROOT, load_config

IN = ROOT / "etape6" / "resultats"
OUT = IN / "analyse"
ORDER = ["vanilla", "b3", "b1", "b1+b3", "b2a", "b2a+b3", "b2b", "b2b+b3", "b2c", "b2c+b3", "b1+b2b", "b1+b2b+b3"]
METRICS = ["image_auroc", "ap", "au_pro", "pixel_auroc", "f1", "fpr", "fpr_gap"]
COLORS = ["#257de0", "#f47230", "#00b894"]          # palette de référence validée, 3 séries au plus
INK, MUTED = "#191919", "#666666"


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)


def bootstrap(df, metric, n_boot, rng):
    """Moyenne et IC 95 % : on rééchantillonne les catégories (l'unité indépendante), pas les images."""
    per_cat = df.groupby("category")[metric].mean().to_numpy()
    if len(per_cat) < 2:
        return per_cat.mean(), np.nan, np.nan
    means = rng.choice(per_cat, (n_boot, len(per_cat))).mean(1)
    return per_cat.mean(), *np.percentile(means, [2.5, 97.5])


def paired(df, a, b, metric, alternative):
    keys = ["category", "family", "level"]
    x = df[df.method == a].set_index(keys)[metric]
    y = df[df.method == b].set_index(keys)[metric]
    x, y = x.align(y, join="inner")
    try:
        p = float(wilcoxon(x, y, alternative=alternative).pvalue)
    except ValueError:                                # toutes les différences sont nulles
        p = 1.0
    return {"comparaison": f"{a} vs {b}", "metrique": metric, "hypothese": f"{a} {'>' if alternative == 'greater' else '<'} {b}",
            "moyenne_a": round(x.mean(), 4), "moyenne_b": round(y.mean(), 4), "ecart": round(x.mean() - y.mean(), 4),
            "a_meilleur_dans": f"{int(((x > y) if alternative == 'greater' else (x < y)).sum())}/{len(x)}",
            "p_value": p, "significatif_5pc": p < 0.05}


def principal(cfg, rng, md, verdicts):
    df = pd.read_csv(IN / "principal.csv")
    shifted, clean = df[df.family != "none"], df[df.family == "none"]
    methods = [m for m in ORDER if m in set(df.method)]
    table = []
    for m in methods:
        row = {"method": m}
        for metric in METRICS:
            mean, lo, hi = bootstrap(shifted[shifted.method == m], metric, cfg["bootstrap"], rng)
            row[metric] = round(mean, 3)
            row[f"{metric}_ic95"] = f"[{lo:.3f}, {hi:.3f}]"
        row["image_auroc_origine"] = round(clean[clean.method == m].image_auroc.mean(), 3)
        row["fpr_origine"] = round(clean[clean.method == m].fpr.mean(), 3)
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(OUT / "tableau_principal.csv", index=False)

    per_cat = shifted.pivot_table(index="category", columns="method", values=["image_auroc", "fpr"]).round(3)
    per_cat.to_csv(OUT / "par_categorie.csv")
    per_level = shifted.pivot_table(index="level", columns="method", values=["image_auroc", "fpr", "au_pro"]).round(3)
    per_level.to_csv(OUT / "par_niveau.csv")

    tests = pd.DataFrame([
        paired(shifted, "b2a", "vanilla", "image_auroc", "greater"),
        paired(shifted, "b2b", "vanilla", "image_auroc", "greater"),
        paired(shifted, "b2c", "vanilla", "image_auroc", "greater"),
        paired(shifted, "b1", "vanilla", "image_auroc", "greater"),
        paired(shifted, "b1+b2b", "b2b", "image_auroc", "greater"),
        paired(shifted, "b3", "vanilla", "fpr_gap", "less"),
        paired(shifted, "b2b+b3", "vanilla", "fpr_gap", "less"),
        paired(shifted, "b2b", "vanilla", "fpr_gap", "less"),
        paired(shifted, "b2b+b3", "vanilla", "f1", "greater"),
        paired(shifted, "b2b+b3", "b3", "f1", "greater"),
        paired(shifted, "b1+b2b+b3", "b2b+b3", "f1", "greater"),
        paired(shifted, "b2b+b3", "vanilla", "au_pro", "greater"),
    ])
    tests.to_csv(OUT / "tests_wilcoxon.csv", index=False)

    t = tests.set_index(["comparaison", "metrique"])
    b2_ok = t.loc[("b2b vs vanilla", "image_auroc"), "significatif_5pc"]
    b3_ok = t.loc[("b3 vs vanilla", "fpr_gap"), "significatif_5pc"]
    verdicts.append({"question": "QR3", "mesure": f"B2 (instance) > vanilla en AUROC : p = {t.loc[('b2b vs vanilla', 'image_auroc'), 'p_value']:.2g} ; "
                     f"B3 < vanilla en |FPR - α| : p = {t.loc[('b3 vs vanilla', 'fpr_gap'), 'p_value']:.2g}",
                     "verdict": "soutenue" if b2_ok and b3_ok else "rejetée"})
    best = table.set_index("method")
    verdicts.append({"question": "GO/NO-GO 2", "mesure": f"AUROC vanilla {best.loc['vanilla', 'image_auroc']} -> b2b {best.loc['b2b', 'image_auroc']} ; "
                     f"|FPR - α| vanilla {best.loc['vanilla', 'fpr_gap']} -> b2b+b3 {best.loc['b2b+b3', 'fpr_gap']}",
                     "verdict": "GO" if b2_ok or b3_ok else "NO-GO (étude diagnostique)"})

    # Figures : AUROC et fausses alarmes par méthode (deux graphiques, jamais deux axes)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in [(axes[0], "image_auroc", "AUROC image (classement)"),
                              (axes[1], "fpr", "Fausses alarmes au seuil (calibration)")]:
        ci = table[f"{metric}_ic95"].str.strip("[]").str.split(", ", expand=True).astype(float)
        y = np.arange(len(table))[::-1]
        ax.barh(y, table[metric], color=COLORS[0], height=0.6)
        ax.errorbar(table[metric], y, xerr=[table[metric] - ci[0], ci[1] - table[metric]], fmt="none", ecolor=INK, lw=1)
        ax.set_yticks(y, table.method)
        for yi, v in zip(y, table[metric]):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=MUTED)
        if metric == "fpr":
            ax.axvline(cfg["alpha"], color=COLORS[1], lw=2, ls="--")
            ax.text(cfg["alpha"] + 0.01, y[0] + 0.6, f"α = {cfg['alpha']}", color=INK, fontsize=9)
            ax.set_xlim(0, 1.1)
        else:
            ax.set_xlim(max(0, table[metric].min() - 0.08), 1.03)
        ax.set_title(title, color=INK, loc="left")
        style(ax)
        ax.grid(axis="x", color="#e6e6e6"), ax.grid(axis="y", visible=False)
    fig.suptitle("Niveaux de test 1, 3, 5 - 15 catégories (IC 95 % bootstrap sur les catégories)", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "methodes.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    curve = df.groupby(["method", "level"])[["image_auroc", "fpr"]].mean().reset_index()
    for ax, metric, title in [(axes[0], "image_auroc", "AUROC image"), (axes[1], "fpr", "Fausses alarmes")]:
        for color, m in zip(COLORS, ["vanilla", "b2b+b3", "b1+b2b+b3"]):
            c = curve[curve.method == m]
            ax.plot(c.level, c[metric], color=color, lw=2, marker="o", ms=8, label=m)
            ax.annotate(m, (c.level.iloc[-1], c[metric].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        if metric == "fpr":
            ax.axhline(cfg["alpha"], color=MUTED, lw=1, ls="--")
        ax.set_xlabel("niveau (0 = éclairage d'origine)", color=MUTED), ax.set_title(title, color=INK, loc="left")
        ax.set_xticks([0, 1, 3, 5])
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "niveaux.png", dpi=120)
    plt.close(fig)

    md.append("## Résultat principal (niveaux de test, 15 catégories)\n")
    md.append(table[["method", "image_auroc", "image_auroc_ic95", "au_pro", "f1", "fpr", "fpr_ic95", "image_auroc_origine"]]
              .to_markdown(index=False))
    md.append("\n\n## Tests de Wilcoxon appariés\n")
    md.append(tests.to_markdown(index=False))
    md.append("\n\n## Par catégorie (AUROC, fausses alarmes)\n")
    cats = shifted.pivot_table(index="category", columns="method", values="image_auroc")[["vanilla", "b2b+b3", "b1+b2b+b3"]]
    fprs = shifted.pivot_table(index="category", columns="method", values="fpr")[["vanilla", "b3", "b2b+b3", "b1+b2b+b3"]]
    md.append(cats.round(3).join(fprs.round(3), lsuffix="_auroc", rsuffix="_fpr").to_markdown())
    return df


def graines(md):
    path = IN / "graines.csv"
    if not path.exists():
        return
    df = pd.concat([pd.read_csv(IN / "principal.csv").query("family != 'none'"), pd.read_csv(path)])
    df = df[df.category.isin(pd.read_csv(path).category.unique()) & df.method.isin(pd.read_csv(path).method.unique())]
    per_seed = df.groupby(["method", "category", "seed"])[["image_auroc", "fpr"]].mean()
    spread = per_seed.groupby(["method", "category"]).agg(["mean", "std"]).round(4)
    spread.to_csv(OUT / "graines.csv")
    md.append("\n\n## Variabilité entre graines (0, 1, 2 ; catégories pilotes)\n")
    md.append(spread.to_markdown())


def courbe_n(cfg, md, verdicts):
    path = IN / "courbe_n.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    keys = ["method", "n_target"]
    mean = df.groupby(keys)[["image_auroc", "fpr", "fpr_gap", "f1"]].mean()
    std = df.groupby(keys + ["category", "family"])[["image_auroc", "fpr"]].std().groupby(keys).mean()
    curve = mean.join(std.add_suffix("_std_tirages")).round(4).reset_index()
    curve.to_csv(OUT / "courbe_n.csv", index=False)
    s = curve.set_index(keys)
    # Critère de l'étape 1 : écart-type entre tirages plus grand à n = 5 qu'à n = 50. Or n = 50 = tout le lot calib
    # (un seul tirage possible) : on compare à n = 20. Pour B3, n < 9 est impossible avec α = 0,1 (seuil infini,
    # aucune détection) : on juge donc la variance sur B2a, la brique qui dépend des images cibles quand n est petit.
    sd = {n: s.loc[("b2a", n), "image_auroc_std_tirages"] for n in (1, 5, 20)}
    au = {n: s.loc[("b2a", n), "image_auroc"] for n in (0, 1, 5, 20)}
    n_min = math.ceil(1 / cfg["alpha"]) - 1
    verdicts.append({"question": "QR4", "mesure":
                     f"écart-type de l'AUROC de B2a entre 5 tirages : n=1 {sd[1]:.3f}, n=5 {sd[5]:.3f}, n=20 {sd[20]:.3f} ; "
                     f"AUROC B2a : n=1 {au[1]:.3f}, n=5 {au[5]:.3f}, n=20 {au[20]:.3f} (vanilla {au[0]:.3f}) ; "
                     f"B3 impossible sous n={n_min} (α={cfg['alpha']}) ; fausses alarmes b2b+b3 : "
                     f"n=20 {s.loc[('b2b+b3', 20), 'fpr']:.2f}, n=50 {s.loc[('b2b+b3', 50), 'fpr']:.2f}",
                     "verdict": ("soutenue en partie : la variance explose bien sous 20 images, mais 5 ne suffisent "
                                 "pas (B2a pire que vanilla, B3 impossible) : il faut n ≥ 20" if sd[5] > sd[20]
                                 else "rejetée")})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in [(axes[0], "image_auroc", "AUROC image"), (axes[1], "fpr", "Fausses alarmes (seuil B3)")]:
        methods = ["b2a", "b2b", "b2c"] if metric == "image_auroc" else ["b3", "b2a+b3", "b2b+b3"]
        for color, m in zip(COLORS, methods):
            c = curve[curve.method == m]
            x = c.n_target.clip(lower=0.5)
            ax.plot(x, c[metric], color=color, lw=2, marker="o", ms=8, label=m)
            ax.fill_between(x, c[metric] - c[f"{metric}_std_tirages"].fillna(0),
                            c[metric] + c[f"{metric}_std_tirages"].fillna(0), color=color, alpha=0.15, lw=0)
        if metric == "fpr":
            ax.axhline(cfg["alpha"], color=MUTED, lw=1, ls="--")
        ax.set_xscale("log"), ax.set_xticks([0.5, 1, 5, 20, 50], ["0", "1", "5", "20", "50"])
        ax.set_xlabel("n images normales cibles", color=MUTED), ax.set_title(title, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    fig.suptitle(f"QR4 : nombre d'images cibles (niveau {cfg['ablation_level']}, bande = écart-type entre 5 tirages)", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "courbe_n.png", dpi=120)
    plt.close(fig)
    md.append("\n\n## QR4 : courbe en n\n")
    md.append(curve.to_markdown(index=False))


def ablations(md):
    path = IN / "ablations.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    md.append("\n\n## Ablations (niveau 3, catégories pilotes)\n")
    for name, group in df.groupby("ablation"):
        t = group.pivot_table(index="variante", columns="method", values=["image_auroc", "fpr"]).round(3)
        t.to_csv(OUT / f"ablation_{name}.csv")
        md.append(f"\n### {name}\n")
        md.append(t.to_markdown())


def cout(md, verdicts):
    path = IN / "cout.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).groupby("setup")[["latence_p50_ms", "latence_p95_ms", "calibration_s", "banque_mo",
                                              "construction_s"]].mean()
    df["surcout_p95"] = df.latence_p95_ms / df.loc["vanilla", "latence_p95_ms"] - 1
    df = df.round(3)
    df.to_csv(OUT / "cout.csv")
    over = df.loc[["b2a", "b2b"], "surcout_p95"].max()
    verdicts.append({"question": "QR5", "mesure": f"surcoût p95 de B2 : {over:+.1%} ; B3 : 0 à l'inférence (seuil seul), "
                     f"calibration {df.loc['vanilla', 'calibration_s']:.1f} s ; B1 : construction "
                     f"{df.loc['b1', 'construction_s']:.0f} s vs {df.loc['vanilla', 'construction_s']:.0f} s "
                     f"(x{df.loc['b1', 'construction_s'] / df.loc['vanilla', 'construction_s']:.1f}), "
                     "banque de même taille (budget égal)",
                     "verdict": "soutenue" if over <= 0.05 else "rejetée (surcoût > 5 %)"})
    md.append("\n\n## QR5 : coût (CPU, une image à la fois)\n")
    md.append(df.to_markdown())


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    md, verdicts = ["# Étape 6 : résultats sur les niveaux de test\n"], []
    principal(cfg, rng, md, verdicts)
    graines(md)
    courbe_n(cfg, md, verdicts)
    ablations(md)
    cout(md, verdicts)
    verdicts = pd.DataFrame(verdicts)
    verdicts.to_csv(OUT / "verdicts.csv", index=False)
    md.insert(1, "## Verdicts\n\n" + verdicts.to_markdown(index=False) + "\n")
    (OUT / "resume.md").write_text("\n".join(md), encoding="utf-8")
    print(verdicts.to_string(index=False))
    print(f"\nRésultats : {OUT}")


if __name__ == "__main__":
    main()
