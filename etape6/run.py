"""Étape 6 (semaines 9-10) : expériences complètes sur les niveaux de TEST, ablations, courbe en n, coût.

    python -m etape6.run principal    # 15 catégories x 5 familles x niveaux 1, 3, 5 (QR3)
    python -m etape6.run graines      # graines 1 et 2 sur les catégories pilotes (variabilité)
    python -m etape6.run courbe_n     # QR4 : n = 0, 1, 5, 20, 50 images cibles, 5 tirages
    python -m etape6.run ablations    # couches, taille du coreset avec/sans B1, familles de B1
    python -m etape6.run cout         # QR5 : latence p50/p95, mémoire, temps de calibration
    python -m etape6.analyse          # tableaux avec IC bootstrap, tests de Wilcoxon, verdicts, figures

Option --quick : catégories pilotes seulement, pour vérifier. Chaque commande reprend là où elle s'est arrêtée.
C'est la première fois que les niveaux de test (1, 3, 5) sont utilisés ; plus rien n'est réglé ici.
"""
import argparse
import gc
import time

import numpy as np
import pandas as pd

from lightshift import ROOT, load_config
from lightshift.donnees import check_split, load_split
from lightshift.evaluation import Experiment, load_category
from lightshift.metriques import conformal_threshold
from lightshift.suivi import log_run

OUT = ROOT / "etape6" / "resultats"


def resume(path):
    """Lignes déjà calculées (reprise après un arrêt)."""
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)


def principal(cfg, split, categories):
    path = OUT / "principal.csv"
    rows = resume(path)
    done = {r["category"] for r in rows}
    conditions = [("none", 0)] + [(f, l) for f in cfg["pilot_families"] for l in cfg["test_levels"]]
    for category in [c for c in categories if c not in done]:
        exp = Experiment(cfg, load_category(cfg, split, category), cfg["main_setups"], cfg["main_coreset"])
        rows += exp.run(conditions)
        save(rows, path)
        del exp
        gc.collect()
    return path


def graines(cfg, split, categories):
    path = OUT / "graines.csv"
    rows = resume(path)
    done = {(r["category"], r["seed"]) for r in rows}
    conditions = [(f, l) for f in cfg["pilot_families"] for l in cfg["test_levels"]]
    for seed in cfg["seeds"][1:]:                    # la graine 0 est dans principal.csv
        for category in categories:
            if (category, seed) in done:
                continue
            exp = Experiment(cfg, load_category(cfg, split, category), ["vanilla", "b1", "b2b", "b1+b2b"],
                             cfg["main_coreset"], seed=seed)
            rows += exp.run(conditions, pixel=False)
            save(rows, path)
            del exp
            gc.collect()
    return path


def courbe_n(cfg, split, categories):
    path = OUT / "courbe_n.csv"
    rows = resume(path)
    done = {r["category"] for r in rows}
    level = cfg["ablation_level"]
    for category in [c for c in categories if c not in done]:
        exp = Experiment(cfg, load_category(cfg, split, category), ["vanilla", "b2a", "b2b", "b2c"], cfg["main_coreset"])
        for family in cfg["pilot_families"]:
            test_emb, calib_emb, _ = exp.embed_condition(family, level)
            for n in cfg["n_curve"]:
                for draw in range(cfg["n_draws"] if 0 < n < len(exp.data.calib) else 1):
                    target = calib_emb[exp.target_indices(n, draw)] if n else calib_emb[:0]
                    for setup in exp.setups:          # n = 0 : B2 a/c ne font rien, B3 n'a pas de seuil (inf)
                        r, _ = exp.evaluate(setup, test_emb, target)
                        rows += [{"category": category, "family": family, "level": level, "n_target": n,
                                  "draw": draw, **x} for x in r]
            print(f"  {category:10} {family:11} courbe en n terminée", flush=True)
        save(rows, path)
        del exp
        gc.collect()
    return path


def ablations(cfg, split, categories):
    path = OUT / "ablations.csv"
    rows = resume(path)
    done = {(r["ablation"], r["variante"], r["category"]) for r in rows}
    conditions = [(f, cfg["ablation_level"]) for f in cfg["pilot_families"]]
    plans = [("couches", "+".join(layers), dict(layers=layers), ["vanilla", "b2b"])
             for layers in (["layer2"], ["layer3"], ["layer2", "layer3"])]
    plans += [("coreset", f"{c:.0%}", dict(coreset=c), ["vanilla", "b1", "b2b", "b1+b2b"])
              for c in cfg["ablation_coresets"]]
    plans += [("famille_b1", f, dict(b1_families=[f]), ["b1", "b1+b2b"]) for f in cfg["b1_families"]]
    for ablation, variant, kwargs, setups in plans:
        for category in categories:
            if (ablation, variant, category) in done:
                continue
            if ablation == "coreset" and kwargs["coreset"] > 0.10 and category not in cfg["ablation_large_coreset_categories"]:
                continue                              # 25 % : recherche kNN 25x plus longue sur CPU -> bottle seule
            exp = Experiment(cfg, load_category(cfg, split, category), setups,
                             **{"coreset": cfg["main_coreset"], **kwargs})
            print(f"[{ablation} = {variant}] {category}", flush=True)
            rows += [{"ablation": ablation, "variante": variant, **x} for x in exp.run(conditions, verbose=False)]
            save(rows, path)
            del exp
            gc.collect()
    return path


def cout(cfg, split, categories):
    """Latence par image (extraction + alignement + score), mémoire de la banque, temps de calibration."""
    rows = []
    for category in categories:
        data = load_category(cfg, split, category)
        exp = Experiment(cfg, data, ["vanilla", "b1", "b2a", "b2b", "b1+b2b"], cfg["main_coreset"])
        images = exp.shift(data.test[:40], "gamma", 3)
        target = exp.shift([data.calib[i] for i in exp.target_indices(cfg["n_target"])], "gamma", 3)
        exp.model.batch_size = 1
        for setup in exp.setups:
            t0 = time.perf_counter()                # calibration : n images cibles -> B2 (a) et seuil B3
            target_emb = exp.model.embed(target)
            conformal_threshold(exp.score(setup, target_emb, target_emb, maps=False)[0], cfg["alpha"])
            calibration = time.perf_counter() - t0
            align = exp.align[setup]
            align.fit_target(target_emb.reshape(-1, target_emb.shape[-1]).float())
            latencies = []
            for image in images:
                t0 = time.perf_counter()
                exp.model.score(exp.model.embed([image]), maps=True, transform=align, bank=exp.banks[setup])
                latencies.append((time.perf_counter() - t0) * 1000)
            align.reset_target()
            bank = exp.banks[setup]
            rows.append({"category": category, "setup": setup, "latence_p50_ms": np.median(latencies[3:]),
                         "latence_p95_ms": np.percentile(latencies[3:], 95), "calibration_s": calibration,
                         "banque_patchs": len(bank), "banque_mo": bank.numel() * 4 / 2 ** 20,
                         "construction_s": exp.bank_time[setup]})
            print(f"  {category:10} {setup:8} p50 {rows[-1]['latence_p50_ms']:.0f} ms  "
                  f"p95 {rows[-1]['latence_p95_ms']:.0f} ms  calibration {calibration:.1f} s", flush=True)
        del exp
        gc.collect()
    path = OUT / "cout.csv"
    save(rows, path)
    return path


COMMANDS = {"principal": principal, "graines": graines, "courbe_n": courbe_n, "ablations": ablations, "cout": cout}


def main():
    parser = argparse.ArgumentParser(description="Étape 6 : expériences complètes")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--quick", action="store_true", help="catégories pilotes seulement")
    args = parser.parse_args()
    cfg = load_config()
    split = load_split(cfg["split_file"])
    check_split(split)
    OUT.mkdir(parents=True, exist_ok=True)
    big = args.command == "principal" and not args.quick
    categories = cfg["all_categories"] if big else cfg["pilot_categories"]
    t0 = time.perf_counter()
    path = COMMANDS[args.command](cfg, split, categories)
    log_run(f"etape6_{args.command}", {"categories": ",".join(categories), "coreset": cfg["main_coreset"],
                                       "alpha": cfg["alpha"], "n_target": cfg["n_target"]},
            {"duree_min": (time.perf_counter() - t0) / 60}, [path])
    print(f"\nRésultats : {path}")


if __name__ == "__main__":
    main()
