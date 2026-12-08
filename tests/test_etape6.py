"""Tests des étapes 6 et 7 : montages, métrique AP, statistiques."""
import numpy as np
import pandas as pd
import pytest

from etape6.analyse import bootstrap, paired
from lightshift.evaluation import method_names, parse_setup
from lightshift.metriques import average_precision


def test_setups_are_parsed_into_bricks():
    assert parse_setup("vanilla") == (False, "none")
    assert parse_setup("b1+b2b") == (True, "instance")
    assert parse_setup("b2a") == (False, "adabn")
    with pytest.raises(ValueError):
        parse_setup("b9")


def test_each_setup_gives_a_source_and_a_b3_method():
    assert method_names("vanilla") == ("vanilla", "b3")
    assert method_names("b2b") == ("b2b", "b2b+b3")


def test_average_precision_is_one_for_perfect_scores():
    assert average_precision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_bootstrap_interval_contains_the_mean():
    df = pd.DataFrame({"category": list("abcdef"), "m": [0.9, 0.92, 0.95, 0.97, 0.99, 1.0]})
    mean, lo, hi = bootstrap(df, "m", 1000, np.random.default_rng(0))
    assert lo <= mean <= hi


def test_paired_test_detects_a_consistent_improvement():
    rows = [{"category": c, "family": "gamma", "level": l, "method": m, "auc": base + (0.05 if m == "new" else 0)}
            for c in "abcdefgh" for l in (1, 3, 5) for m, base in [("old", 0.8), ("new", 0.8)]]
    rows = [{**r, "auc": r["auc"] + 0.01 * hash((r["category"], r["level"])) % 3 / 100} for r in rows]
    result = paired(pd.DataFrame(rows), "new", "old", "auc", "greater")
    assert result["significatif_5pc"] and result["a_meilleur_dans"] == "24/24"
