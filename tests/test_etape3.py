"""Tests de l'étape 3 : métriques au seuil, F1 oracle, dérive des statistiques de canal."""
import numpy as np
import torch

from lightshift.metriques import channel_drift, f1_at, f1_oracle, false_positive_rate


def test_f1_and_false_alarms_at_threshold():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.95])
    assert false_positive_rate(labels, scores, 0.5) == 1 / 3        # une normale sur trois au-dessus du seuil
    assert f1_at(labels, scores, 0.5) == 0.8                       # tp = 2, fp = 1, fn = 0


def test_threshold_too_low_gives_only_false_alarms():
    labels = np.array([0, 0, 1])
    scores = np.array([5.0, 6.0, 7.0])
    assert false_positive_rate(labels, scores, 1.0) == 1.0          # cas typique d'un seuil devenu trop bas


def test_f1_oracle_is_at_least_f1_at_any_threshold():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(30), np.ones(30)].astype(int)
    scores = rng.normal(labels, 1.0)
    best = f1_oracle(labels, scores)
    assert all(best >= f1_at(labels, scores, t) - 1e-9 for t in np.linspace(-2, 3, 50))


def test_channel_drift_is_zero_without_shift_and_grows_with_it():
    means, stds = torch.rand(10, 4), torch.rand(10, 4) + 0.5
    assert channel_drift((means, stds), (means, stds)) == 0.0
    small = channel_drift((means, stds), (means + 0.1, stds))
    large = channel_drift((means, stds), (means + 1.0, stds * 2))
    assert 0 < small < large
