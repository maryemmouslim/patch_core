"""Tests de l'étape 4 : B2 (alignement) et B3 (seuil conforme) sur données simulées."""
import numpy as np
import pytest
import torch

from lightshift.b2_alignement import Alignment
from lightshift.metriques import conformal_threshold

torch.manual_seed(0)
SOURCE = torch.randn(5000, 6) * torch.tensor([1.0, 2, 0.5, 3, 1, 1]) + torch.arange(6.0)
SHIFTED = SOURCE * 1.8 - 2.5                     # « changement d'éclairage » simulé : échelle + décalage


def test_adabn_restores_source_mean_and_std():
    align = Alignment("adabn").fit_source(SOURCE).fit_target(SHIFTED)
    out = align(SHIFTED[None])[0]
    assert torch.allclose(out.mean(0), SOURCE.mean(0), atol=1e-3)
    assert torch.allclose(out.std(0), SOURCE.std(0), atol=1e-3)


def test_coral_restores_source_covariance():
    mixing = torch.tensor([[1.0, 0.5, 0, 0, 0, 0], [0, 1, 0.3, 0, 0, 0], [0, 0, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0.8, 0], [0, 0, 0, 0, 1, 0], [0.4, 0, 0, 0, 0, 1]])
    target = SHIFTED @ mixing                    # le décalage mélange aussi les canaux
    align = Alignment("coral", shrinkage=0.0).fit_source(SOURCE).fit_target(target)
    out = align(target[None])[0]
    assert torch.allclose(torch.cov(out.T), torch.cov(SOURCE.T), atol=0.05)


@pytest.mark.parametrize("mode", ["adabn", "coral"])
def test_without_target_images_nothing_changes(mode):
    align = Alignment(mode).fit_source(SOURCE)
    assert torch.equal(align(SHIFTED[None]), SHIFTED[None])


def test_instance_normalisation_erases_a_global_shift():
    align = Alignment("instance").fit_source(SOURCE)
    image = SOURCE[:784][None]                   # une image = 784 patchs
    assert torch.allclose(align(image), align(image * 1.8 - 2.5), atol=1e-4)


@pytest.mark.parametrize("n", [9, 20, 50])
def test_conformal_threshold_keeps_false_alarms_below_alpha(n):
    rng, alpha = np.random.default_rng(0), 0.1
    fprs = [np.mean(rng.normal(size=200) > conformal_threshold(rng.normal(size=n), alpha)) for _ in range(2000)]
    assert np.mean(fprs) <= alpha + 0.01         # garantie : en moyenne, au plus alpha de fausses alarmes


def test_guarantee_breaks_when_lighting_changes_after_calibration():
    rng, alpha = np.random.default_rng(0), 0.1
    threshold = conformal_threshold(rng.normal(size=50), alpha)
    assert np.mean(rng.normal(loc=1.5, size=2000) > threshold) > 3 * alpha     # d'où le recalcul de B3


def test_too_few_target_images_gives_no_threshold():
    assert conformal_threshold(np.arange(5.0), 0.1) == float("inf")           # n < 9 avec alpha = 0,1
