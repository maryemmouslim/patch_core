"""Tests de l'étape 2 : découpage sans fuite, générateur d'éclairages, briques de PatchCore, métriques."""
import numpy as np
import pytest
import torch
from PIL import Image

from lightshift.decalages import GEOMETRIC, PHOTOMETRIC, apply_shift, shift_mask
from lightshift.donnees import check_split, create_split
from lightshift.metriques import au_pro, conformal_threshold, image_auroc, pixel_auroc
from lightshift.patchcore import PatchCore, greedy_coreset


@pytest.fixture
def fake_mvtec(tmp_path):
    """Mini MVTec : 2 catégories, 12 images train/good, test avec normales et défauts."""
    for category in ["a", "b"]:
        for folder, n in [("train/good", 12), ("test/good", 3), ("test/crack", 2)]:
            (tmp_path / category / folder).mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (8, 8), (i, i, i)).save(tmp_path / category / folder / f"{i:03d}.png")
    return tmp_path


# ---------------------------------------------------------------- découpage
def test_split_has_three_disjoint_lots(fake_mvtec):
    df = create_split(fake_mvtec, calib_size=50, seed=0)
    check_split(df)
    a = df[df.category == "a"]
    assert (a.lot == "calib").sum() == 4            # au plus 1/3 de 12 images
    assert (a.lot == "bank").sum() == 8
    assert (a.lot == "test").sum() == 5
    assert set(a[a.lot == "test"].label) == {0, 1}


def test_split_is_reproducible(fake_mvtec):
    assert create_split(fake_mvtec, 50, seed=0).equals(create_split(fake_mvtec, 50, seed=0))


def test_check_split_detects_a_leak(fake_mvtec):
    df = create_split(fake_mvtec, 50, seed=0)
    leaked = df.copy()
    leaked.loc[leaked.index[0], "path"] = leaked[leaked.lot == "test"].path.iloc[0]
    with pytest.raises(AssertionError):
        check_split(leaked)


# ---------------------------------------------------------------- générateur d'éclairages
IMAGE = np.random.default_rng(0).uniform(0.2, 0.8, (32, 32, 3)).astype(np.float32)


@pytest.mark.parametrize("family", PHOTOMETRIC + GEOMETRIC)
def test_level_zero_is_identity_and_values_stay_valid(family):
    assert np.array_equal(apply_shift(IMAGE, family, 0), IMAGE)
    out = apply_shift(IMAGE, family, 5)
    assert out.shape == IMAGE.shape and 0 <= out.min() and out.max() <= 1


@pytest.mark.parametrize("family", ["gamma", "brightness"])
def test_stronger_level_is_darker(family):
    means = [apply_shift(IMAGE, family, level).mean() for level in range(6)]
    assert all(a > b for a, b in zip(means, means[1:]))


def test_shift_is_deterministic():
    assert np.array_equal(apply_shift(IMAGE, "shading", 3, seed=1), apply_shift(IMAGE, "shading", 3, seed=1))


def test_only_perspective_moves_the_mask():
    mask = np.zeros((32, 32), np.uint8)
    mask[4:10, 4:10] = 1
    assert np.array_equal(shift_mask(mask, "gamma", 5), mask)
    assert not np.array_equal(shift_mask(mask, "perspective", 5), mask)


# ---------------------------------------------------------------- PatchCore
def test_coreset_picks_one_point_per_cluster():
    gen = torch.Generator().manual_seed(0)
    clusters = torch.cat([torch.randn(200, 8, generator=gen) * 0.01 + c for c in (0, 10, 20)])
    idx = greedy_coreset(clusters, 3)
    assert {int(i) // 200 for i in idx} == {0, 1, 2}


def test_score_is_zero_on_bank_patches_and_high_elsewhere():
    model = PatchCore.__new__(PatchCore)              # sans charger le réseau
    model.bank, model.grid, model.neighbors, model.sigma, model.out_size = torch.randn(50, 8), (2, 2), 3, 0, 8
    emb = torch.stack([model.bank[:4], model.bank[:4] + 5])
    scores, maps = model.score(emb)
    assert scores[0] == pytest.approx(0, abs=1e-3) and scores[1] > 1
    assert maps.shape == (2, 8, 8)


# ---------------------------------------------------------------- métriques
def test_metrics_on_perfect_predictions():
    assert image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    masks = np.zeros((2, 16, 16), np.uint8)
    masks[0, 2:6, 2:6] = 1
    masks[1, 10:12, 3:9] = 1
    maps = masks + 0.01 * np.random.default_rng(0).random(masks.shape)
    assert pixel_auroc(masks, maps) == 1.0
    assert au_pro(masks, maps) > 0.99


def test_conformal_threshold_rank_and_small_n():
    assert conformal_threshold(np.arange(1, 20), 0.1) == 18     # n = 19 : rang ceil(20 x 0,9) = 18
    assert conformal_threshold(np.arange(9), 0.1) == 8          # n = 9 : cas limite d'arrondi
    assert conformal_threshold(np.arange(8), 0.1) == float("inf")
