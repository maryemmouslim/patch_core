"""Tests de l'étape 5 : génération des copies ré-éclairées de B1."""
import numpy as np
import pytest

from lightshift.b1_banque import augment

IMAGES = [np.random.default_rng(i).random((32, 32, 3), dtype=np.float32) for i in range(4)]


def test_one_relit_copy_per_image_and_per_copy():
    out = augment(IMAGES, copies=2)
    assert len(out) == 8
    assert all(not np.allclose(a, b) for a, b in zip(out, IMAGES * 2))       # chaque copie est bien modifiée


def test_same_seed_same_copies():
    assert all(np.array_equal(a, b) for a, b in zip(augment(IMAGES, seed=3), augment(IMAGES, seed=3)))


def test_only_lighting_changes_are_allowed():
    with pytest.raises(ValueError):
        augment(IMAGES, families=["gamma", "perspective"])                 # la géométrie est hors sujet (QR6)


def test_copies_stay_valid_images():
    out = augment(IMAGES, copies=3)
    assert all(im.min() >= 0 and im.max() <= 1 and im.shape == (32, 32, 3) for im in out)
