"""B1 : banque invariante.

Idée : la banque de PatchCore ne contient que des pièces normales vues sous UN éclairage. On y ajoute les mêmes
pièces sous des éclairages artificiels variés, pour qu'une pièce normale mal éclairée trouve quand même un voisin
proche dans la banque.

Pour ne pas « voir l'examen » : les niveaux sont tirés au hasard sur un intervalle continu (le test utilise des
niveaux entiers fixes) et l'ombre a une direction aléatoire (le test utilise une direction fixe). Le contrôle
« famille exclue » (etape5 --leave-one-out) mesure en plus l'effet sur un type d'éclairage jamais ajouté.
"""
import numpy as np

from .decalages import PHOTOMETRIC, apply_shift


def augment(images: list, families=PHOTOMETRIC, copies: int = 1, level_range=(0.5, 5.0), seed: int = 1) -> list:
    """copies x len(images) images : chacune reçoit une famille et un niveau tirés au hasard."""
    unknown = set(families) - set(PHOTOMETRIC)
    if unknown:
        raise ValueError(f"B1 n'utilise que des changements d'éclairage, pas : {unknown}")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(copies):
        for image in images:
            family, level = rng.choice(list(families)), rng.uniform(*level_range)
            out.append(apply_shift(image, str(family), level, seed=int(rng.integers(1 << 30))))
    return out
