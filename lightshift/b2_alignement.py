"""B2 : alignement des statistiques de caractéristiques.

Idée : un changement d'éclairage décale les caractéristiques du WideResNet (moyenne, écart-type, covariance).
On les « recentre » pour qu'elles ressemblent de nouveau à celles de l'éclairage d'origine (la source),
sans réentraîner aucun modèle. Trois variantes :

  (a) "adabn"    : moyenne et écart-type par canal estimés sur n images normales du nouvel éclairage ;
  (b) "instance" : chaque image est normalisée par ses propres statistiques, sans aucune image cible.
                   La banque est construite dans le même espace normalisé ;
  (c) "coral"    : comme (a), mais avec la covariance complète (blanchiment puis recoloration).
  "none"         : aucune correction (PatchCore vanilla).

Sans images cibles (n = 0), "adabn" et "coral" ne changent rien.
"""
import torch

MODES = ("none", "adabn", "instance", "coral")


class Alignment:
    def __init__(self, mode: str = "none", shrinkage: float = 0.1):
        if mode not in MODES:
            raise ValueError(f"Alignement inconnu : {mode}")
        self.mode, self.shrinkage, self.fitted = mode, shrinkage, False

    def fit_source(self, features: torch.Tensor) -> "Alignment":
        """features : (N, D) patchs sous l'éclairage d'origine."""
        f = features.double()
        self.mu_s, self.sd_s = f.mean(0), f.std(0).clamp_min(1e-6)
        if self.mode == "coral":
            self.cov_s_half = _matrix_power(_covariance(f, self.shrinkage), 0.5)
        return self

    def fit_target(self, features: torch.Tensor) -> "Alignment":
        """features : (N, D) patchs des n images normales du nouvel éclairage."""
        if self.mode in ("none", "instance"):
            return self
        f = features.double()
        self.mu_t, self.sd_t = f.mean(0), f.std(0).clamp_min(1e-6)
        if self.mode == "coral":
            self.coral = (_matrix_power(_covariance(f, self.shrinkage), -0.5) @ self.cov_s_half).float()
        self.fitted = True
        return self

    def reset_target(self) -> None:
        self.fitted = False

    def __call__(self, emb: torch.Tensor) -> torch.Tensor:
        """emb : (B, P, D) patchs d'un lot d'images -> patchs corrigés, même forme."""
        if self.mode == "instance":
            mu, sd = emb.mean(1, keepdim=True), emb.std(1, keepdim=True).clamp_min(1e-6)
            return (emb - mu) / sd * self.sd_s.float() + self.mu_s.float()
        if self.mode == "none" or not self.fitted:
            return emb
        if self.mode == "adabn":
            return (emb - self.mu_t.float()) / self.sd_t.float() * self.sd_s.float() + self.mu_s.float()
        return (emb - self.mu_t.float()) @ self.coral + self.mu_s.float()


def _covariance(f: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """Covariance régularisée : avec peu d'images, la covariance en 1024 dimensions est mal estimée."""
    centered = f - f.mean(0)
    cov = centered.T @ centered / max(len(f) - 1, 1)
    target = torch.eye(len(cov), dtype=cov.dtype) * cov.diagonal().mean()
    return (1 - shrinkage) * cov + shrinkage * target


def _matrix_power(matrix: torch.Tensor, power: float) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    return vectors @ torch.diag(values.clamp_min(1e-8) ** power) @ vectors.T
