"""Métriques : AUROC image, AUROC pixel, AU-PRO, et seuil conforme pour contrôler le taux de fausses alarmes."""
import math

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def image_auroc(labels, scores) -> float:
    return float(roc_auc_score(labels, scores))


def average_precision(labels, scores) -> float:
    return float(average_precision_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    if masks.max() == 0:
        return float("nan")
    return float(roc_auc_score(masks.ravel(), maps.ravel()))


def au_pro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, steps: int = 100) -> float:
    """Aire sous la courbe PRO (recouvrement moyen de chaque région de défaut) jusqu'à fpr_limit, dans [0, 1]."""
    regions = np.zeros(masks.shape, np.int32)
    count = 0
    for i, mask in enumerate(masks):
        lab, k = connected_components(mask)
        regions[i] = np.where(lab > 0, lab + count, 0)
        count += k
    if count == 0:
        return float("nan")
    sizes = np.bincount(regions.ravel(), minlength=count + 1)[1:]
    normal = masks == 0
    thresholds = np.quantile(maps[normal], 1 - np.linspace(0, fpr_limit, steps))
    fprs, pros = [], []
    for t in thresholds:
        pred = maps > t
        fprs.append(pred[normal].mean())
        pros.append((np.bincount(regions[pred], minlength=count + 1)[1:] / sizes).mean())
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= fpr_limit
    return float(np.trapezoid(pros[keep], fprs[keep]) / fpr_limit)


def conformal_threshold(normal_scores, alpha: float) -> float:
    """Le ceil((n+1)(1-alpha))-ième plus petit score parmi n scores normaux. Garantit FPR <= alpha si les images
    de calibration et de test sont échangeables. +inf si n est trop petit (n < ceil(1/alpha) - 1)."""
    scores = np.sort(np.asarray(normal_scores, dtype=float))
    rank = math.ceil((len(scores) + 1) * (1 - alpha) - 1e-9)
    return float("inf") if len(scores) == 0 or rank > len(scores) else float(scores[rank - 1])


def false_positive_rate(labels, scores, threshold: float) -> float:
    normal = np.asarray(scores)[np.asarray(labels) == 0]
    return float(np.mean(normal > threshold))


def f1_at(labels, scores, threshold: float) -> float:
    """F1 quand on déclare « défaut » toute image dont le score dépasse le seuil."""
    labels, pred = np.asarray(labels).astype(bool), np.asarray(scores) > threshold
    tp, fp, fn = np.sum(pred & labels), np.sum(pred & ~labels), np.sum(~pred & labels)
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def f1_oracle(labels, scores) -> float:
    """Meilleur F1 possible en choisissant le seuil sur le test lui-même : référence seulement, jamais une méthode."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(np.max(2 * precision * recall / np.maximum(precision + recall, 1e-12)))


def channel_drift(reference, shifted) -> float:
    """Dérive des statistiques de canal d'une couche entre deux ensembles d'images normales :
    moyenne sur les canaux de |Δmoyenne| / écart-type + |log(rapport des écarts-types)|.
    Chaque argument : (moyennes (N, C), écarts-types (N, C)), une ligne par image. 0 = aucune dérive."""
    mu_r, sd_r = reference[0].mean(0), reference[1].mean(0).clamp_min(1e-6)
    mu_s, sd_s = shifted[0].mean(0), shifted[1].mean(0).clamp_min(1e-6)
    return float(((mu_s - mu_r).abs() / sd_r).mean() + (sd_s / sd_r).log().abs().mean())
