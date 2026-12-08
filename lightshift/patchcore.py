"""PatchCore (Roth et al., CVPR 2022).

1. Extraction : WideResNet-50 pré-entraîné et gelé, couches layer2 + layer3, moyenne locale 3x3,
   un vecteur de 1024 valeurs par patch (28 x 28 = 784 patchs par image).
2. Banque mémoire : patchs des images normales, réduits par un coreset glouton (10 %).
3. Score : distance de chaque patch au plus proche patch de la banque. Score image = maximum (repondéré),
   carte de chaleur = distances agrandies à la taille de l'image puis lissées.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from .donnees import to_tensor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FeatureExtractor(torch.nn.Module):
    def __init__(self, layers=("layer2", "layer3"), embed_dim: int = 1024):
        super().__init__()
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.layers, self.embed_dim = tuple(layers), embed_dim
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor):
        """Renvoie les patchs (B, H*W, D), la grille (H, W) et les statistiques de canal brutes par couche
        {couche: (moyennes (B, C), écarts-types (B, C))}, utiles pour mesurer la dérive à l'étape 3."""
        layer2 = self.layer2(self.stem(x))
        maps = {"layer2": layer2, "layer3": self.layer3(layer2)}
        stats = {name: (m.mean(dim=(2, 3)), m.std(dim=(2, 3))) for name, m in maps.items()}
        chosen = [F.avg_pool2d(maps[name], 3, stride=1, padding=1) for name in self.layers]
        grid = max((m.shape[-2:] for m in chosen), key=lambda s: s[0])
        per_layer = []
        for m in chosen:
            m = F.interpolate(m, size=grid, mode="bilinear", align_corners=False)
            per_layer.append(F.adaptive_avg_pool1d(m.permute(0, 2, 3, 1).reshape(-1, 1, m.shape[1]), self.embed_dim))
        emb = torch.cat(per_layer, dim=1).reshape(per_layer[0].shape[0], 1, -1)
        emb = F.adaptive_avg_pool1d(emb, self.embed_dim).reshape(x.shape[0], -1, self.embed_dim)
        return emb, tuple(grid), stats


def greedy_coreset(features: torch.Tensor, n_select: int, seed: int = 0, proj_dim: int = 128) -> torch.Tensor:
    """Choisit n_select patchs les plus éloignés les uns des autres (k-center glouton sur une projection aléatoire)."""
    n = len(features)
    if n_select >= n:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=gen)
    z = torch.cat([chunk.float() @ proj for chunk in features.split(65536)])
    sq = (z * z).sum(1)
    selected = [int(torch.randint(n, (1,), generator=gen))]
    dist = sq - 2 * z @ z[selected[0]] + sq[selected[0]]
    for _ in range(n_select - 1):
        i = int(torch.argmax(dist))
        selected.append(i)
        dist = torch.minimum(dist, sq - 2 * z @ z[i] + sq[i])
    return torch.tensor(selected)


class PatchCore:
    def __init__(self, layers=("layer2", "layer3"), embed_dim=1024, coreset=0.10, neighbors=9, sigma=4,
                 seed=0, batch_size=8, out_size=224):
        self.extractor = FeatureExtractor(layers, embed_dim).to(DEVICE)
        self.out_size = out_size                           # taille des cartes de chaleur = taille de l'image
        self.coreset, self.neighbors, self.sigma = coreset, neighbors, sigma
        self.seed, self.batch_size = seed, batch_size
        self.bank, self.grid = None, None

    def embed(self, images: list, with_stats: bool = False):
        """Patchs de chaque image, stockés en float16 pour économiser la mémoire : (N, P, D).
        Avec with_stats=True, renvoie aussi les statistiques de canal brutes par couche (pour la dérive, QR1)."""
        embs, means, stds = [], {}, {}
        for i in range(0, len(images), self.batch_size):
            emb, self.grid, stats = self.extractor(to_tensor(images[i:i + self.batch_size]).to(DEVICE))
            embs.append(emb.half().cpu())
            for layer, (m, s) in stats.items():
                means.setdefault(layer, []).append(m.cpu())
                stds.setdefault(layer, []).append(s.cpu())
        emb = torch.cat(embs)
        if not with_stats:
            return emb
        return emb, {layer: (torch.cat(means[layer]), torch.cat(stds[layer])) for layer in means}

    def fit(self, images: list, source_sample: int = 20000) -> "PatchCore":
        """Construit la banque. Garde aussi un échantillon de patchs bruts (self.source_sample) :
        ce sont les statistiques « source » dont B2 a besoin."""
        features = self.embed(images)
        flat = features.reshape(-1, features.shape[-1])
        g = torch.Generator().manual_seed(self.seed)
        self.source_sample = flat[torch.randperm(len(flat), generator=g)[:source_sample]].float()
        self.bank = self.build_bank(features)
        return self

    def build_bank(self, features: torch.Tensor, transform=None, n_select: int = None) -> torch.Tensor:
        """Banque (coreset) à partir des patchs (N, P, D), éventuellement corrigés (B2 b : normalisation d'instance).
        Attention : avec transform, features est modifié sur place.
        n_select : taille imposée de la banque (B1 : même taille que la banque vanilla, pour une comparaison juste)."""
        if transform is not None:          # corrigé sur place, par blocs : pas de seconde copie en mémoire
            for i in range(0, len(features), 16):
                features[i:i + 16] = transform(features[i:i + 16].float()).half()
        features = features.reshape(-1, features.shape[-1])
        n_select = n_select or int(self.coreset * len(features))
        return features[greedy_coreset(features, n_select, self.seed)].float()

    @torch.inference_mode()
    def score(self, emb: torch.Tensor, maps: bool = True, transform=None, bank: torch.Tensor = None):
        """Scores image (N,) et cartes de chaleur (N, 224, 224) à partir des patchs (N, P, D).
        transform : correction B2 appliquée aux patchs avant la comparaison ; bank : autre banque que self.bank."""
        bank = self.bank if bank is None else bank
        scores, heat = [], []
        for e in emb:
            e = e.float()
            if transform is not None:
                e = transform(e[None])[0]
            nn_dist, nn_idx = torch.cdist(e, bank).min(dim=1)
            i = int(nn_dist.argmax())
            score = nn_dist[i]
            if self.neighbors > 1:                       # repondération du score (équation 7 de l'article)
                anchor = bank[nn_idx[i]][None]
                support = torch.cdist(anchor, bank)[0].topk(self.neighbors, largest=False).indices
                weights = torch.softmax(torch.cdist(e[i][None], bank[support])[0], dim=0)
                score = (1 - weights[0]) * score
            scores.append(float(score))
            if maps:
                heat.append(nn_dist.reshape(self.grid))
        if not maps:
            return np.array(scores), None
        up = F.interpolate(torch.stack(heat)[:, None], size=(self.out_size,) * 2, mode="bilinear", align_corners=False)
        return np.array(scores), np.stack([gaussian_filter(m, self.sigma) for m in up[:, 0].numpy()])

    def predict(self, images: list, maps: bool = True):
        return self.score(self.embed(images), maps)
