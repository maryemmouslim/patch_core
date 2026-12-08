"""Modèle de nature différente pour situer la robustesse : Reverse Distillation (Deng & Li, CVPR 2022).

Principe : un « professeur » pré-entraîné et gelé (ResNet) encode l'image ; un goulot compresse ses
caractéristiques ; un « élève » (décodeur) doit reconstruire les caractéristiques du professeur à partir de ce
goulot. Entraîné seulement sur des images normales, l'élève reconstruit mal les zones anormales : l'anomalie est
l'écart (1 - similarité cosinus) entre professeur et élève, à trois échelles.

Contrairement à PatchCore, c'est un modèle ENTRAÎNÉ, sans banque mémoire.
Version RÉDUITE pour CPU : professeur ResNet-18 (l'article : WideResNet-50), peu d'époques. Ses chiffres ne sont
donc pas ceux de l'article ; il sert seulement de point de comparaison sous changement d'éclairage.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .donnees import to_tensor


def _block(c_in, c_out, stride=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def _up(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 2, 2, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         _block(c_out, c_out))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.eval().requires_grad_(False)

    def forward(self, x):
        f1 = self.layer1(self.stem(x))            # 64 x 56 x 56
        f2 = self.layer2(f1)                      # 128 x 28 x 28
        return [f1, f2, self.layer3(f2)]          # 256 x 14 x 14


class Student(nn.Module):
    """Goulot « one-class » (fusion multi-échelle) puis décodeur qui remonte les échelles."""
    def __init__(self):
        super().__init__()
        self.down1 = nn.Sequential(_block(64, 128, 2), _block(128, 256, 2))
        self.down2 = _block(128, 256, 2)
        self.bottleneck = nn.Sequential(_block(768, 512, 2), _block(512, 512))
        self.up3, self.up2, self.up1 = _up(512, 256), _up(256, 128), _up(128, 64)

    def forward(self, feats):
        f1, f2, f3 = feats
        z = self.bottleneck(torch.cat([self.down1(f1), self.down2(f2), f3], 1))
        s3 = self.up3(z)
        s2 = self.up2(s3)
        return [self.up1(s2), s2, s3]


def _distance(teacher_feats, student_feats, size):
    """Carte d'anomalie : somme sur les échelles de (1 - cosinus), agrandie à la taille de l'image."""
    maps = [F.interpolate((1 - F.cosine_similarity(t, s, dim=1))[:, None], size=size, mode="bilinear",
                          align_corners=False) for t, s in zip(teacher_feats, student_feats)]
    return torch.stack(maps).sum(0)[:, 0]


class ReverseDistillation:
    def __init__(self, epochs=30, batch_size=16, lr=0.005, sigma=4, out_size=224, seed=0):
        torch.manual_seed(seed)
        self.teacher, self.student = Teacher(), Student()
        self.epochs, self.batch_size, self.lr, self.sigma, self.out_size = epochs, batch_size, lr, sigma, out_size

    def fit(self, images: list, verbose=True) -> "ReverseDistillation":
        x = to_tensor(images)
        opt = torch.optim.Adam(self.student.parameters(), lr=self.lr, betas=(0.5, 0.999))
        gen = torch.Generator().manual_seed(0)
        self.student.train()
        for epoch in range(self.epochs):
            total = 0.0
            for idx in torch.randperm(len(x), generator=gen).split(self.batch_size):
                with torch.no_grad():
                    t = self.teacher(x[idx])
                s = self.student(t)
                loss = sum((1 - F.cosine_similarity(a.flatten(2), b.flatten(2), dim=1)).mean() for a, b in zip(t, s))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            if verbose and (epoch % 10 == 9 or epoch == 0):
                print(f"    RD époque {epoch + 1}/{self.epochs} : perte {total / len(x):.4f}", flush=True)
        self.student.eval()
        return self

    @torch.inference_mode()
    def predict(self, images: list, maps=True, batch_size=16):
        scores, heat = [], []
        for i in range(0, len(images), batch_size):
            t = self.teacher(to_tensor(images[i:i + batch_size]))
            d = _distance(t, self.student(t), (self.out_size,) * 2).numpy()
            d = np.stack([gaussian_filter(m, self.sigma) for m in d])
            scores.append(d.reshape(len(d), -1).max(1))
            if maps:
                heat.append(d)
        return np.concatenate(scores), (np.concatenate(heat) if maps else None)
