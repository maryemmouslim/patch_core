# Étape 1 : revue de littérature ciblée

**Rédigée le :** 2026-12-06
**Statut :** première version. Les références marquées ⚠ restent à vérifier dans le texte intégral.

Pour chaque référence : ce qu'elle apporte au projet, et en quoi notre travail s'en distingue.

---

## 1. Méthode de base

### PatchCore : Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022
[arXiv 2106.08265](https://arxiv.org/abs/2106.08265) ·
[article CVPR](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) ·
[supplément](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf)

- **Principe.**
  - Caractéristiques de niveau intermédiaire (layer2 et layer3 d'un WideResNet-50 pré-entraîné), agrégées
    localement.
  - Une banque mémoire de patchs normaux, réduite par un **coreset glouton**.
  - Le score d'un patch est la distance à son plus proche voisin dans la banque.
- **Performance.** L'article annonce jusqu'à 99,6 % d'AUROC image sur MVTec AD, dans sa meilleure
  configuration.
- **Pour le projet.**
  - C'est la méthode de référence (vanilla).
  - Les valeurs par catégorie du supplément (tableaux S1 à S4) serviront au GO/NO-GO 1. Ces valeurs varient
    selon la configuration : par exemple, screw vaut 96,4 dans une configuration et 97,1 dans une autre. Il
    faut donc choisir la configuration de référence avant la comparaison.
- **Limite exploitée.** PatchCore suppose que les données de test suivent la même distribution que la banque.
  Il ne prévoit aucune adaptation quand l'éclairage change.

---

## 2. Données et décalages de distribution

### MVTec AD : Bergmann et al. (CVPR 2019, IJCV 2021)
- Jeu de données principal : 15 catégories (objets et textures), avec des masques de défauts au pixel près.
- Définit la métrique **AU-PRO**, que nous utilisons pour la localisation.
- Licence **CC BY-NC-SA 4.0** : usage non commercial, pas de redistribution des images.

### MVTec AD 2 : Heckler-Kram et al., IJCV 2026
[arXiv 2503.21622](https://arxiv.org/abs/2503.21622) ·
[article IJCV](https://link.springer.com/article/10.1007/s11263-026-02743-0) ·
[page du jeu de données](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)

- Chaque scène est capturée sous **au moins quatre éclairages différents** : ce sont de vrais changements
  d'éclairage, et non des décalages simulés.
- Organisation des tests, d'après la page de téléchargement officielle :
  - `test_public` : images de tous les éclairages, avec les masques. Utilisable localement ;
  - `test_private` : éclairage habituel, sans masques ;
  - `test_private_mixed` : mêmes scènes sous des éclairages variés, sans masques.
- Les deux parties privées ne s'évaluent que via le **serveur public** (benchmark.mvtec.com).
- **Pour le projet** : c'est la validation externe de l'étape 7. Il faut vérifier le quota de soumissions
  avant de planifier. Il est possible de commencer par `test_public`.

### MVTec-C : Wang, Zhai, Cao et al., *Robustness Benchmark for Unsupervised Anomaly Detection Models*, JUSTC 2022 ⚠
[DOI 10.52396/justc-2022-0165](https://doi.org/10.52396/justc-2022-0165)

- Propose **MVTec-C**, une version de MVTec AD avec des corruptions courantes, pour mesurer la robustesse des
  modèles de détection d'anomalies.
- **Pour le projet** :
  - montre que la dégradation sous corruption est documentée ;
  - nos décalages se concentrent sur l'**éclairage**, avec une sévérité contrôlée, pour pouvoir analyser la
    cause de la dégradation (QR1).
- ⚠ La liste exacte des corruptions et les résultats sont à vérifier dans le texte intégral (non consulté).

---

## 3. Briques de correction

### B2 (a) : AdaBN, Li et al., *Revisiting Batch Normalization for Practical Domain Adaptation*, 2016
- Adapte un réseau à un nouveau domaine en remplaçant les statistiques de normalisation (moyenne et variance)
  par celles du domaine cible, **sans réentraînement**.
- **Pour le projet** : nous appliquons la même idée aux **caractéristiques de patchs** de PatchCore, avec
  seulement k images normales cibles (k de 1 à 50), et non à l'intérieur du réseau.

### B2 (b) : normalisation d'instance, Ulyanov et al., 2016
- Normalise chaque image par ses propres statistiques.
- **Pour le projet** : c'est la variante sans aucune donnée cible. Risque à évaluer : un défaut étendu peut
  modifier les statistiques de l'image et être en partie « effacé » par la normalisation.

### B2 (c) : Deep CORAL, Sun & Saenko, 2016
- Aligne les **covariances** (et non plus seulement les moyennes et variances) entre source et cible.
- **Pour le projet** : avec peu d'images cibles, la covariance en 1024 dimensions est mal estimée et il faut
  la régulariser. C'est un point d'analyse pour QR4.

### B3 : prédiction conforme
- **Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*.** Le quantile conforme
  ⌈(n+1)(1−α)⌉ / n donne une garantie **marginale** sous hypothèse d'échangeabilité.
- **Bates et al., *Testing for Outliers with Conformal p-values*.** Lien direct avec la détection
  d'anomalies : on contrôle le taux de fausses alarmes sur des données normales.
- **Pour le projet** :
  - la garantie FPR ≤ α ne tient que si les images de calibration et de test viennent du **même**
    éclairage ;
  - elle ne couvre ni un éclairage qui continue de dériver, ni le FPR image par image. Ces deux limites
    seront testées explicitement (sur données simulées, puis réelles).

---

## 4. Adaptation au décalage pour la détection d'anomalies (travaux concurrents)

Le sujet demande de comparer explicitement les travaux existants.

### RoDA : Liao et al., *Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift*, 2025
[arXiv 2503.14910](https://arxiv.org/abs/2503.14910)

- Méthode fondée sur une banque mémoire, comme PatchCore, qui adapte le modèle au domaine cible avec **peu de
  données cibles**.
- Formule l'adaptation comme un problème de **transport optimal**, avec une distance de Sinkhorn robuste.
- Ses auteurs reprochent aux méthodes d'alignement existantes d'ignorer les anomalies présentes dans les
  données cibles.
- Évaluée sur des benchmarks 2D et 3D avec des décalages simulés.
- **Différence avec notre projet** :
  - RoDA vise à restaurer le **classement** par un alignement appris (optimisation) ;
  - nous proposons un alignement de statistiques **sans optimisation** (B2), combiné à une **recalibration du
    seuil avec garantie** (B3) ;
  - nous mesurons séparément classement et calibration.
- **Rôle** : méthode de comparaison issue de la littérature (section 4.3 du sujet).

### *Test Time Training for Industrial Anomaly Segmentation*, 2024 ⚠
[arXiv 2404.03743](https://arxiv.org/abs/2404.03743)

- Adaptation au moment du test, applicable après n'importe quelle méthode qui produit un score d'anomalie : on
  génère des pseudo-étiquettes (pixels normaux et anormaux) pour affiner la segmentation.
- **Différence** : cette méthode vise la segmentation et entraîne un module au moment du test ; notre approche
  n'entraîne rien (B2, B3).

### Adaptation en test avec transport optimal, 2026 ⚠
[arXiv 2601.20333](https://arxiv.org/abs/2601.20333)

- Adaptation en test pour la segmentation d'anomalies, avec un module léger mis à jour en ligne.
- Selon le résumé, ses auteurs soulignent la **dépendance de PatchCore au seuil**, ce qui rejoint notre QR2.
- ⚠ Détails à vérifier dans le texte intégral.

---

## 5. Positionnement

| | PatchCore | RoDA | TTT 2024 | **Notre projet** |
|---|---|---|---|---|
| Réentraînement ou optimisation | non | oui (transport optimal) | oui (au test) | **non** |
| Données cibles nécessaires | — | peu | aucune (pseudo-étiquettes) | **0 à 50 images normales** |
| Corrige le classement | — | oui | oui | oui (B2) |
| Corrige le seuil, avec garantie | non | non | non | **oui (B3)** |
| Sépare classement et calibration | non | non | non | **oui** |

**Contribution visée.** Aucune brique n'est nouvelle : AdaBN, CORAL et la prédiction conforme existent depuis
longtemps. L'apport est :
1. une **analyse diagnostique** qui sépare la dérive de calibration de la perte de classement pour PatchCore
   sous changement d'éclairage ;
2. une méthode **légère et sans réentraînement**, B2 + B3, avec une évaluation de la garantie de couverture
   en pratique ;
3. une étude du **nombre d'images normales** nécessaires dans le nouvel éclairage ;
4. un protocole reproductible.

**Cibles de publication réalistes** : workshops de vision industrielle (type VAND), tracks de
reproductibilité, conférences industrielles.

---

## 6. Lectures restantes avant l'étape 2

- [ ] Supplément PatchCore : choisir la configuration de référence et relever ses valeurs pour 3 catégories.
- [ ] MVTec-C : liste exacte des corruptions et résultats de PatchCore.
- [ ] RoDA : protocole de décalage simulé et code disponible, pour reproduire leur comparaison.
- [ ] Règles et quota du serveur MVTec AD 2.
- [ ] Choisir le modèle de nature différente à comparer : EfficientAD ou Reverse Distillation.
