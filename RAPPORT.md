# LightShift-PatchCore : rapport de projet

Ce projet porte sur la détection d'anomalies industrielles quand l'éclairage change. La méthode combine un
alignement des statistiques des caractéristiques et un nouveau calcul du seuil par prédiction conforme.

Ce rapport reprend le sujet point par point. Pour chaque demande, il dit ce qui a été fait, avec quels
résultats, et ce qui n'a pas été fait. Tous les chiffres viennent des fichiers `etape*/resultats/`. Le guide
[REPRODUIRE.md](REPRODUIRE.md) permet de tous les recalculer.

---

## 0. Résumé en une page

**Le problème.** PatchCore apprend un seuil sous l'éclairage d'origine. Quand l'éclairage change, tous les
scores montent, y compris ceux des pièces saines, et le seuil d'origine déclare défectueuses la plupart des
pièces normales.

Sur les niveaux de test et les 15 catégories de MVTec AD, PatchCore donne en moyenne **63 % de fausses
alarmes**, pour 10 % visés. Pourtant, son AUROC reste de **0,937**.

**Le diagnostic (QR2).** La dégradation est d'abord un problème de **calibration**, pas de classement. Aux
sévérités faibles, l'AUROC baisse de moins de 0,015, alors que les fausses alarmes au seuil d'origine vont de
35 % à 99 %.

**La méthode proposée : PatchCore + B2 (normalisation d'instance) + B3 (seuil conforme).** On peut y ajouter
B1 (une banque construite avec des copies ré-éclairées). Aucun réseau n'est réentraîné.

| Méthode (niveaux de test 1, 3, 5 ; 15 catégories) | AUROC image [IC 95 %] | Fausses alarmes [IC 95 %] (but : 10 %) | AUROC sous l'éclairage d'origine |
|---|---|---|---|
| PatchCore vanilla | 0,937 [0,911 ; 0,961] | 63,4 % [54,9 ; 72,1] | 0,988 |
| + B3 | 0,937 | 15,1 % [8,4 ; 22,6] | 0,988 |
| + B2 + B3 (méthode proposée) | 0,956 [0,940 ; 0,973] | 12,2 % [8,2 ; 16,4] | 0,984 |
| + B1 + B2 + B3 | **0,973** [0,958 ; 0,986] | **10,6 %** [7,0 ; 14,4] | 0,981 |

**Les verdicts**

| Question | Verdict |
|---|---|
| QR1 | rejetée : la dérive des statistiques de canal n'explique qu'en partie la perte d'AUROC (ρ ≈ 0,4 à 0,5) |
| QR2 | soutenue |
| QR3 | soutenue pour B3, B1 et B2-AdaBN ; **rejetée pour la variante B2 choisie (instance)** sur le test (p = 0,09) |
| QR4 | soutenue en partie : il faut au moins 20 images, 5 ne suffisent pas |
| QR5 | rejetée de peu : B2b ajoute +7,3 % au p95 pour un critère de 5 % (environ 8 ms par image, mesure bruitée) ; B1 double le temps de construction de la banque |
| QR6 | soutenue : la méthode ne rattrape rien sous flou ou perspective |

**Les points de contrôle**

| Point de contrôle | Décision |
|---|---|
| GO/NO-GO 1 | GO |
| GO/NO-GO 2 | GO |
| GO/NO-GO 3 | à faire par une équipe paire |

**Ce qui n'a pas été fait :**
- la validation sur MVTec AD 2 (données et serveur d'évaluation non disponibles) ;
- la brique optionnelle B4 ;
- la réimplémentation d'une méthode d'adaptation récente de la littérature ;
- les anomalies logiques (absentes de MVTec AD).

---

## 1. Conditions de travail et choix imposés par la machine

- **Matériel** : PC portable Windows, 15 Go de RAM, **aucun GPU**. Tous les calculs tournent sur CPU, soit environ
  40 heures de calcul au total.
- **Réseau** : WideResNet-50-2 pré-entraîné sur ImageNet et gelé. On utilise les couches layer2 et layer3, en
  1024 dimensions, avec 28 × 28 = 784 patchs par image de 224 × 224. Le score est un kNN repondéré sur
  9 voisins, et les cartes de chaleur sont lissées par un filtre gaussien (σ = 4).
- **Coreset** : 10 % pour la reproduction (étape 2) et les choix (étapes 4 et 5). **1 %** pour les expériences
  finales (étapes 6 et 7), pour tenir le temps de calcul sur CPU. L'ablation sur la taille du coreset
  (section 7) mesure l'effet de ce choix.
- **Reverse Distillation** : version réduite (encodeur ResNet-18, 30 époques), comme le sujet l'autorise sans
  GPU (« ResNet-18 et résolution réduite »).

---

## 2. Semaines 1–2 : lecture, revue de littérature, hypothèses (étape 1)

**Demandé :**
- une revue ciblée ;
- des hypothèses formulées et horodatées **avant** les expériences, consignées dans le dépôt.

**Fait :**
- [etape1/revue_litterature.md](etape1/revue_litterature.md) : PatchCore, MVTec AD et MVTec AD 2, MVTec-C, AdaBN,
  Deep CORAL, normalisation d'instance, prédiction conforme (Angelopoulos et Bates ; Bates et al.) et adaptation
  en test pour la détection d'anomalies (dont RoDA, arXiv 2503.14910).
- [etape1/hypotheses.md](etape1/hypotheses.md) : QR1 à QR6, chacune avec un **critère de rejet chiffré** fixé à
  l'avance. Ce fichier a été versionné avant les expériences.

**À faire par l'équipe :** faire valider les hypothèses et le plan par l'encadrant ; vérifier les références
bibliographiques exactes.

---

## 3. Semaines 3–4 : données, décalages, reproduction de PatchCore (étape 2)

### 3.1 Données et découpage

- **MVTec AD**, 15 catégories. Les données ne sont pas versionnées, à cause de la licence CC BY-NC-SA 4.0.
- Le découpage est fixé une fois pour toutes dans [etape2/split.csv](etape2/split.csv), avec la graine 0 :

  | Lot | Contenu | Rôle |
  |---|---|---|
  | `bank` | train/good moins le lot calib | construire la banque mémoire |
  | `calib` | 50 images de train/good | seuil source ; source des images cibles de B2 et B3 |
  | `test` | le dossier `test/` officiel | jamais utilisé pour un réglage |

- **Contrôle anti-fuite** : la fonction `check_split` vérifie que les trois lots sont disjoints, et un test
  automatique vérifie qu'elle détecte bien une fuite. Les images cibles de B2 et B3 sont **toujours tirées du lot
  calib**, puis décalées : elles ne viennent jamais du test.

### 3.2 Générateur de décalages ([lightshift/decalages.py](lightshift/decalages.py))

- **Photométriques**, comme demandé : gamma, luminosité, contraste, température de couleur et ombrage
  directionnel, avec **5 niveaux de sévérité**. Le niveau 0 correspond à l'image d'origine.
- **Géométriques**, pour QR6 : flou et perspective. Pour la perspective, le masque de défaut est déformé avec
  l'image.
- Les décalages sont déterministes, avec une graine fixée.
- Les niveaux sont séparés : **2 et 4 servent à la validation** (aux choix), et **1, 3 et 5 au test** (aux
  résultats finaux).

### 3.3 GO/NO-GO 1 : PatchCore reproduit à ± 1 point près

Protocole de l'article (tout train/good dans la banque, coreset de 10 %) :

| Catégorie | AUROC image (nous) | Valeur publiée* | Écart | AUROC pixel | AU-PRO |
|---|---|---|---|---|---|
| bottle | 100,0 | 100,0 | 0,0 | 98,6 | 93,2 |
| carpet | 98,3 | 98,7 | −0,4 | 99,0 | 93,0 |
| screw | 97,5 | 97,0 | +0,5 | 99,3 | 95,3 |

\* Ces valeurs publiées sont à revérifier dans le tableau détaillé de l'article PatchCore (WRN-50, même taille
de coreset).

**Décision : GO.** Les trois catégories sont à moins d'un point. L'écart de screw sera à confirmer avec la valeur
exacte du tableau publié.

**Observation importante, même sans changement d'éclairage.** Avec le protocole du projet, le seuil source est
calculé sur le lot calib, qui vient de train/good. Il donne pourtant beaucoup de fausses alarmes sur les images
normales du test :

| Catégorie | Fausses alarmes |
|---|---|
| bottle | 5 % |
| screw | 17 % |
| carpet | 46 % |

Sur les 15 catégories (étape 7), leather atteint 78 %, carpet 50 %, wood 42 % et zipper 31 %. Les images
normales de train et de test de MVTec AD **ne sont donc pas échangeables** pour ces catégories. C'est une limite
de B3 que le sujet demande de discuter (section 9).

---

## 4. Semaine 5 : étude pilote, QR1 et QR2 (étape 3)

Catégories pilotes : bottle (objet), carpet (texture) et screw (objet fin). On a testé toutes les familles et
tous les niveaux.

### QR1 : la dérive des statistiques de canal explique-t-elle la dégradation ?

- **Critère de rejet** fixé à l'étape 1 : corrélation de Spearman ρ < 0,5 entre la dérive et la perte d'AUROC,
  pour les deux couches.
- **Résultat** :

  | Couche | ρ avec la perte d'AUROC | ρ avec la perte d'AU-PRO |
  |---|---|---|
  | layer2 | 0,39 | — |
  | layer3 | 0,48 (p < 0,001) | 0,58 |

  Les corrélations sont significatives, mais sous le seuil de 0,5 fixé à l'avance.
- **Verdict : rejetée.** La dérive est bien liée à la dégradation, sans l'expliquer à elle seule. Exemple : la
  température de couleur fait beaucoup dériver les statistiques sans faire baisser l'AUROC.

### QR2 : classement ou calibration ?

- **Critère de rejet** : au niveau 5, la baisse d'AUROC est supérieure ou égale à la baisse de F1 au seuil
  source.
- **Résultat** : au niveau 5, l'AUROC baisse de 0,090 et le F1 de 0,097. Le critère est respecté de justesse.
- L'argument fort est ailleurs : **aux niveaux 1 et 2, l'AUROC baisse de moins de 0,015, alors que les fausses
  alarmes au seuil source vont de 35 à 99 %.**
- **Verdict : soutenue.** Sous un éclairage modéré, le modèle classe encore bien, mais son seuil est faux.

**Point de contrôle de la semaine 5 :** la dégradation réelle est établie. On n'a pas eu besoin de reformuler
les questions.

---

## 5. Semaines 6–7 : B2 et B3, choix sur la validation (étape 4)

### 5.1 Implémentation

- **B2** ([lightshift/b2_alignement.py](lightshift/b2_alignement.py)) propose trois variantes :
  - **(a) AdaBN** : moyenne et écart-type par canal estimés sur les n images normales cibles, puis ramenés à
    ceux de la source ;
  - **(b) normalisation d'instance** : chaque image est normalisée avec ses propres statistiques, puis remise
    aux statistiques de la source. Aucune image cible n'est nécessaire. La banque est construite avec la même
    normalisation ;
  - **(c) CORAL** : alignement de la covariance complète, avec un rétrécissement de 0,1.
- **B3** ([lightshift/metriques.py](lightshift/metriques.py)) : le seuil est le ⌈(n+1)(1−α)⌉-ième plus petit score
  parmi les n images normales cibles, avec α = 0,1. Avec α = 0,1, il faut au moins 9 images ; en dessous, le
  seuil est infini (refus explicite).
- **Tests sur données simulées** ([tests/test_etape4.py](tests/test_etape4.py)) :
  - AdaBN restaure la moyenne et l'écart-type de la source ;
  - CORAL restaure la covariance ;
  - la normalisation d'instance efface un décalage global ;
  - **la garantie de couverture tient** (FPR ≤ α en moyenne sur des tirages simulés) ;
  - **elle casse si l'éclairage change après la calibration** ;
  - n trop petit ne donne aucun seuil.

**Point de contrôle :** B2 et B3 sont fonctionnels et testés.

### 5.2 Choix de la variante de B2 (ablation n° 5) : niveaux de validation 2 et 4, 3 catégories, coreset 10 %

| Méthode | AUROC | Fausses alarmes |
|---|---|---|
| vanilla | 0,949 | 86,8 % |
| B2a (AdaBN) | 0,961 | 68,5 % |
| **B2b (instance)** | **0,969** | 58,1 % |
| B2c (CORAL) | 0,827 | 87,9 % |
| B3 | 0,949 | 32,7 % |
| B2a + B3 | 0,961 | 30,5 % |
| **B2b + B3** | **0,969** | **16,2 %** |
| B2c + B3 | 0,827 | 62,6 % |

**Choix : B2b (instance)**, consigné dans `config.yaml` (`proposed_b2: instance`) **avant** tout passage sur
le test. CORAL échoue : l'AUROC de screw tombe à 0,605, parce que la covariance de 1024 dimensions est mal estimée
avec 20 images.

---

## 6. Semaine 8 : B1 à budget égal, GO/NO-GO 2 (étape 5)

- **B1** ([lightshift/b1_banque.py](lightshift/b1_banque.py)) : pour chaque image de la banque, on crée une copie
  ré-éclairée. La famille et un niveau continu dans [0,5 ; 5] sont tirés au hasard. Les familles géométriques
  sont refusées.
- **Budget égal** : le coreset réduit la banque (originaux + copies) à **exactement le même nombre de patchs**
  que la banque vanilla. L'avantage ne peut donc pas venir d'une mémoire plus grande.

Résultats sur la validation (niveaux 2 et 4, 3 catégories) :

| Méthode | AUROC (éclairage décalé) | Fausses alarmes | AUROC (éclairage d'origine) |
|---|---|---|---|
| vanilla | 0,949 | 86,8 % | 0,981 |
| B1 | 0,968 | 45,0 % | 0,983 |
| B1 + B3 | 0,968 | 24,0 % | — |
| B2 + B3 | 0,969 | 16,2 % | — |
| B1 + B2 | 0,979 | 30,2 % | — |
| **B1 + B2 + B3** | **0,979** | 17,7 % | 0,984 |

**GO/NO-GO 2 : GO.** Chaque brique améliore sa métrique cible, et B1 ne coûte rien sous l'éclairage d'origine.

**Réserve :** B1 utilise les mêmes cinq familles que celles du test. L'ablation « une famille à la fois »
(section 7) mesure en partie ce biais.

---

## 7. Semaines 9–10 : expériences complètes, ablations, statistiques (étape 6)

**Protocole :**
- **15 catégories × 5 familles photométriques × 3 niveaux de test (1, 3, 5) = 225 conditions** ;
- 12 méthodes ;
- n = 20 images cibles ;
- coreset de 1 %.

**Statistiques :**
- **IC à 95 % par bootstrap** : 2000 rééchantillonnages des catégories ;
- **tests de Wilcoxon appariés** : l'unité est une condition (catégorie × famille × niveau) ;
- **3 graines** (0, 1, 2) pour les parties aléatoires : coreset, tirage des images cibles, copies B1 ;
- **résultats par catégorie**, y compris les échecs.

Fichiers : [etape6/resultats/analyse/](etape6/resultats/analyse/).

### 7.1 Résultat principal

| Méthode | AUROC image [IC 95 %] | AU-PRO | F1 au seuil | Fausses alarmes [IC 95 %] | AUROC (éclairage d'origine) |
|---|---|---|---|---|---|
| vanilla | 0,937 [0,911 ; 0,961] | 0,832 | 0,891 | 63,4 % [54,9 ; 72,1] | 0,988 |
| B3 | 0,937 [0,913 ; 0,961] | 0,832 | 0,872 | 15,1 % [8,4 ; 22,6] | 0,988 |
| B1 | 0,974 [0,958 ; 0,986] | 0,878 | 0,923 | 34,9 % [25,3 ; 45,8] | 0,986 |
| B1 + B3 | 0,974 [0,957 ; 0,987] | 0,878 | 0,923 | 15,8 % [8,4 ; 25,6] | 0,986 |
| B2a | 0,962 [0,944 ; 0,978] | 0,890 | 0,909 | 50,9 % [39,4 ; 62,2] | 0,985 |
| B2a + B3 | 0,962 [0,945 ; 0,978] | 0,890 | 0,910 | 20,7 % [10,4 ; 33,1] | 0,985 |
| B2b | 0,956 [0,937 ; 0,973] | 0,882 | 0,906 | 45,3 % [34,5 ; 56,0] | 0,984 |
| **B2b + B3 (proposée)** | 0,956 [0,940 ; 0,973] | 0,882 | 0,906 | **12,2 %** [8,2 ; 16,4] | 0,984 |
| B2c | 0,905 [0,836 ; 0,957] | 0,833 | 0,867 | 76,3 % [64,3 ; 86,2] | 0,934 |
| B2c + B3 | 0,905 [0,835 ; 0,957] | 0,833 | 0,851 | 60,6 % [46,4 ; 73,8] | 0,934 |
| B1 + B2b | 0,973 [0,958 ; 0,986] | 0,890 | 0,922 | 26,4 % [20,0 ; 33,1] | 0,981 |
| **B1 + B2b + B3** | **0,973** [0,958 ; 0,986] | **0,890** | **0,928** | **10,6 %** [7,0 ; 14,4] | 0,981 |

**Selon la sévérité** (AUROC image / fausses alarmes) :

| Niveau | vanilla | B2b + B3 | B1 + B2b + B3 |
|---|---|---|---|
| 1 | 0,985 / 31 % | 0,982 / 13 % | 0,981 / 11 % |
| 3 | 0,940 / 65 % | 0,961 / 12 % | 0,977 / 10 % |
| 5 | 0,886 / 95 % | 0,926 / 11 % | 0,962 / 11 % |

**Lecture.**
- Plus l'éclairage change, plus les briques sont utiles.
- Avec B3, les fausses alarmes restent proches de 10 % à tous les niveaux.
- Sous l'éclairage d'origine, l'AUROC perd au plus 0,007 : les briques n'abîment presque pas le cas normal.

### 7.2 Tests appariés (Wilcoxon, 225 conditions)

| Comparaison | Métrique | Écart moyen | Meilleur dans | p |
|---|---|---|---|---|
| B3 < vanilla | \|FPR − α\| | −0,425 | 170/225 | 7 × 10⁻³⁰ |
| B2b + B3 < vanilla | \|FPR − α\| | −0,459 | 184/225 | 3 × 10⁻³² |
| B2a > vanilla | AUROC | +0,025 | 119/225 | 5 × 10⁻⁶ |
| **B2b > vanilla** | AUROC | +0,020 | 109/225 | **0,091 (non significatif)** |
| B2c > vanilla | AUROC | −0,032 | 86/225 | 0,998 |
| B1 > vanilla | AUROC | +0,037 | 134/225 | 2 × 10⁻⁸ |
| B1 + B2b > B2b | AUROC | +0,017 | 138/225 | 7 × 10⁻⁹ |
| B2b + B3 > vanilla | F1 | +0,014 | 142/225 | 1 × 10⁻⁷ |
| B1 + B2b + B3 > B2b + B3 | F1 | +0,023 | 123/225 | 0,02 |
| B2b + B3 > vanilla | AU-PRO | +0,051 | 162/225 | 1 × 10⁻¹⁴ |

### 7.3 QR3 : quelle brique aide quoi ?

- **Critère de rejet** : B3 ne réduit pas \|FPR − α\|, **ou** B2 n'améliore pas l'AUROC (test apparié, p ≥ 0,05).
- **B3 restaure la calibration** : c'est très net (p = 7 × 10⁻³⁰). L'AUROC, elle, ne change pas, ce qui est normal
  puisque B3 ne déplace que le seuil.
- **B2 restaure le classement, mais pas la variante choisie.**
  - B2a (AdaBN) améliore l'AUROC de façon significative (p = 5 × 10⁻⁶).
  - B2b (instance), choisie sur la validation, gagne +0,020 en moyenne, mais elle n'est meilleure que dans
    109 conditions sur 225. Le gain n'est pas significatif (p = 0,09).
  - B2b gagne beaucoup sur les objets (toothbrush +0,08, pill +0,10, metal_nut +0,04). Elle perd sur les
    textures régulières (tile −0,04, wood −0,03, grid −0,02).
- **B1 aide** (p = 2 × 10⁻⁸) **sans gonfler la banque**, puisque le budget est égal. Ce qu'elle coûte, c'est le temps
  de construction (section 7.6).
- **Verdict : QR3 est rejetée pour la variante choisie (B2b).** Ce critère avait été fixé à l'avance. Elle est
  soutenue pour B3, B1 et B2a.
- **Leçon méthodologique :** le choix de la variante de B2 a été fait sur 3 catégories de validation. Il ne s'est
  pas généralisé aux 15 catégories. On ne change pas ce choix après avoir vu le test : on le rapporte tel quel.

### 7.4 QR4 : combien d'images cibles ? (ablation n° 3)

Niveau 3, catégories pilotes, n ∈ {0, 1, 5, 20, 50}, 5 tirages des images cibles.

| n | AUROC B2a (± écart-type entre tirages) | Fausses alarmes B2b + B3 |
|---|---|---|
| 0 | 0,945 (= vanilla) | B3 impossible |
| 1 | 0,716 ± 0,045 | B3 impossible |
| 5 | 0,892 ± 0,031 | B3 impossible |
| 20 | 0,951 ± 0,007 | 16 % ± 7 % |
| 50 | 0,959 (un seul tirage possible) | 17 % |

- **Critère de rejet** : l'écart-type entre tirages n'est pas plus grand à n = 5 qu'à n = 50. Avec 50 images, on
  prend tout le lot calib : un seul tirage est possible. On a donc comparé à n = 20.
- **Verdict : soutenue en partie.**
  - **La variance explose bien sous 20 images** : l'écart-type est 4 fois plus grand à n = 5.
  - **Mais 5 images ne suffisent pas.** B2a avec 5 images fait **moins bien** que vanilla. B3 est mathématiquement
    impossible sous 9 images quand α = 0,1.
  - **Recommandation : au moins 20 images normales du nouvel éclairage.**
- B2b (instance) n'a besoin d'aucune image cible. C'est son avantage pratique.

### 7.5 Variabilité entre graines (3 graines, catégories pilotes)

- L'écart-type de l'AUROC entre graines vaut **0,0001 à 0,02**. Le plus grand concerne screw, la catégorie la plus
  difficile.
- Celui des fausses alarmes de B1 + B2b + B3 vaut 0,04 à 0,07.
- Les conclusions ne dépendent pas de la graine.

### 7.6 QR5 : quel coût ? (CPU, une image à la fois, 40 images, 3 catégories)

| Montage | Latence p50 | Latence p95 | Surcoût p95 (mesure 1 / mesure 2) | Calibration (20 images) | Banque | Construction de la banque |
|---|---|---|---|---|---|---|
| vanilla | 114 ms | 118 ms | — | 2,2 s | 6,7 Mo | 56 s |
| B2a | 115 ms | 118 ms | +4,8 % / +0,3 % | 2,3 s | 6,7 Mo | 56 s (même banque) |
| B2b | 119 ms | 126 ms | +3,5 % / **+7,3 %** | 2,3 s | 6,7 Mo | 57 s |
| B1 | 115 ms | 118 ms | +1,2 % / 0 % | 2,2 s | 6,7 Mo | **117 s (× 2,1)** |
| B1 + B2b | 117 ms | 124 ms | +2,0 % / +5,6 % | 2,3 s | 6,7 Mo | 121 s |

(Mesure 2 = celle retenue, refaite après correction du chronomètre de construction ; moyenne de 3 catégories.)

- **B3** ne coûte rien à l'inférence (un seuil) ; la calibration prend ~2 s pour 20 images.
- **B2** coûte quelques millisecondes : la normalisation d'instance calcule moyenne et écart-type de chaque image
  (+6 ms à la médiane, +8 ms au p95). Les deux mesures donnent +3,5 % puis +7,3 % au p95 : sur un PC portable
  qui fait d'autres calculs, le p95 de 40 images est bruité de quelques points.
- **B1** ne coûte rien à l'inférence ni en mémoire (budget égal) ; elle **double le temps de construction de la
  banque** (copies ré-éclairées à encoder, coreset sur deux fois plus de patchs). Sans réduction à budget égal, la
  banque serait 2 fois plus grande.
- **Verdict : rejetée selon le critère fixé à l'avance** (surcoût p95 de B2 > 5 % dans la mesure retenue), mais
  de peu et avec une mesure bruitée. La partie « B1 notable » est confirmée (construction × 2,1). En valeur
  absolue, le surcoût de la méthode proposée reste < 10 ms par image sur CPU.

### 7.7 Ablations obligatoires (niveau 3, catégories pilotes)

**1. Couches**

| Couches | AUROC vanilla | AUROC B2b | Fausses alarmes vanilla | Fausses alarmes B2b + B3 |
|---|---|---|---|---|
| layer2 | 0,934 | 0,943 | 79 % | 11,5 % |
| layer3 | 0,891 | 0,880 | 86 % | 10,4 % |
| layer2 + layer3 | **0,945** | **0,954** | 88 % | 21,6 % |

Combiner les deux couches donne le meilleur classement, ce qui confirme le choix de PatchCore. layer3 seule perd le
plus d'AUROC sous l'éclairage décalé, et B2 ne l'aide pas.

**2. Taille du coreset, avec et sans B1, à budget égal**

AUROC image au niveau 3, moyenne des catégories pilotes (bottle, carpet, screw) :

| Coreset | vanilla | B2b | B1 | B1 + B2b | Fausses alarmes B2b + B3 | Fausses alarmes B1 + B2b + B3 |
|---|---|---|---|---|---|---|
| 1 % | 0,945 | 0,954 | 0,957 | 0,967 | 21,6 % | 10,1 % |
| 10 % | 0,955 | 0,974 | 0,972 | 0,983 | 16,7 % | 12,8 % |

À 25 %, les calculs n'ont été faits que sur bottle : avec ce coreset, la recherche des plus proches voisins sur CPU
prend environ 25 fois plus de temps qu'à 1 %, ce qui ferait environ 7 h de plus pour carpet et screw. Résultats de
bottle :

| Coreset | vanilla | B2b | B1 | B1 + B2b | Fausses alarmes B2b + B3 | Fausses alarmes B1 + B2b + B3 |
|---|---|---|---|---|---|---|
| 1 % | 0,958 | 0,973 | 1,000 | 1,000 | 17 % | 3 % |
| 10 % | 0,959 | 0,983 | 1,000 | 1,000 | 8 % | 5 % |
| 25 % | 0,965 | 0,985 | 1,000 | 1,000 | 3 % | 5 % |

**Lecture**
- Une banque plus grande aide un peu : +0,010 d'AUROC pour vanilla entre 1 % et 10 %.
- **Sous l'éclairage décalé, B1 compte plus que la taille de la banque.** À 1 %, B1 + B2b obtient 0,967, nettement
  mieux que vanilla avec une banque 10 fois plus grande (0,955), et presque autant que B2b à 10 % (0,974).
- Le gain de B1 se maintient à chaque taille, en comparant à budget égal : +0,012 à 1 %, +0,017 à 10 %.
- Le choix d'un coreset de 1 % pour les expériences finales sous-estime donc légèrement toutes les méthodes,
  d'environ 0,01 à 0,02 d'AUROC. Il ne change pas leur classement.

**3. Nombre d'images cibles** : voir la section 7.4.

**4. Familles de B1, une à la fois**

<!--ABLATION_FAMILLE-->

**5. Variante de B2** : voir les sections 5.2 (validation) et 7.2 (test). Le classement est B2a ≈ B2b > vanilla
> B2c.

**6. Adaptateur B4** : non réalisé, car B4 est optionnelle (section 11).

---

## 8. Semaine 11 : limites, analyse d'échecs, autre modèle (étape 7)

### 8.1 QR6 : décalages non photométriques

On a appliqué du flou et de la perspective aux 15 catégories, aux niveaux 1, 3 et 5.

Part de la perte d'AUROC de vanilla rattrapée (médiane) :

| | Photométrique | Géométrique |
|---|---|---|
| B2b + B3 | 49 % | 0 % |
| B1 + B2b + B3 | 72 % | 3 % |

- **Verdict : soutenue.** La méthode ne rattrape rien sous flou ou perspective. B2 aligne des statistiques
  d'intensité, alors que le flou détruit les détails fins et que la perspective déplace les patchs.
- B3 garde quand même les fausses alarmes près de 10 % : 9 à 11 % sous flou et perspective. Le seuil reste juste
  même quand le classement est mauvais.
- Les anomalies logiques (pièce manquante, mauvais assemblage) n'ont pas pu être testées : MVTec AD n'en contient
  pas, il faudrait MVTec LOCO.

### 8.2 Hypothèse d'échangeabilité de B3 (piège n° 2 du sujet)

1. **Éclairage qui continue de dériver.** On calibre au niveau a, puis on teste au niveau b > a :

   | Calibration → test | Fausses alarmes B3 | Fausses alarmes B2b + B3 |
   |---|---|---|
   | 1 → 3 | 88 % | 64 % |
   | 1 → 5 | 100 % | 87 % |
   | 3 → 5 | 98 % | 76 % |

   **La garantie ne tient plus.** Il faut recalibrer à chaque changement d'éclairage. B2 limite les dégâts sans
   les supprimer.
2. **Échangeabilité sans changement d'éclairage.** Le seuil source dépasse 2α de fausses alarmes pour 4 catégories
   sur 15 :

   | Catégorie | Fausses alarmes |
   |---|---|
   | leather | 78 % |
   | carpet | 50 % |
   | wood | 42 % |
   | zipper | 31 % |

   Les images train/good et test/good de MVTec AD ne viennent pas exactement de la même distribution. On retrouve
   ces catégories parmi celles où B3 dépasse α (section 8.3).
3. **La garantie est marginale.** FPR ≤ α tient en moyenne sur les tirages, pas pour chaque image. Même avec des
   images échangeables, un tirage de 20 images peut dépasser α : l'écart-type est de 7 points (section 7.4).

### 8.3 Analyse d'échecs (B2b + B3, toutes les catégories)

Part des conditions où B2b + B3 perd de l'AUROC par rapport à vanilla, et part des conditions où ses fausses
alarmes dépassent 2α :

| Catégorie | AUROC dégradée | Fausses alarmes > 2α |
|---|---|---|
| wood | 100 % | 93 % |
| tile | 93 % | 0 % |
| grid | 73 % | 7 % |
| screw | 53 % | 60 % |
| zipper | 47 % | 33 % |
| carpet | 0 % | 53 % |
| leather | 0 % | 53 % |
| hazelnut, metal_nut, toothbrush | 0 % | 0 % |

- **Textures régulières (tile, wood, grid)** : la normalisation d'instance efface une partie du signal utile. Sur
  ces textures uniformes, la statistique globale d'une image porte de l'information.
- **Pire cas :** bottle sous ombrage de niveau 5. L'AUROC tombe de 0,860 à 0,613, car l'ombrage directionnel n'est
  pas un décalage global, donc la normalisation d'instance le corrige mal.
- **Fausses alarmes hors garantie** : elles viennent surtout des catégories non échangeables (section 8.2).
- **B1 corrige une partie de ces échecs.** Exemple : zipper passe de 0,888 (B2b + B3) à 0,970 (B1 + B2b + B3).

### 8.4 Modèle de nature différente : Reverse Distillation

[lightshift/reverse_distillation.py](lightshift/reverse_distillation.py) : un professeur ResNet-18 gelé et un
élève décodeur entraîné à reconstruire ses caractéristiques. Le score est 1 − cosinus. La version est réduite
(30 époques, CPU), testée sur les catégories pilotes.

| Méthode | AUROC (origine) | AUROC (décalé) | AU-PRO (décalé) | Fausses alarmes (décalé) |
|---|---|---|---|---|
| PatchCore vanilla | 0,977 | 0,930 | 0,865 | 79 % |
| PatchCore B2b + B3 | 0,975 | 0,945 | 0,904 | 20 % |
| RD | 0,820 | 0,797 | 0,914 | 16 % |
| RD + B3 | 0,820 | 0,797 | 0,914 | 10 % |

- RD réduite classe beaucoup moins bien les images (0,82). Elle localise pourtant aussi bien les défauts (AU-PRO).
- **Sa calibration dérive beaucoup moins** sous l'éclairage décalé : 16 % de fausses alarmes, contre 79 % pour
  PatchCore. Son score est un cosinus, une mesure moins sensible à l'intensité globale qu'une distance euclidienne.
- B3 s'applique à RD sans rien changer et ramène ses fausses alarmes à 10 %. La recalibration conforme ne dépend
  donc pas du modèle.
- Limite : la version réduite n'est pas comparable à RD publiée (WRN-50, 200 époques, GPU).

---

## 9. Rigueur scientifique : les cinq pièges du sujet

| Piège | Ce qui a été fait |
|---|---|
| Fuite de données | Découpage fixé et versionné, contrôle `check_split` testé. Images cibles toujours tirées du lot calib, jamais du test. Le coreset est construit sur le lot bank seul. Les choix sont faits sur les niveaux 2 et 4, les niveaux 1, 3 et 5 servent uniquement aux résultats finaux. |
| Échangeabilité de B3 | Testée et discutée (section 8.2) : dérive après calibration, non-échangeabilité de train et test, garantie seulement marginale. |
| Budget égal | B1 est toujours réduite à la même taille de banque que vanilla. L'ablation du coreset est faite à budget égal. |
| Sélection de résultats | Les 15 catégories sont rapportées, ainsi que les catégories en échec, les 10 pires conditions et les verdicts négatifs (QR1, QR3 pour B2b). |
| Hypothèse jamais falsifiée | Critères de rejet écrits avant les expériences, dans [etape1/hypotheses.md](etape1/hypotheses.md), et appliqués tels quels. |

---

## 10. Semaine 12 : livrables logiciels (étape 8)

| Demandé | Fait | Où |
|---|---|---|
| Pipeline données → décalages → caractéristiques → banque/coreset (B1) → alignement (B2) → kNN → seuil conforme (B3) → carte + décision | oui | `lightshift/` |
| API FastAPI `/predict`, `/calibrate`, `/health`, `/metrics` (+ `/reset`) | oui ; `/metrics` est au format Prometheus | [api/main.py](api/main.py) |
| Application web : choix de l'éclairage, comparaison côte à côte, vue de la dérive des scores | oui (Streamlit) | [app/app.py](app/app.py) |
| Docker | `Dockerfile` + `docker-compose.yml` (API sur le port 8000, application sur le 8501, données montées en volume) | racine |
| Tests : métriques sur des cas jouets, alignement de statistiques, garantie de couverture sur données simulées | 43 tests, tous passent | [tests/](tests/) |
| CI | GitHub Actions : Python 3.12, PyTorch CPU, pytest | [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| Suivi MLflow | chaque run journalisé : paramètres, durée, fichier de résultats | [lightshift/suivi.py](lightshift/suivi.py), `mlruns/` |
| Guide de reproductibilité | ordre, commandes, durées, ce qui doit être identique | [REPRODUIRE.md](REPRODUIRE.md), `reproduire.sh` |

<!--TEST_DEMO-->

---

## 11. Ce qui n'a pas été fait, et pourquoi

| Demande du sujet | Statut | Raison | Ce qu'il faudrait faire |
|---|---|---|---|
| Validation externe sur MVTec AD 2 (semaine 11) | **non fait** | Données non téléchargées (inscription) ; les étiquettes de test passent par le serveur officiel, avec un quota de soumissions | Télécharger MVTec AD 2, régler sur ses lots publics, faire 1 ou 2 soumissions de la méthode figée (B1 + B2b + B3) |
| Méthode d'adaptation récente (ex. RoDA, arXiv 2503.14910) | **non fait** | Pas de code de référence utilisable sur CPU dans le temps imparti | La réimplémenter ou utiliser le code des auteurs, puis l'ajouter comme montage dans `lightshift/evaluation.py` |
| B4, adaptateur appris (optionnelle) | non fait | Optionnelle selon le sujet ; entraînement contrastif trop lent sur CPU | Convolution 1×1 résiduelle et perte InfoNCE sur des paires photométriques ; ablation taille × profondeur |
| Anomalies logiques (QR6) | non testé | Absentes de MVTec AD | MVTec LOCO AD |
| VisA (facultatif) | non fait | Facultatif | — |
| Reverse Distillation à pleine échelle | version réduite | Pas de GPU | WRN-50, 200 époques sur GPU |
| Coreset de 10 % pour l'expérience principale | 1 % | Temps de calcul sur CPU | L'ablation du coreset (section 7.7) montre l'effet |
| Ablation du coreset à 25 % sur 3 catégories | bottle seule | 25 fois plus lent que 1 % sur CPU (environ 7 h de plus) | Relancer `python -m etape6.run ablations` avec `ablation_large_coreset_categories: [bottle, carpet, screw]` |
| GO/NO-GO 3 : reproduction par une équipe paire | **à faire** | Doit être fait par une autre équipe | Leur donner le dépôt et REPRODUIRE.md, puis comparer leurs CSV aux nôtres (écart attendu de l'ordre de 1e-3) |
| Rédaction de l'article (≈ 8 pages), soutenance, dépôt public (semaines 13–14) | à faire par l'équipe | Ce rapport sert de base, et toutes les figures sont prêtes | Mettre en forme d'article ; vérifier les licences avant de rendre le dépôt public |
| Validation des hypothèses par l'encadrant, références exactes | à faire | — | — |

---

## 12. Conclusion : contributions (section 9 du sujet)

1. **Analyse diagnostique.** Sous un décalage photométrique, PatchCore souffre d'abord d'une **dérive de
   calibration** (QR2). La dérive des statistiques de canal y contribue, sans tout expliquer (QR1).
2. **Méthode légère sans réentraînement.** B2 + B3 ramène les fausses alarmes de 63 % à 12 %. B1 + B2 + B3 les
   ramène à 10,6 %, presque exactement α. L'AUROC passe de 0,937 à 0,973, pour un surcoût d'inférence de moins de 10 ms par image (+7 % au p95). La garantie de couverture a été évaluée en pratique, avec ses limites : dérive continue et catégories non
   échangeables.
3. **Sensibilité au nombre d'images.** Il faut au moins 20 images normales du nouvel éclairage. B3 est impossible
   sous 9 images (α = 0,1), et 5 images rendent B2-AdaBN instable.
4. **Protocole reproductible.** Découpage versionné, graines fixées, reprise automatique, MLflow, Docker, CI et
   guide.

**Honnêteté sur la nouveauté.** AdaBN, la normalisation d'instance et la prédiction conforme existent depuis
longtemps. L'apport tient dans leur combinaison et leur analyse pour la détection d'anomalies sous changement
d'éclairage. La comparaison avec une méthode d'adaptation récente reste à faire.

**Limites principales :**
- décalages synthétiques uniquement (sans MVTec AD 2) ;
- coreset de 1 % ;
- B1 entraînée sur les mêmes familles que le test ;
- la variante B2b choisie sur la validation n'est pas significativement meilleure que vanilla sur le test.
