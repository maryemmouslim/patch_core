# Étape 1 : hypothèses et plan expérimental

**Projet :** LightShift-PatchCore
**Rédigé le :** 2026-12-06, **avant toute expérience**
**Statut :** à valider par l'encadrant (point de contrôle des semaines 1–2)

Ce fichier est commité dans le dépôt avant les premières expériences : la date du commit fait foi. Après
l'étude pilote (étape 3), les seuils pourront être ajustés, mais uniquement par un nouveau commit qui garde
la version d'origine dans l'historique. On ne réécrit pas ce document.

---

## 1. Problème étudié

PatchCore compare chaque patch d'une image de test à une banque mémoire de patchs normaux, construite sous
un éclairage de référence. Quand l'éclairage change, les statistiques des caractéristiques (moyenne et
écart-type par canal des couches layer2 et layer3) se décalent. Les distances au plus proche voisin
augmentent alors **partout**, y compris sur les zones saines.

Nous séparons deux effets que la littérature mélange souvent :

| Effet | Question | Métrique |
|---|---|---|
| **Classement** | Les images défectueuses ont-elles toujours un score plus élevé que les normales ? | AUROC, AP, AU-PRO (indépendantes du seuil) |
| **Calibration** | Le seuil fixé sous l'éclairage de référence reste-t-il valable ? | FPR et F1 au seuil, écart FPR réel − α visé |

**Hypothèse centrale.** L'essentiel de la dégradation est une dérive de calibration, et non une perte de
pouvoir discriminant. Elle peut donc se corriger sans réentraîner de modèle.

---

## 2. Hypothèses à falsifier

Chaque hypothèse est accompagnée d'un **critère de rejet** fixé à l'avance. Les seuils numériques sont
provisoires et pourront être révisés après l'étude pilote, par un nouveau commit.

| QR | Hypothèse | Critère de rejet | Étape |
|---|---|---|---|
| **QR1** D'où vient la dégradation ? | La dérive des statistiques de canal est fortement corrélée à la chute d'AUROC et d'AU-PRO selon la sévérité. | Corrélation de Spearman ρ < 0,5 entre dérive et perte d'AUROC, pour les deux couches | 3 |
| **QR2** Classement ou calibration ? | Sous décalage, l'AUROC baisse peu, mais le F1 au seuil source s'effondre. | Au niveau de sévérité maximal, la baisse d'AUROC est ≥ à la baisse de F1 au seuil source | 3 |
| **QR3** Quelle brique aide quoi ? | B2 restaure surtout le classement ; B3 restaure surtout la calibration ; B1 aide mais gonfle la banque. | B3 ne réduit pas l'écart \|FPR − α\|, ou B2 n'améliore pas l'AUROC par rapport à vanilla (test apparié, p ≥ 0,05) | 4, 5, 6 |
| **QR4** Combien d'images cibles ? | 5 à 20 images normales suffisent à B2 et B3 ; en dessous, la variance explose. | L'écart-type entre tirages à n = 5 n'est pas plus grand qu'à n = 50 | 6 |
| **QR5** Quel coût ? | Le surcoût de B2 et B3 en latence et en mémoire est négligeable (< 5 % de la latence p95) ; celui de B1 est notable. | Surcoût p95 de B2 ou B3 > 5 % | 6 |
| **QR6** Quelles limites ? | Les méthodes échouent sur les décalages non photométriques (flou, perspective). | B2 + B3 restaure aussi bien les performances sous flou et perspective que sous décalage photométrique | 7 |

**Résultat négatif accepté.** Si B2 + B3 ne suffisent pas, les analyses QR1 et QR2 expliquent pourquoi, et
le projet devient une étude diagnostique (repli prévu par le sujet).

---

## 3. Briques étudiées

| Brique | Principe | Données cibles nécessaires |
|---|---|---|
| **B1** Banque invariante | Banque construite avec des augmentations photométriques (gamma, luminosité, contraste, température de couleur, ombrage directionnel), **à taille de banque égale** à vanilla | Aucune |
| **B2** Alignement de statistiques | (a) AdaBN : moyenne et écart-type par canal estimés sur k images normales cibles ; (b) normalisation d'instance par image ; (c) CORAL : alignement des covariances | 0 à 20 images normales |
| **B3** Seuil conforme | Seuil = le ⌈(n+1)(1−α)⌉-ième plus petit score parmi n images normales cibles ; garantie marginale FPR ≤ α si les images sont échangeables | 5 à 50 images normales |
| **B4** Adaptateur appris *(optionnel)* | Convolution 1×1 résiduelle, entraînée par perte contrastive entre deux versions photométriques d'un même patch | Aucune |

**Méthode proposée :** PatchCore + B2 + B3. La variante de B2 sera choisie sur les données de validation
(étape 4).

---

## 4. Protocole fixé à l'avance

### 4.1 Données
- **MVTec AD**, 15 catégories, sous licence CC BY-NC-SA 4.0 (non commerciale).
- **Décalages synthétiques** : gamma, luminosité, contraste, température de couleur et ombrage directionnel,
  avec **5 niveaux** de sévérité, générés de façon déterministe (graine fixe).
- **Décalages non photométriques**, pour QR6 : flou et perspective.
- **MVTec AD 2** (validation externe) : la partie `test_public` est utilisable localement. L'évaluation de
  `test_private` et `test_private_mixed` passe par le serveur officiel : il faut en vérifier les règles et le
  quota avant de planifier les soumissions.

### 4.2 Découpage (prévention des fuites)
Pour chaque catégorie, avec une graine fixée **avant** toute construction de banque :

| Lot | Contenu | Usage |
|---|---|---|
| **Banque** | images `train/good` | construire la banque mémoire |
| **Calibration** | 50 images `train/good` mises de côté (au plus 1/3 du train) | seule source d'images normales « cibles » pour B2 et B3 |
| **Test** | dossier `test/` complet | évaluation uniquement |

Les images cibles de B2 et B3 subissent le **même décalage** que le test, mais ne viennent **jamais** du test.

### 4.3 Validation et test
- **Niveaux 2 et 4** : choix des hyperparamètres (variante de B2, régularisation de CORAL).
- **Niveaux 1, 3 et 5** : résultats finaux, jamais utilisés pour régler quoi que ce soit.

### 4.4 Seuils comparés
- **Seuil source** : seuil conforme calculé sur le lot de calibration sous l'éclairage de référence. C'est ce
  qu'utiliserait un système déployé qui ignore le changement d'éclairage.
- **Seuil B3** : seuil conforme calculé sur n images cibles sous le nouvel éclairage.
- **Seuil oracle** : meilleur F1 sur le test. Il sert **uniquement** de borne de référence pour QR2, jamais
  de méthode.

### 4.5 Paramètres par défaut
- α = 0,1. B3 exige alors au moins 9 images (n ≥ ⌈1/α⌉ − 1). En dessous, le seuil conforme est infini, et
  ce cas sera rapporté tel quel.
- n = 20 images cibles par défaut ; courbe en n ∈ {0, 1, 5, 20, 50}, avec 5 tirages par valeur de n.
- PatchCore : WideResNet-50-2 (layer2 + layer3), coreset de 10 %, images de 224 × 224 pixels.
- 3 graines pour les parties stochastiques (coreset, B1, tirages des images cibles).

### 4.6 Métriques
- **Image** : AUROC, AP, F1 au seuil, FPR réel comparé à α.
- **Pixel** : AU-PRO (jusqu'à 30 % de FPR) et AUROC pixel, en gardant à l'esprit qu'ils sont optimistes pour
  les petits défauts.
- **Système** : latence médiane et p95, mémoire de la banque, temps de calibration.
- **Statistiques** : intervalles de confiance par bootstrap, tests de Wilcoxon appariés, résultats rapportés
  **pour toutes les catégories**, y compris celles où la méthode échoue.

### 4.7 Ablations prévues
1. Couches : layer2 seule, layer3 seule, les deux.
2. Taille du coreset (1 %, 10 %, 25 %), avec et sans B1, à budget mémoire égal.
3. Nombre d'images cibles n pour B2 et B3.
4. Augmentations de B1, une famille à la fois.
5. Variante de B2 (a, b, c).
6. Taille et profondeur de l'adaptateur B4, si B4 est réalisé.

---

## 5. Points de contrôle (GO/NO-GO)

| Semaines | Point de contrôle | Critère |
|---|---|---|
| 1–2 | Validation de ce document | Accord de l'encadrant |
| 3–4 | **GO/NO-GO 1** | PatchCore reproduit sur 3 catégories à ±1 point des valeurs publiées |
| 5 | Étude pilote | Dégradation mesurable ; sinon, durcir les décalages ou reformuler la question |
| 8 | **GO/NO-GO 2** | Au moins une brique améliore la métrique cible ; sinon, bascule vers l'étude diagnostique |
| 12 | **GO/NO-GO 3** | Reproduction par une équipe paire |

---

## 6. Points à trancher avec l'encadrant

1. **Valeurs de référence pour le GO/NO-GO 1.** L'article PatchCore donne plusieurs configurations
   (tableaux S1 à S4 du supplément), avec des valeurs différentes selon la configuration. Exemple : pour
   screw, 96,4 dans une configuration et 97,1 dans une autre. Il faut fixer **la** configuration de
   référence (proposition : WideResNet-50, coreset 10 %, 224 px) et recopier ses valeurs.
2. **Catégories de l'étude pilote.** Proposition : bottle (objet), carpet (texture), screw (classe difficile).
   Le sujet recommande d'y ajouter des catégories sensibles à la couleur.
3. **Valeur de α.** Proposition : α = 0,1. α = 0,05 imposerait au moins 19 images pour B3.
4. **Ressources de calcul.** Le poste disponible n'a pas de GPU et dispose de 15 Go de RAM ; prévoir Colab ou
   Kaggle pour les étapes 6 et 7.
5. **Questions administratives** : licences MVTec (non commerciales), propriété intellectuelle et
   co-signature à clarifier avec l'établissement.
