# LightShift-PatchCore

Détection d'anomalies industrielles (PatchCore) robuste aux changements d'éclairage. Sujet : alignement de
statistiques de caractéristiques (B2) et recalibration conforme du seuil (B3), avec en option une banque
invariante (B1).

## Organisation

```
config.yaml          tous les paramètres
lightshift/          code réutilisé par toutes les étapes
  donnees.py         découpage banque / calibration / test, chargement des images et des masques
  decalages.py       générateur de changements d'éclairage (5 familles, niveaux 0 à 5) + flou, perspective
  patchcore.py       PatchCore : extraction WideResNet-50, coreset, score kNN, cartes de chaleur
  metriques.py       AUROC image et pixel, AU-PRO, seuil conforme (B3), F1, fausses alarmes, dérive
  b1_banque.py       B1 : copies ré-éclairées des images de la banque
  b2_alignement.py   B2 : alignement des statistiques (adabn, instance, coral)
  evaluation.py      moteur d'évaluation commun (montages, seuils source et B3) des étapes 6 et 7
  reverse_distillation.py  modèle de comparaison de nature différente (réduit, CPU)
  service.py         détecteur prêt à l'emploi pour l'API et l'application
  suivi.py           journal d'expériences MLflow
etape1/              hypothèses horodatées et revue de littérature
etape2/              découpage fixé (split.csv), reproduction de PatchCore
etape3/              étude pilote (QR1, QR2)
etape4/              B2 et B3, choix de la variante B2 sur la validation
etape5/              B1, seule et combinée à B2 et B3
etape6/              expériences complètes (niveaux de test), ablations, courbe en n, coût, statistiques
etape7/              limites : flou/perspective, dérive après calibration, Reverse Distillation, échecs
api/                 API FastAPI (/predict, /calibrate, /health, /metrics)
app/                 application web Streamlit
Dockerfile, docker-compose.yml, .github/workflows/ci.yml, REPRODUIRE.md, reproduire.sh
tests/               tests automatiques
mvtec_anomaly_detection/   données (non versionnées, licence CC BY-NC-SA 4.0)
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pytest -q tests
```

## Avancement

| Étape | Semaines | Contenu | État |
|---|---|---|---|
| 1 | 1–2 | Hypothèses, revue de littérature (`etape1/`) | Fait, à valider par l'encadrant |
| 2 | 3–4 | Découpage, générateur d'éclairages, reproduction de PatchCore (`python -m etape2.run`) | Fait (GO) |
| 3 | 5 | Étude pilote : QR1, QR2 (`python -m etape3.run`) | Fait |
| 4 | 6–7 | B2 et B3 (`python -m etape4.run`) | Fait (B2 = instance) |
| 5 | 8 | B1 (`python -m etape5.run`) | Fait (GO/NO-GO 2 : GO) |
| 6 | 9–10 | Expériences complètes, ablations, statistiques (`etape6`) | Voir RAPPORT.md |
| 7 | 11 | Limites, Reverse Distillation (`etape7`) ; MVTec AD 2 non disponible | Voir RAPPORT.md |
| 8 | 12 | API, application, Docker, CI, MLflow, guide (`REPRODUIRE.md`) | Fait |

## Étape 2

```powershell
python -m etape2.run                                  # bottle, carpet, screw ; coreset 10 %
python -m etape2.run --categories bottle --quick      # vérification rapide (coreset 1 %)
```

- `etape2/split.csv` : découpage fixé une fois pour toutes (graine 0). Pour chaque catégorie, 50 images de
  `train/good` (au plus 1/3) forment le lot **calib**, le reste la **banque** ; `test/` reste le **test**. Ce
  fichier est versionné et n'est jamais recréé.
- `etape2/resultats/donnees.csv` : effectifs par catégorie et types de défauts.
- `etape2/resultats/decalages_<catégorie>.png` : chaque famille d'éclairage, niveaux 0 à 5.
- `etape2/resultats/reproduction.csv` : AUROC image, AUROC pixel et AU-PRO selon deux protocoles :
  - *article* : banque construite sur tout `train/good`, comparée aux valeurs publiées (GO/NO-GO 1) ;
  - *projet* : banque sans le lot calib. Ce protocole contrôle aussi le seuil source : le taux de fausses
    alarmes sur les images normales du test doit rester proche de α.

## Étape 4

```powershell
python -m etape4.run                                  # niveaux de VALIDATION 2 et 4 uniquement
python -m etape4.run --categories bottle --quick      # vérification rapide (coreset 1 %)
```

- 8 méthodes : `vanilla`, `b2a` (adabn), `b2b` (instance), `b2c` (coral), `b3`, et chaque B2 combinée à B3.
- B2 a et c utilisent n = 20 images normales du nouvel éclairage, tirées du lot calib (jamais du test).
- B3 recalcule le seuil conforme sur ces mêmes 20 images (rang ⌈(n+1)(1−α)⌉).
- `etape4/resultats/synthese.csv` : moyennes par méthode ; `choix.csv` : variante B2 retenue, à reporter dans
  `proposed_b2` de `config.yaml`. Les niveaux de test (1, 3, 5) ne sont pas utilisés ici.

## Étape 5

```powershell
python -m etape5.run                    # après l'étape 4 : utilise proposed_b2 de config.yaml
python -m etape5.run --leave-one-out    # en plus : B1 testé sur un type d'éclairage jamais ajouté
```

- La banque B1 contient les patchs des images d'origine et de `b1_copies` copies ré-éclairées (famille et niveau
  tirés au hasard, niveau continu dans `b1_level_range`, graine `b1_seed`), réduite à la même taille que la banque
  vanilla.
- 8 méthodes : `vanilla`, `b3`, `b1`, `b1+b3`, `b2`, `b2+b3`, `b1+b2`, `b1+b2+b3`.
- `synthese.csv` donne aussi l'AUROC sous l'éclairage d'origine (`_origine`) : B1 ne doit pas la faire baisser.

## Étapes 6 à 8

Voir `REPRODUIRE.md` pour toutes les commandes, et `RAPPORT.md` pour les résultats.
