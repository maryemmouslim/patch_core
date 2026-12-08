# Guide de reproductibilité

Ce guide permet à une autre équipe de refaire toutes les expériences et d'obtenir les mêmes chiffres
(point de contrôle GO/NO-GO 3).

## 1. Environnement

- Python 3.12 ou 3.13. Aucun GPU n'est nécessaire : tout a été exécuté sur un PC portable Windows, sur CPU, avec
  15 Go de RAM.
- Installation :

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pytest -q tests            # 43 tests, sans données ni poids du réseau
```

- Les poids ImageNet (WideResNet-50-2 et ResNet-18) sont téléchargés automatiquement par torchvision au premier
  lancement.

## 2. Données

Téléchargez MVTec AD (https://www.mvtec.com/company/research/datasets/mvtec-ad, licence CC BY-NC-SA 4.0) et
décompressez-le dans `mvtec_anomaly_detection/`, avec un dossier par catégorie.

Le découpage banque / calibration / test est **versionné** dans `etape2/split.csv` (graine 0). Il n'est jamais
recréé : les deux équipes utilisent donc exactement les mêmes images.

## 3. Ordre d'exécution

Toutes les graines et tous les paramètres sont dans `config.yaml`. Chaque script reprend là où il s'est arrêté
s'il est relancé.

| Étape | Commande | Durée indicative (CPU) | Sorties |
|---|---|---|---|
| 2 | `python -m etape2.run` | 1 h 30 | `etape2/resultats/reproduction.csv` |
| 3 | `python -m etape3.run` | 1 h 10 | `etape3/resultats/verdicts.csv` |
| 4 | `python -m etape4.run` | 9 h | `etape4/resultats/choix.csv` → `proposed_b2` |
| 5 | `python -m etape5.run` | 7 h 30 | `etape5/resultats/synthese.csv` |
| 6 | `python -m etape6.run principal` | 4 h | `etape6/resultats/principal.csv` |
| 6 | `python -m etape6.run cout`, `courbe_n`, `graines`, `ablations` | 8 h | `etape6/resultats/*.csv` |
| 6 | `python -m etape6.analyse` | 1 min | `etape6/resultats/analyse/` (IC, tests, verdicts, figures) |
| 7 | `python -m etape7.run geometrique`, `derive`, `rd` | 4 h | `etape7/resultats/*.csv` |
| 7 | `python -m etape7.analyse` | 1 min | `etape7/resultats/analyse/` |

Le script `reproduire.sh` enchaîne tout.

Chaque run est aussi journalisé dans MLflow (`mlruns/`). Pour les consulter :
`mlflow ui --backend-store-uri mlruns`.

## 4. Ce qui doit être identique

- `etape2/split.csv` : même fichier, octet pour octet.
- Les décalages d'éclairage sont déterministes (graine 0) ; les copies de B1 utilisent la graine `b1_seed`.
- Les coresets, les tirages des images cibles et les copies de B1 dépendent de `seed` (0, 1, 2).
- Écarts attendus entre machines : de l'ordre de 1e-3 sur l'AUROC (calcul flottant, versions de PyTorch).
  Au-delà, vérifiez la version de torchvision (les poids ImageNet) et le fichier `split.csv`.

## 5. Démonstration

```bash
uvicorn api.main:app --port 8000      # API : http://localhost:8000/docs
streamlit run app/app.py              # application : http://localhost:8501
docker compose up --build             # les deux, dans des conteneurs (données montées en volume)
```

La première requête construit la banque de la catégorie (variable `LIGHTSHIFT_CATEGORY`), ce qui prend environ
4 minutes ; elle est ensuite mise en cache dans `modeles/`.

## 6. Points d'attention

- Les niveaux de **validation** (2 et 4) servent aux choix (étape 4). Les niveaux de **test** (1, 3 et 5) ne
  servent qu'aux résultats finaux (étapes 6 et 7).
- Les images cibles de B2 et B3 viennent toujours du lot calib, jamais du test.
- L'expérience principale utilise un coreset de 1 % pour tenir sur CPU. Le GO/NO-GO 1 a été fait à 10 %, et
  l'ablation « coreset » compare 1 %, 10 % et 25 %.
