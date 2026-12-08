# Étape 7 : limites

## Verdict

| question   | mesure                                                                                                                          | verdict                                                    |
|:-----------|:--------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| QR6        | part de la perte d'AUROC rattrapée par b2b+b3 (médiane) : photométrique 0.49 (92 conditions), géométrique -0.00 (71 conditions) | soutenue (la méthode récupère moins sous flou/perspective) |

## QR6 : flou et perspective

Part de la perte d'AUROC de vanilla rattrapée (médiane) :

|           |   photométrique |   géométrique |
|:----------|----------------:|--------------:|
| b2b+b3    |           0.489 |        -0.001 |
| b1+b2b+b3 |           0.721 |         0.026 |


AUROC et fausses alarmes par famille :

|                                  |   ('fpr', 'b1+b2b+b3') |   ('fpr', 'b2b') |   ('fpr', 'b2b+b3') |   ('fpr', 'b3') |   ('fpr', 'vanilla') |   ('image_auroc', 'b1+b2b+b3') |   ('image_auroc', 'b2b') |   ('image_auroc', 'b2b+b3') |   ('image_auroc', 'b3') |   ('image_auroc', 'vanilla') |
|:---------------------------------|-----------------------:|-----------------:|--------------------:|----------------:|---------------------:|-------------------------------:|-------------------------:|----------------------------:|------------------------:|-----------------------------:|
| ('géométrique', 'blur')          |                  0.088 |            0.803 |               0.098 |           0.1   |                0.904 |                          0.799 |                    0.795 |                       0.795 |                   0.806 |                        0.806 |
| ('géométrique', 'perspective')   |                  0.108 |            0.751 |               0.09  |           0.109 |                0.789 |                          0.815 |                    0.812 |                       0.812 |                   0.823 |                        0.823 |
| ('photométrique', 'brightness')  |                  0.111 |            0.445 |               0.109 |           0.143 |                0.576 |                          0.973 |                    0.963 |                       0.963 |                   0.96  |                        0.96  |
| ('photométrique', 'contrast')    |                  0.106 |            0.44  |               0.126 |           0.153 |                0.57  |                          0.973 |                    0.958 |                       0.958 |                   0.955 |                        0.955 |
| ('photométrique', 'gamma')       |                  0.078 |            0.57  |               0.116 |           0.124 |                0.807 |                          0.97  |                    0.94  |                       0.94  |                   0.849 |                        0.849 |
| ('photométrique', 'shading')     |                  0.12  |            0.411 |               0.122 |           0.146 |                0.541 |                          0.973 |                    0.943 |                       0.943 |                   0.942 |                        0.942 |
| ('photométrique', 'temperature') |                  0.114 |            0.397 |               0.139 |           0.188 |                0.676 |                          0.978 |                    0.978 |                       0.978 |                   0.978 |                        0.978 |


## Échangeabilité calib / test, éclairage d'origine (α = 0.1)

Fausses alarmes du seuil source sur les images normales du test. Au-delà de 2α, les images de calibration (train/good) ne sont pas échangeables avec celles du test.

| category   |   fpr | probleme   |
|:-----------|------:|:-----------|
| leather    | 0.781 | True       |
| carpet     | 0.5   | True       |
| wood       | 0.421 | True       |
| zipper     | 0.312 | True       |
| screw      | 0.195 | False      |
| grid       | 0.143 | False      |
| metal_nut  | 0.136 | False      |
| transistor | 0.133 | False      |
| bottle     | 0.1   | False      |
| pill       | 0.077 | False      |
| hazelnut   | 0.075 | False      |
| tile       | 0.03  | False      |
| capsule    | 0     | False      |
| cable      | 0     | False      |
| toothbrush | 0     | False      |


## B3 quand l'éclairage continue de dériver après la calibration

Images cibles prises au niveau a, test au niveau b. La garantie FPR ≤ α ne couvre pas ce cas.

|                  |   fpr |    f1 |
|:-----------------|------:|------:|
| ('b2b+b3', 1, 3) | 0.635 | 0.9   |
| ('b2b+b3', 1, 5) | 0.867 | 0.876 |
| ('b2b+b3', 3, 5) | 0.757 | 0.883 |
| ('b3', 1, 3)     | 0.88  | 0.874 |
| ('b3', 1, 5)     | 1     | 0.86  |
| ('b3', 3, 5)     | 0.984 | 0.86  |


## Analyse d'échecs de b2b+b3 (part des conditions par catégorie)

| category   |   auroc_degradee |   fausses_alarmes_hors_garantie |
|:-----------|-----------------:|--------------------------------:|
| bottle     |             0.07 |                            0.27 |
| cable      |             0.07 |                            0.13 |
| capsule    |             0.07 |                            0.07 |
| carpet     |             0    |                            0.53 |
| grid       |             0.73 |                            0.07 |
| hazelnut   |             0    |                            0    |
| leather    |             0    |                            0.53 |
| metal_nut  |             0    |                            0    |
| pill       |             0.07 |                            0    |
| screw      |             0.53 |                            0.6  |
| tile       |             0.93 |                            0    |
| toothbrush |             0    |                            0    |
| transistor |             0    |                            0.07 |
| wood       |             1    |                            0.93 |
| zipper     |             0.47 |                            0.33 |


Les 10 conditions où b2b+b3 perd le plus d'AUROC par rapport à vanilla :

|                             |   auroc_vanilla |   auroc_b2b_b3 |   fpr_b2b_b3 | auroc_degradee   | fausses_alarmes_hors_garantie   |   ecart |
|:----------------------------|----------------:|---------------:|-------------:|:-----------------|:--------------------------------|--------:|
| ('bottle', 'shading', 5)    |           0.86  |          0.613 |        0.1   | True             | False                           |  -0.247 |
| ('zipper', 'shading', 3)    |           0.812 |          0.684 |        0.094 | True             | False                           |  -0.128 |
| ('tile', 'brightness', 5)   |           0.995 |          0.911 |        0     | True             | False                           |  -0.084 |
| ('wood', 'shading', 5)      |           0.966 |          0.887 |        0.316 | True             | True                            |  -0.079 |
| ('zipper', 'brightness', 3) |           0.884 |          0.809 |        0.062 | True             | False                           |  -0.076 |
| ('tile', 'contrast', 5)     |           0.995 |          0.929 |        0     | True             | False                           |  -0.065 |
| ('zipper', 'contrast', 5)   |           0.818 |          0.754 |        0.375 | True             | True                            |  -0.064 |
| ('tile', 'shading', 5)      |           0.977 |          0.917 |        0     | True             | False                           |  -0.06  |
| ('grid', 'brightness', 5)   |           0.968 |          0.915 |        0.286 | True             | True                            |  -0.053 |
| ('zipper', 'contrast', 3)   |           0.926 |          0.877 |        0     | True             | False                           |  -0.049 |


## Comparaison : Reverse Distillation réduite (ResNet-18, CPU) vs PatchCore

| method   |   ('image_auroc', 'décalée') |   ('image_auroc', 'origine') |   ('au_pro', 'décalée') |   ('au_pro', 'origine') |   ('fpr', 'décalée') |   ('fpr', 'origine') |
|:---------|-----------------------------:|-----------------------------:|------------------------:|------------------------:|---------------------:|---------------------:|
| b2b+b3   |                        0.945 |                        0.975 |                   0.904 |                   0.912 |                0.197 |                0.195 |
| b3       |                        0.93  |                        0.977 |                   0.865 |                   0.928 |                0.271 |                0.249 |
| rd       |                        0.797 |                        0.82  |                   0.914 |                   0.925 |                0.16  |                0.089 |
| rd+b3    |                        0.797 |                        0.82  |                   0.914 |                   0.925 |                0.097 |                0.082 |
| vanilla  |                        0.93  |                        0.977 |                   0.865 |                   0.928 |                0.794 |                0.265 |


## Non réalisé

- MVTec AD 2 : données absentes (téléchargement sous licence, évaluation via serveur).
- Anomalies logiques : MVTec AD n'en contient pas (MVTec LOCO serait nécessaire).
- Méthode d'adaptation récente spécifique à la détection d'anomalies (ex. RoDA) : non réimplémentée.
