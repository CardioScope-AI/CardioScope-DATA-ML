# CardioScope · Data / ML

Dataset, préparation des données, entraînement et évaluation du futur modèle. Le notebook charge les données locales et prépare la séparation. Le pipeline est construit séparément dans `scripts/pipeline.py`. Aucun entraînement ni téléchargement ne se déclenche automatiquement.

## Modèle actif : régression logistique

L’équipe a retenu la régression logistique. `python -m scripts.train_logistic_release`
entraîne le pipeline sur les 242 profils réservés à l’entraînement et publie
`artifacts/releases/lr-cleveland-v1` après vérification des scores CV/test publiés.
Exécuter dans l’environnement Linux épinglé. Le script refuse toute réécriture
d’une release existante. Transférer le dossier complet, incluant le joblib hors Git,
pour déployer ; voir [la procédure APP](../CardioScope-APP/docs/modele-actif-logistique.md).

## Expérience XGBoost

Les rapports SVM et logistique peuvent être publiés pour l’interface sans
inventer d’artefact de modèle : `python -m scripts.export_comparison_reports --kind svm_rbf`
et `python -m scripts.export_comparison_reports --kind logistic_regression`.
Les bundles immuables sont dans `artifacts/comparisons/`. La logistique conserve
ses seuls scores CV ; aucun score test n’est calculé par cette publication.

Le [guide XGBoost](docs/xgboost.md) décrit l’entraînement et l’évaluation séparés :
`python -m scripts.train_xgboost`. Les exports sont écrits dans `artifacts/xgboost/`.
Le Random Forest et sa release restent inchangés ; aucun modèle XGBoost n’est
automatiquement déployé dans le backend.
L’exporteur accepte aussi `--source artifacts/xgboost --version xgb-cleveland-v1`.
Cette release vérifiée est consultable dans le catalogue API sans servir de prédicteur.

## Releases du modèle (DATA-ML #22)

La commande `python -m scripts.export_release --version rf-cleveland-v1` vérifie
les exports de travail puis publie une copie immuable avec manifeste SHA-256 dans
`artifacts/releases/<version>`. Voir [le guide Docker, publication et retour arrière](docs/releases-modele.md).
Les JSON sont suivis par Git ; le modèle joblib doit être distribué séparément.

Pour vérifier après transfert que tous les fichiers appartiennent bien à la même
release, utiliser [le vérificateur DATA-ML #21](docs/verification-artefacts.md) :
`python -m scripts.verify_release --release artifacts/releases/rf-cleveland-v1`.

## Limites et usage du modèle (DATA-ML #20)

Lire la [fiche des limites du modèle](docs/limites-modele.md) avant de présenter
ses résultats. Le démonstrateur est destiné à l’administrateur sur des profils
fictifs : la classe prédite n’est ni un diagnostic ni un risque à 5 ou 10 ans.
La fiche distingue les scores rapportés, les erreurs possibles, les limites du
dataset et les validations encore absentes.

## Source du dataset
[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), sous-ensemble Cleveland : fichier `processed.cleveland.data`, 303 observations, 13 variables explicatives et cible `num`. La collection contient quatre bases ; sélectionner explicitement Cleveland. Source officielle : https://archive.ics.uci.edu/static/public/45/heart+disease.zip ; citer UCI et respecter la licence affichée sur sa fiche.

Prévoir la gestion des valeurs `?` et la séparation apprentissage/test avant ajustement des transformations. `scripts/train.py` entraîne le Random Forest. L'évaluation sur le test réservé reste une tâche séparée.

## Organisation prévue
- `data/` : données téléchargées localement, ignorées par Git.
- `notebooks/` : exploration et expériences.
- `scripts/` : futurs scripts de préparation, entraînement et export.
- `artifacts/pipeline.joblib` : futur pipeline complet (prétraitement + estimateur), ignoré par Git. Conserver le dossier artifacts même sans modèle.

`artifacts/metadata.json` enregistre les 13 variables, la définition de la cible et les versions utilisées. Aligner les versions du backend et du ML : Python `3.13.7`, scikit-learn `1.6.1`, joblib `1.4.2`, NumPy `2.2.6`, SciPy `1.15.3`. Ne pas changer une seule des deux piles sans réexport et validation.

## Environnement Docker ML séparé
Depuis ce dépôt, mêmes commandes sous Windows et Linux :
```text
docker build -t cardioscope-ml:dev .
docker run --rm -it -p 127.0.0.1:8888:8888 --mount "type=bind,source=.,target=/workspace" cardioscope-ml:dev
```
Ouvrir l’URL Jupyter avec le jeton imprimé dans le terminal. Cette image n’est pas démarrée par Compose.

`scripts/train.py` est opérationnel. Il entraîne le Random Forest sur les données d'entraînement, calcule les scores par validation croisée, puis écrit `artifacts/pipeline.joblib` et `artifacts/metadata.json`. Le test réservé n'entre pas dans ces scores. La commande d'entraînement séparée est :
```text
docker run --rm --mount "type=bind,source=.,target=/workspace" cardioscope-ml:dev python scripts/train.py
```
Compose monte le dossier `artifacts` en lecture seule dans le backend à `/models`; redémarrer le backend après export. Ne pas charger de fichier joblib non fiable.

## Comparaison Random Forest et régression logistique

`scripts/compare_models.py` compare les deux classifieurs sur les mêmes plis de
validation croisée stratifiée, à partir des 242 profils d'entraînement. Le
prétraitement est appris à l'intérieur de chaque pli. La régression logistique
impute et standardise les variables numériques, impute et encode les catégories,
puis utilise `LogisticRegression(max_iter=1000, random_state=42)`. Les moyennes
et écarts-types d'accuracy, précision, rappel, F1 et ROC-AUC sont enregistrés dans
`artifacts/model_comparison.json`. Après cette comparaison CV, le script ajuste
la régression logistique aux réglages fixes sur les 242 profils d'entraînement
et l'évalue une seule fois sur les 61 profils réservés. Le rapport est publié
dans `artifacts/logistic_regression/metadata.json` et
`artifacts/logistic_regression/test_evaluation.json`, sous la version
`lr-cleveland-report-v1`. Aucun pipeline logistique n'est exporté et le script
ne remplace pas le Random Forest chargé par le backend. Le test final ne sert
pas à régler ou choisir les paramètres. Pour lancer la comparaison dans Docker :

```text
docker run --rm --mount "type=bind,source=.,target=/workspace" cardioscope-ml:dev python scripts/compare_models.py
```

L'expérience SVM avec noyau RBF est décrite dans le
[guide technique SVM RBF](docs/svm-rbf.md). Elle conserve un artefact distinct
et ne remplace pas le Random Forest de l'application.

## Audit des données et Définition de la cible (Carte 02)

- **Source** : UCI Machine Learning Repository - Heart Disease (Cleveland). Fichier brut `processed.cleveland.data` (récupéré le 11/11/2026).
- **Dimensions auditées** : 303 observations et 13 variables explicatives d'entrée (X).
- **Contrôle qualité** :
  - **Doublons** : 0 doublon strict.
  - **Valeurs manquantes** : 6 valeurs manquantes au total encodées par `?` dans la source, détectées sur `ca` (4 valeurs) et `thal` (2 valeurs). L'imputation sera gérée dans le pipeline ML pour éviter les fuites de données.
- **Définition de la cible binaire (y)** :
  - La cible d'origine `num` prend ses valeurs dans {0, 1, 2, 3, 4}.
  - **Classe 0 (Absence de pathologie)** : `num == 0` -> **164 patients (54.1 %)**.
  - **Classe 1 (Présence de pathologie)** : `num > 0` -> **139 patients (45.9 %)**.
  - La distribution est équilibrée.

## Séparation entraînement / test (Carte 04)

Exécuter `notebooks/01_eda.ipynb` dans l’ordre, après avoir placé le fichier source dans `data/raw/processed.cleveland.data`. Le chemin de lecture est relatif au dossier `notebooks/`.

- Séparation conjointe de `X` et `y` avec `train_test_split` : 80 % entraînement, 20 % test, `stratify=y`, `random_state=42`.
- Pour les 303 observations Cleveland : 242 observations d’entraînement et 61 de test.
- Le notebook affiche les effectifs et proportions des classes et vérifie l’absence de chevauchement ainsi que l’alignement entre entrées et cibles.
- Aucune transformation n’est ajustée avant la séparation. Les valeurs manquantes seront traitées par le pipeline ajusté sur l’entraînement ; le test est réservé à l’évaluation finale.

## Construction du pipeline (Carte 05)

`scripts/pipeline.py` expose `build_pipeline(estimator=None)` : chaque appel construit un pipeline neuf et non ajusté. Le notebook reste consacré à l’exploration et à la séparation entraînement/test.

- Numériques : `age`, `trestbps`, `chol`, `thalach`, `oldpeak` ; imputation médiane, sans standardisation (inutile pour les arbres de Random Forest).
- Catégorielles : `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal` ; imputation par le mode puis `OneHotEncoder(handle_unknown="ignore")`. Le traitement catégoriel de `ca` est un choix initial à comparer pendant la validation.
- Entrée : DataFrame avec les 13 noms de colonnes UCI et leurs codes originaux ; valeurs manquantes sous forme de NaN. `num` est exclu des entrées. La validation des champs API reste une responsabilité du backend.
- Estimateur retenu : `RandomForestClassifier(n_estimators=100, random_state=42)`, remplaçable via l'argument `estimator`. Les hyperparamètres sont initiaux ; leur sélection et l’évaluation relèvent de la tâche d’entraînement.
- Entraînement ultérieur : `pipeline.fit(X_train, y_train)` uniquement. Le prétraitement est ainsi ajusté dans le pipeline sans utiliser le test. Pour la sélection du modèle, passer le pipeline complet à la validation croisée sur l'entraînement.
- Aucun ajustement ni export à l'import du module ou lors de sa construction. `scripts/train.py` est opérationnel : il ajuste le pipeline sur l'entraînement, exporte `artifacts/pipeline.joblib` et écrit `artifacts/metadata.json`. Le test reste réservé à l'évaluation finale.

## Évaluation finale sur le test réservé (tâche 7)

Le pipeline Random Forest enregistré dans `artifacts/pipeline.joblib` a été évalué avec `scripts/evaluate.py` sur les 61 profils de test réservés. Ces profils n’ont pas été utilisés pour entraîner le modèle. La séparation des données reproduit celle de `scripts/train.py` : `test_size=0.20`, `random_state=42` et `stratify=y`.

| Mesure | Résultat |
| --- | ---: |
| Accuracy | 0,8689 |
| Précision (classe 1) | 0,8125 |
| Recall / sensibilité (classe 1) | 0,9286 |
| Spécificité (classe 0) | 0,8182 |
| F1 (classe 1) | 0,8667 |
| ROC-AUC | 0,9421 |

Matrice de confusion : les lignes représentent les classes réelles et les colonnes les classes prédites.

| Classe réelle | Prédite 0 | Prédite 1 |
| --- | ---: | ---: |
| 0 — absence | 27 | 6 |
| 1 — présence | 2 | 26 |

Le rapport actuel décrit 53 profils correctement classés sur 61, avec 6 faux positifs et 2 faux négatifs. Il a été régénéré avec le modèle sauvegardé le 20 novembre 2026, sans réentraînement, après détection d’un ancien rapport incompatible (54/61). Les valeurs décrivent ce fichier local, pas automatiquement tout modèle déployé. Le test réservé ne doit pas servir à choisir de nouveaux réglages. Voir la [fiche des limites](docs/limites-modele.md) et le [guide des releases](docs/releases-modele.md).
