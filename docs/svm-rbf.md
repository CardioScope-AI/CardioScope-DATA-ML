# Expérience SVM avec noyau RBF

Cette expérience entraîne un classifieur SVM (Support Vector Machine) avec un
noyau RBF (Radial Basis Function) sur le sous-ensemble Cleveland du jeu UCI
Heart Disease. Elle complète les expériences Random Forest et régression
logistique ; elle ne remplace pas le pipeline Random Forest utilisé par
l'application.

## Données et cible

- Fichier local : `data/raw/processed.cleveland.data`.
- Source : UCI Heart Disease, sous-ensemble Cleveland, 303 observations.
- Entrées : les 13 variables du jeu, sans `num`.
- Cible binaire : `0` si `num == 0`, sinon `1`.
- Les `?` de la source sont lus comme valeurs manquantes.
- Séparation : 80 % apprentissage et 20 % test, `random_state=42`,
  stratification par classe. Sur ce fichier : 242 profils d'apprentissage,
  61 profils de test.

## Préparation et entraînement

Le code se trouve dans `scripts/train_svm_rbf.py`. Le pipeline applique les
étapes suivantes à l'intérieur de chaque pli de validation :

1. imputation médiane des variables numériques (`age`, `trestbps`, `chol`,
   `thalach`, `oldpeak`) ;
2. imputation par la valeur la plus fréquente des variables catégorielles ;
3. encodage one-hot des variables catégorielles avec prise en charge des
   catégories inconnues ;
4. standardisation des colonnes transformées avec `StandardScaler(with_mean=False)`
   pour conserver la compatibilité avec les matrices creuses ;
5. classification `SVC(kernel="rbf")`.

La recherche utilise `GridSearchCV` et une validation croisée stratifiée à
cinq plis sur les seuls 242 profils d'apprentissage, avec `random_state=42`.
La grille teste `C` dans `{0.1, 1, 10, 100}` et `gamma` dans
`{0.001, 0.01, 0.1, 1}`. Le meilleur candidat est sélectionné selon le F1.
`GridSearchCV` réajuste le meilleur pipeline sur toutes les données
d'apprentissage avant son export.

## Exécution

Depuis la racine du dépôt DATA-ML, avec son environnement virtuel et le fichier
de données présents :

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\train_svm_rbf.py"
```

Le script écrit le pipeline sérialisé et deux rapports dans
`artifacts/svm_rbf/` :

- `pipeline.joblib` : prétraitement ajusté et classifieur SVM ;
- `metadata.json` : empreinte du dataset, grille, paramètres retenus,
  protocole CV, scores et versions logicielles ;
- `test_evaluation.json` : résultats sur le test réservé.

Ces fichiers d'artefacts sont générés localement et ne doivent pas être ajoutés
à Git. Ne pas charger de fichier Joblib provenant d'une source non fiable.

## Résultats enregistrés

Les métadonnées locales indiquent `C=100`, `gamma=0.001`, sélection selon le
F1, et scikit-learn 1.6.1. Les scores CV du meilleur candidat sont :

| Mesure | Moyenne CV | Écart-type entre plis |
| --- | ---: | ---: |
| Accuracy | 0,8307 | 0,0294 |
| Précision | 0,8441 | 0,0276 |
| Rappel | 0,7743 | 0,0823 |
| F1 | 0,8050 | 0,0467 |
| ROC-AUC | 0,8914 | 0,0198 |

Les résultats du test réservé de 61 profils sont :

| Mesure | Résultat |
| --- | ---: |
| Accuracy | 0,8361 |
| Précision | 0,8000 |
| Rappel / sensibilité | 0,8571 |
| Spécificité | 0,8182 |
| F1 | 0,8276 |
| ROC-AUC | 0,9513 |

Matrice de confusion (lignes : classe réelle 0/1 ; colonnes : classe prédite 0/1) :

| Classe réelle | Prédite 0 | Prédite 1 |
| --- | ---: | ---: |
| 0 — absence | 27 | 6 |
| 1 — présence | 4 | 24 |

Sur cet échantillon, le SVM classe correctement 51 profils sur 61. Ces mesures
décrivent uniquement ce découpage du jeu Cleveland ; elles ne démontrent pas
une performance clinique ni une supériorité générale sur les autres modèles.
Le jeu test ne doit pas servir à choisir les hyperparamètres.

## Vérification locale effectuée le 29 novembre 2026

Le pipeline Joblib a été chargé depuis le dépôt, puis utilisé pour recalculer
les prédictions du même découpage stratifié (seed 42). Le hachage SHA-256 des
données correspond aux métadonnées. Les 61 prédictions ont été produites ; la
matrice de confusion et les six mesures recalculées correspondent à
`test_evaluation.json`. La vérification n'a écrit aucun rapport.

Le contrôle utilise l'environnement virtuel local Windows. Une récupération
GitHub récente n'a pas pu être vérifiée pendant cette rédaction, car la
connexion à `github.com:443` a échoué.
