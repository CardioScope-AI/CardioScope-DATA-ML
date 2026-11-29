
# Entrainement, optimisation et evaluation du SVM RBF

from pathlib import Path
import json
import platform
import hashlib

import pandas as pd
import joblib
import sklearn
import numpy as np
import scipy

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)


# 1. Chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "processed.cleveland.data"
ARTIFACT_DIR = ROOT / "artifacts" / "svm_rbf"


# 2. Noms des colonnes
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]


# 3. Groupes de variables
NUMERIC_FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


def main():

    # 4. Chargement du dataset
    df = pd.read_csv(
        DATA_PATH,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    # 5. Preparation de X et y
    X = df.drop(columns=["num"])
    y = (df["num"] > 0).astype(int)

    # 6. Separation entrainement et test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Entrainement :", X_train.shape)
    print("Test :", X_test.shape)

    # 7. Imputation
    numeric_imputer = SimpleImputer(
        strategy="median"
    )

    categorical_imputer = SimpleImputer(
        strategy="most_frequent"
    )

    # 8. Encodage
    categorical_encoder = OneHotEncoder(
        handle_unknown="ignore"
    )

    # 9. Standardisation
    scaler = StandardScaler(with_mean=False)

    # 10. Pipeline numerique
    numeric_pipeline = Pipeline([
        ("imputer", numeric_imputer)
    ])

    # 11. Pipeline categoriel
    categorical_pipeline = Pipeline([
        ("imputer", categorical_imputer),
        ("encoder", categorical_encoder)
    ])

    # 12. Combinaison des transformations
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    # 13. Pipeline complet du SVM RBF
    svm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("scaler", scaler),
        ("classifier", SVC(kernel="rbf"))
    ])

    # 14. Validation croisee stratifiee
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    folds = list(cv.split(X_train, y_train))

    # 15. Hyperparametres
    param_grid = {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": [0.001, 0.01, 0.1, 1]
    }

    # 16. Metriques de validation
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    # 17. Recherche des meilleurs hyperparametres
    grid_search = GridSearchCV(
        estimator=svm_pipeline,
        param_grid=param_grid,
        cv=folds,
        scoring=scoring,
        refit="f1",
        n_jobs=-1,
        error_score="raise"
    )

    # 18. Entrainement et optimisation
    grid_search.fit(X_train, y_train)

    # 19. Recuperation du meilleur modele
    best_model = grid_search.best_estimator_

    # 20. Resultats de validation croisee
    print("\nMeilleurs parametres :", grid_search.best_params_)
    print("Meilleur F1 CV :", grid_search.best_score_)

    cv_scores = {}

    for metric in scoring:

        mean = float(grid_search.cv_results_[
            f"mean_test_{metric}"
        ][grid_search.best_index_])

        std = float(grid_search.cv_results_[
            f"std_test_{metric}"
        ][grid_search.best_index_])

        cv_scores[metric] = {
            "mean": mean,
            "std": std
        }

        print(f"{metric} : {mean:.4f} +/- {std:.4f}")

    # 21. Creation du dossier des artefacts
    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 22. Sauvegarde du meilleur pipeline
    joblib.dump(
        best_model,
        ARTIFACT_DIR / "pipeline.joblib"
    )

    # 23. Metadonnees du modele
    metadata = {
        "model": "SVM",
        "kernel": "rbf",
        "dataset": "Cleveland",
        "dataset_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest(),
        "best_params": grid_search.best_params_,
        "param_grid": param_grid,
        "cv_folds": 5,
        "random_state": 42,
        "shuffle": True,
        "stratified": True,
        "selection_metric": "f1",
        "test_size": 0.20,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "cv_scores": cv_scores,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__
        }
    }

    # 24. Sauvegarde des metadonnees
    with open(
        ARTIFACT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4, allow_nan=False)

    # 25. Predictions sur le test reserve
    y_pred = best_model.predict(X_test)
    y_scores = best_model.decision_function(X_test)

    # 26. Matrice de confusion
    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    # 27. Evaluation finale
    test_results = {
        "model": "SVM RBF",
        "test_samples": len(X_test),
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_scores)
        ),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)]
        ]
    }

    # 28. Sauvegarde des resultats du test
    with open(
        ARTIFACT_DIR / "test_evaluation.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(test_results, f, indent=4, allow_nan=False)

    # 29. Affichage des resultats finaux
    print("\nResultats du test :")
    print(json.dumps(test_results, indent=4))

    print("\nArtefacts sauvegardes dans :", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
