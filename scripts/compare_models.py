"""Comparer Random Forest et régression logistique en validation croisée."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

if __package__:
    from .pipeline import build_logistic_regression_pipeline, build_pipeline
else:
    from pipeline import build_logistic_regression_pipeline, build_pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "processed.cleveland.data"
DEFAULT_OUTPUT = BASE_DIR / "artifacts" / "model_comparison.json"
LOGISTIC_REPORT_DIR = "logistic_regression"
LOGISTIC_REPORT_VERSION = "lr-cleveland-report-v1"
TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42
CV_FOLDS = 5
CV_RANDOM_STATE = 42

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def compare_models(dataset_path=DATA_PATH, output_path=DEFAULT_OUTPUT):
    """Comparer les pipelines sur les mêmes plis du seul jeu d'entraînement.

    Le jeu de test réservé est isolé conformément au protocole du projet, mais
    n'est ni utilisé pour choisir le modèle ni inclus dans cette comparaison.
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Données introuvables : {dataset_path}")

    raw_bytes = dataset_path.read_bytes()
    df = pd.read_csv(dataset_path, header=None, names=COLUMNS, na_values="?")
    X = df.drop(columns=["num"])
    y = (df["num"] > 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )
    # Materialize once so both models see the exact same examples in each fold.
    folds = list(cv.split(X_train, y_train))
    models = {
        "RandomForestClassifier": (
            build_pipeline(),
            {"n_estimators": 100, "random_state": 42},
        ),
        "LogisticRegression": (
            build_logistic_regression_pipeline(),
            {"C": 1.0, "max_iter": 1000, "random_state": 42},
        ),
    }

    results = {}
    for model_name, (pipeline, parameters) in models.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=folds,
            scoring=SCORING,
            error_score="raise",
        )
        results[model_name] = {
            "parameters": parameters,
            "metrics": {
                metric: {
                    "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                    "std": round(float(scores[f"test_{metric}"].std()), 4),
                }
                for metric in SCORING
            },
        }

    # Final one-time evaluation of the logistic model on the reserved test set.
    # Its fixed parameters are not selected or changed using these results.
    logistic_pipeline = models["LogisticRegression"][0]
    logistic_pipeline.fit(X_train, y_train)
    prediction = logistic_pipeline.predict(X_test)
    positive_index = list(logistic_pipeline.named_steps["classifier"].classes_).index(1)
    positive_scores = logistic_pipeline.predict_proba(X_test)[:, positive_index]
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
    logistic_test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, prediction)), 4),
        "precision": round(float(precision_score(y_test, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, prediction, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4) if tn + fp else 0.0,
        "f1": round(float(f1_score(y_test, prediction, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, positive_scores)), 4),
    }
    logistic_confusion = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    logistic_cv = results["LogisticRegression"]["metrics"]
    logistic_parameters = models["LogisticRegression"][1]
    logistic_report = {
        "schema_version": 1,
        "model": "LogisticRegression",
        "model_version": LOGISTIC_REPORT_VERSION,
        "report_only": True,
        "pipeline_exported": False,
        "parameters": logistic_parameters,
        "dataset": "Cleveland",
        "dataset_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "features": list(X.columns),
        "target": {
            "name": "num",
            "definition": "0 si num == 0 ; 1 si num > 0",
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": SPLIT_RANDOM_STATE,
            "stratify": True,
        },
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "cv_folds": CV_FOLDS,
        "cv_random_state": CV_RANDOM_STATE,
        "cv_metrics": {name: values["mean"] for name, values in logistic_cv.items()},
        "cv_details": logistic_cv,
        "test_metrics": logistic_test_metrics,
        "confusion_matrix": logistic_confusion,
        "selection": "Paramètres fixes ; test réservé utilisé uniquement pour l'évaluation finale.",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    report = {
        "schema_version": 1,
        "dataset": "Cleveland",
        "dataset_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "split": {
            "test_size": TEST_SIZE,
            "random_state": SPLIT_RANDOM_STATE,
            "stratify": True,
            "train_samples": len(X_train),
            "test_samples": len(X) - len(X_train),
        },
        "cross_validation": {
            "folds": CV_FOLDS,
            "random_state": CV_RANDOM_STATE,
            "stratified": True,
            "metrics": results,
        },
        "final_test_evaluation": {
            "model_version": LOGISTIC_REPORT_VERSION,
            "test_samples": len(X_test),
            "metrics": logistic_test_metrics,
            "confusion_matrix": logistic_confusion,
        },
        "test_set_used_for_model_selection": False,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    logistic_report_dir = output_path.parent / LOGISTIC_REPORT_DIR
    logistic_report_dir.mkdir(parents=True, exist_ok=True)
    (logistic_report_dir / "metadata.json").write_text(
        json.dumps(logistic_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    test_evaluation = {
        "schema_version": 1,
        "model": "LogisticRegression",
        "model_version": LOGISTIC_REPORT_VERSION,
        "dataset": "Cleveland",
        "dataset_sha256": logistic_report["dataset_sha256"],
        "test_samples": len(X_test),
        "positive_class": "1 = présence de pathologie",
        "threshold": 0.5,
        "confusion_matrix": logistic_confusion,
        "metrics": logistic_test_metrics,
        "report_only": True,
    }
    (logistic_report_dir / "test_evaluation.json").write_text(
        json.dumps(test_evaluation, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    for model_name, model_result in results.items():
        summary = ", ".join(
            f"{name}={values['mean']:.4f} +/- {values['std']:.4f}"
            for name, values in model_result["metrics"].items()
        )
        print(f"{model_name}: {summary}")
    print("LogisticRegression test: " + ", ".join(
        f"{name}={value:.4f}" for name, value in logistic_test_metrics.items()
    ))
    print(f"Rapport écrit dans {output_path}")
    print(f"Rapport logistique écrit dans {logistic_report_dir}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Chemin du rapport JSON (défaut : {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    compare_models(output_path=args.output)


if __name__ == "__main__":
    main()
