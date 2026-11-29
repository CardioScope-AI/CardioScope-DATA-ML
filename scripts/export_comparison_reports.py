"""Publish report-only cards without inventing a model artifact or test scores."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
KEYS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'specificity']


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Invalid reported score')
    return float(value)


def build_card(kind, metadata, report, dataset_hash):
    if metadata['dataset'] != 'Cleveland' or metadata['dataset_sha256'] != dataset_hash:
        raise ValueError('Dataset provenance mismatch')
    limitations = ['Démonstrateur pédagogique ; profils fictifs uniquement, sans validation clinique externe.',
                   'Fiche issue des rapports publiés par l’équipe ; aucun pipeline sauvegardé n’est associé à cette fiche.',
                   'La classe prédite ne représente pas un risque à 5 ou 10 ans.']
    if kind == 'svm_rbf':
        if (metadata['model'] != 'SVM' or metadata['kernel'] != 'rbf'
                or metadata['train_samples'] != 242 or metadata['test_samples'] != 61
                or metadata['test_size'] != .2 or metadata['random_state'] != 42
                or metadata['cv_folds'] != 5 or metadata['shuffle'] is not True or metadata['stratified'] is not True
                or report['test_samples'] != 61):
            raise ValueError('SVM protocol mismatch')
        cv = {key: score(metadata['cv_scores'][key]['mean']) for key in KEYS[:-1]}
        cv['specificity'] = None
        test = {key: score(report[key]) for key in KEYS}
        matrix = report['confusion_matrix']
        if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
            raise ValueError('Invalid matrix shape')
        tn, fp, fn, tp = [count for row in matrix for count in row]
        if any(type(count) is not int or count < 0 for count in [tn, fp, fn, tp]) or tn+fp+fn+tp != 61:
            raise ValueError('Invalid matrix counts')
        derived = dict(accuracy=(tn+tp)/61, precision=tp/(tp+fp), recall=tp/(tp+fn),
                       specificity=tn/(tn+fp), f1=2*tp/(2*tp+fp+fn))
        if any(not math.isclose(test[key], value, abs_tol=0.00005) for key, value in derived.items()):
            raise ValueError('Scores disagree with confusion matrix')
        confusion = dict(zip(['true_negative', 'false_positive', 'false_negative', 'true_positive'], [tn, fp, fn, tp]))
        name, version = 'SVC', 'svm-rbf-cleveland-report-v1'
        limitations.append('Les hyperparamètres SVM ont été sélectionnés sur ces mêmes plis CV : les scores CV de sélection peuvent être optimistes et ne sont pas une validation imbriquée.')
    elif kind == 'logistic_regression':
        if (metadata['model'] != 'LogisticRegression' or metadata['features'] != FEATURES
                or metadata['split'] != dict(test_size=.2, random_state=42, stratify=True)
                or metadata['train_samples'] != 242 or metadata['test_samples'] != 61
                or metadata['cv_folds'] != 5 or metadata['cv_random_state'] != 42
                or report['dataset_sha256'] != dataset_hash or report['dataset'] != 'Cleveland'
                or report['model'] != 'LogisticRegression' or report['test_samples'] != 61
                or report['threshold'] != .5):
            raise ValueError('Logistic regression protocol mismatch')
        cv = {key: score(metadata['cv_metrics'][key]) for key in KEYS[:-1]}
        cv['specificity'] = None
        test = {key: score(report['metrics'][key]) for key in KEYS}
        confusion = report['confusion_matrix']
        tn, fp, fn, tp = [confusion[key] for key in ['true_negative', 'false_positive', 'false_negative', 'true_positive']]
        if any(type(count) is not int or count < 0 for count in [tn, fp, fn, tp]) or tn+fp+fn+tp != 61:
            raise ValueError('Invalid matrix counts')
        derived = dict(accuracy=(tn+tp)/61, precision=tp/(tp+fp), recall=tp/(tp+fn),
                       specificity=tn/(tn+fp), f1=2*tp/(2*tp+fp+fn))
        if (metadata['test_metrics'] != report['metrics'] or metadata['confusion_matrix'] != confusion
                or any(not math.isclose(test[key], value, abs_tol=.00005) for key, value in derived.items())):
            raise ValueError('Scores disagree with confusion matrix or metadata')
        name, version = 'LogisticRegression', 'lr-cleveland-report-v2'
    else:
        raise ValueError('Unknown report kind')
    return dict(schema_version=1, model_version=version, artifact_sha256=None, model_name=name,
                dataset='UCI Heart Disease / Cleveland', features=FEATURES,
                target={'0': 'absence', '1': 'présence'}, evidence_kind='evaluation_report',
                evaluation=dict(train_samples=242, test_samples=61, cv_folds=5, cv_metrics=cv,
                                test_metrics=test, confusion_matrix=confusion), limitations=limitations)


def publish(kind, output, model_version=None):
    paths = ({'metadata.json': ROOT/'artifacts/svm_rbf/metadata.json',
              'evaluation.json': ROOT/'artifacts/svm_rbf/test_evaluation.json'} if kind == 'svm_rbf'
             else {'metadata.json': ROOT/'artifacts/logistic_regression/metadata.json',
                   'evaluation.json': ROOT/'artifacts/logistic_regression/test_evaluation.json'})
    snapshots = {name: path.read_bytes() for name, path in paths.items()}
    dataset_hash = hashlib.sha256((ROOT/'data/raw/processed.cleveland.data').read_bytes()).hexdigest()
    card = build_card(kind, json.loads(snapshots['metadata.json']),
                      json.loads(snapshots['evaluation.json']) if 'evaluation.json' in snapshots else None, dataset_hash)
    if model_version is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', model_version):
            raise ValueError('Invalid report version')
        card['model_version'] = model_version
    snapshots['card.json'] = json_bytes(card)
    manifest = dict(schema_version=1, evidence_kind='evaluation_report',
                    model_version=card['model_version'], dataset_sha256=dataset_hash,
                    files={name: hashlib.sha256(data).hexdigest() for name, data in snapshots.items()})
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output/card['model_version']
    if destination.exists():
        raise FileExistsError('Report version exists; never overwrite')
    staging = Path(tempfile.mkdtemp(prefix='.report-', dir=output))
    try:
        for name, data in snapshots.items():
            (staging/name).write_bytes(data)
        (staging/'report.json').write_bytes(json_bytes(manifest))
        lock = output/('.' + card['model_version'] + '.lock')
        with lock.open('x'):
            pass
        try:
            if destination.exists():
                raise FileExistsError('Report version exists')
            staging.rename(destination)
        finally:
            lock.unlink()
    finally:
        if staging.exists() and staging.resolve().parent == output and staging.name.startswith('.report-'):
            shutil.rmtree(staging)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True, choices=['svm_rbf', 'logistic_regression'])
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/comparisons')
    parser.add_argument('--version', help='Nouvelle version immuable ; ne jamais écraser un bundle publié')
    args = parser.parse_args()
    print(publish(args.kind, args.output, args.version))
