"""Fit the team-approved logistic pipeline and publish a verified release.

Published CV/test reports must be reproduced; no parameter tuning on the test.
Run in the pinned Linux training image from the DATA-ML repository root.
"""
from pathlib import Path
import argparse
import tempfile

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from .export_release import ROOT, FEATURES, export_release, json_bytes, read_json
from .pipeline import build_logistic_regression_pipeline


def publish(version='lr-cleveland-v1'):
    output = ROOT / 'artifacts/releases'
    if (output / version).exists():
        raise FileExistsError('Release already exists; never overwrite')
    metadata = read_json((ROOT / 'artifacts/logistic_regression/metadata.json').read_bytes())
    report = read_json((ROOT / 'artifacts/logistic_regression/test_evaluation.json').read_bytes())
    frame = pd.read_csv(ROOT / 'data/raw/processed.cleveland.data', header=None,
                        names=FEATURES + ['num'], na_values='?')
    X, y = frame[FEATURES], (frame['num'] > 0).astype(int)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    pipeline = build_logistic_regression_pipeline()
    pipeline.fit(X_train, y_train)
    # Normalize provenance fields to the common immutable-release schema.
    metadata.update(model_version=version, report_only=False, pipeline_exported=True,
                    target={'name': 'num', 'definition': '0 if num == 0; 1 if num > 0'})
    for field, package in [('numpy_version', 'numpy'), ('scipy_version', 'scipy'),
                           ('sklearn_version', 'scikit-learn'), ('joblib_version', 'joblib')]:
        metadata[field] = metadata['versions'][package]
    report.update(model_version=version, report_only=False)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory)
        joblib.dump(pipeline, source / 'pipeline.joblib')
        (source / 'metadata.json').write_bytes(json_bytes(metadata))
        (source / 'test_evaluation.json').write_bytes(json_bytes(report))
        # Recompute CV on clones and test predictions from the saved bytes.
        return export_release(source, ROOT / 'data/raw/processed.cleveland.data', output, version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='lr-cleveland-v1')
    print(publish(parser.parse_args().version))
