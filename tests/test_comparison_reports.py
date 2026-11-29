import json
import tempfile
import unittest

from scripts.export_comparison_reports import ROOT, build_card, publish


class ComparisonReportTests(unittest.TestCase):
    def test_logistic_published_scores_and_consistency(self):
        data = json.loads((ROOT/'artifacts/logistic_regression/metadata.json').read_text())
        report = json.loads((ROOT/'artifacts/logistic_regression/test_evaluation.json').read_text())
        card = build_card('logistic_regression', data, report, data['dataset_sha256'])
        self.assertIsNone(card['artifact_sha256'])
        self.assertEqual(card['evaluation']['test_metrics']['accuracy'], .8852)
        self.assertEqual(card['evaluation']['confusion_matrix']['true_positive'], 26)
        self.assertEqual(card['evaluation']['cv_metrics']['accuracy'], .8471)
        with self.assertRaises(ValueError):
            build_card('logistic_regression', data, report, '0'*64)
        report['metrics']['accuracy'] = 1.0
        with self.assertRaises(ValueError):
            build_card('logistic_regression', data, report, data['dataset_sha256'])

    def test_svm_report_publication_is_immutable_and_incoherence_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = publish('svm_rbf', directory)
            self.assertTrue((path/'report.json').is_file())
            with self.assertRaises(FileExistsError):
                publish('svm_rbf', directory)
        metadata = json.loads((ROOT/'artifacts/svm_rbf/metadata.json').read_text())
        report = json.loads((ROOT/'artifacts/svm_rbf/test_evaluation.json').read_text())
        report['accuracy'] = 1.0
        with self.assertRaises(ValueError):
            build_card('svm_rbf', metadata, report, metadata['dataset_sha256'])
