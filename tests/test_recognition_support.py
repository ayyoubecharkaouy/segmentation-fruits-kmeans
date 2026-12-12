"""Contrat de distance des indices et abstention hors du support appris."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from balanced_recognition import COLUMNS, GEOMETRY, COLOUR, balance_feature_families, make_balanced_classifier
from recognition_support import support_envelopes, support_evidence, guard_detections, guard_uploaded_prediction


class BalancedFeaturesTests(unittest.TestCase):
    def test_family_dimension_does_not_decide_its_distance_weight(self):
        weights = (.2, .5, .3)
        transformed = balance_feature_families(np.ones((1, 189)), weights)[0]
        groups = [{i for i, col in enumerate(COLUMNS) if col in GEOMETRY},
                  {i for i, col in enumerate(COLUMNS) if col in COLOUR}]
        groups.append(set(range(189)) - groups[0] - groups[1])
        for indices, expected in zip(groups, weights):
            self.assertAlmostEqual(float(np.square(transformed[sorted(indices)]).sum()), expected)

    def test_zero_texture_weight_and_invalid_weights(self):
        values = balance_feature_families(np.ones((2, 189)), (.5, .5, 0))
        texture = [i for i, col in enumerate(COLUMNS) if col not in GEOMETRY | COLOUR]
        np.testing.assert_array_equal(values[:, texture], 0)
        for weights in ((1, 1, 1), (-1, 1, 1), (1, 0), (np.nan, 0, 1)):
            with self.assertRaises(ValueError):
                balance_feature_families(np.ones((2, 189)), weights)

    def test_serialized_pipeline_preserves_predictions(self):
        values = np.random.default_rng(42).normal(size=(18, 733))
        labels = np.repeat(['pomme', 'banane', 'poivron'], 6)
        model = make_balanced_classifier(weights=(1/3, 1/3, 1/3)).fit(values, labels)
        stream = io.BytesIO()
        joblib.dump(model, stream)
        stream.seek(0)
        restored = joblib.load(stream)
        np.testing.assert_allclose(restored.predict_proba(values), model.predict_proba(values))


class SupportAbstentionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0, 0], [0, .1], [.1, 0], [.1, .1],
                           [2, 2], [2, 2.1], [2.1, 2], [2.1, 2.1]])
        self.labels = np.array(['pomme'] * 4 + ['banane'] * 4)
        self.model = Pipeline([('scale', StandardScaler()),
                               ('classifier', SVC(kernel='rbf', gamma=1, probability=True, random_state=42))])
        self.model.fit(self.x, self.labels)

    def test_learning_support_is_accepted_and_distant_region_is_rejected(self):
        classifier = self.model[-1]
        # Use actual supports, in the original feature space.
        query = self.model[:-1].inverse_transform(classifier.support_vectors_[:1])
        label = str(classifier.classes_[0])
        evidence = support_evidence(self.model, np.vstack([query, [1e6, -1e6]]), [label, label])
        self.assertTrue(evidence[0]['supported'])
        self.assertFalse(evidence[1]['supported'])

    def test_high_score_is_not_a_reason_to_keep_unsupported_category(self):
        original = dict(label='poivron', score=.99)
        # The learnt classes in this fixture are apple and banana.
        original['label'] = str(self.model[-1].classes_[0])
        result = guard_detections(self.model, np.array([[1e6, -1e6]]), [original])[0]
        self.assertEqual(result['label'], 'indetermine')
        self.assertEqual(result['recognition_status'], 'outside_training_support')
        self.assertEqual(result['candidate_label'], original['label'])
        self.assertEqual(result['score'], .99)
        self.assertNotIn('training_support', original)

    def test_envelope_uses_training_data_and_does_not_change_with_queries(self):
        before = {c: e['threshold'] for c, e in support_envelopes(self.model).items()}
        support_evidence(self.model, np.array([[100, 100], [-100, -100]]), ['pomme', 'banane'])
        self.assertEqual(before, {c: e['threshold'] for c, e in support_envelopes(self.model).items()})

    def test_empty_and_misaligned_predictions(self):
        self.assertEqual(guard_detections(self.model, np.empty((0, 2)), []), [])
        with self.assertRaises(ValueError):
            guard_detections(self.model, self.x, [])

    def test_uploaded_guard_checks_the_selected_mask_not_its_rectangle(self):
        rgb = np.zeros((10, 20, 3), np.float32)
        masks = [np.zeros((10, 20), bool), np.eye(10, 20, dtype=bool)]
        detections = [dict(label='pomme', proposal_index=1)]
        result = dict(detections=detections, processing_size=[20, 10],
                      localisation='universal_kmeans_objectness_v1')
        bundle = dict(estimator=self.model, localisation_parameters={})
        with patch('recognition_support.load_photo', return_value=(None, rgb)), \
                patch('recognition_support.universal_proposals', return_value=masks), \
                patch('recognition_support.extract_features', return_value=np.ones(733)) as extract, \
                patch('recognition_support.guard_detections', return_value=[dict(label='indetermine')]):
            guarded = guard_uploaded_prediction('unused', bundle, result)
        np.testing.assert_array_equal(extract.call_args.args[1], masks[1])
        self.assertEqual(guarded['classes_presentes'], [])
        self.assertEqual(guarded['unrecognized_regions'], 1)
        self.assertEqual(result['detections'][0]['label'], 'pomme')


if __name__ == '__main__':
    unittest.main()
