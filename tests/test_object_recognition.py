"""Régions complètes, rejet des fragments et invariance de la prédiction."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from object_recognition import (complete_proposals, detections_from_objects, clip_standardized,
                                predict_object_photo, SOURCE_SHA256)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_object_recognition import selection_key


class ClassifierFixture:
    classes_ = np.array(['banane', 'poivron', 'pomme'])

    def predict_proba(self, values):
        return np.array([[.05, .05, .9], [.02, .96, .02]])[:len(values)]


class ObjectnessFixture:
    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.tile([.1, .9], (len(values), 1))


class CompleteObjectTests(unittest.TestCase):
    def fixture_bundle(self):
        return dict(estimator=ClassifierFixture(), objectness_estimator=ObjectnessFixture(),
                    objectness_columns=[0], min_score=.45, object_threshold=.6, rank_area_power=.5,
                    object_source_sha256=SOURCE_SHA256, protocol_sha256='fixture')

    def test_complete_object_suppresses_a_confident_internal_fragment(self):
        whole = np.zeros((70, 100), bool)
        whole[10:60, 10:60] = True
        fragment = np.zeros_like(whole)
        fragment[20:30, 20:30] = True
        result = detections_from_objects(self.fixture_bundle(), [whole, fragment], np.zeros((2, 733)))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['label'], 'pomme')
        self.assertEqual(result[0]['proposal_index'], 0)

    def test_disjoint_objects_are_not_removed_due_to_different_areas(self):
        first = np.zeros((70, 100), bool)
        first[10:60, 10:60] = True
        second = np.zeros_like(first)
        second[30:50, 70:90] = True
        result = detections_from_objects(self.fixture_bundle(), [first, second], np.zeros((2, 733)))
        self.assertEqual({d['proposal_index'] for d in result}, {0, 1})

    def test_low_objectness_cannot_be_rescued_by_area(self):
        bundle = self.fixture_bundle()
        class Rejector:
            classes_ = np.array([0, 1])
            def predict_proba(self, values):
                return np.tile([.95, .05], (len(values), 1))
        bundle['objectness_estimator'] = Rejector()
        self.assertEqual(detections_from_objects(bundle, [np.ones((70, 100), bool)], np.zeros((1, 733))), [])

    def test_touching_colours_have_complete_candidates_without_background_routing(self):
        yy, xx = np.ogrid[:100, :160]
        first = (xx - 53)**2 + (yy - 50)**2 <= 28**2
        second = ((xx - 105) / 38)**2 + ((yy - 50) / 20)**2 <= 1
        rgb = np.ones((100, 160, 3), np.float32)
        rgb[first] = [.85, .1, .1]
        rgb[second] = [.95, .85, .05]
        with patch('region_recognition.uniform_border', side_effect=AssertionError('Routage par type de fond')):
            candidates = complete_proposals(rgb)
        for reference in (first, second):
            best = max(np.count_nonzero(m & reference) / np.count_nonzero(m | reference) for m in candidates)
            self.assertGreater(best, .7)

    def test_complete_only_family_does_not_restore_colour_fragments(self):
        yy, xx = np.ogrid[:80, :100]
        target = (yy - 40)**2 + (xx - 50)**2 <= 25**2
        rgb = np.ones((80, 100, 3), np.float32)
        rgb[target] = [.9, .1, .1]
        with patch('object_recognition.universal_proposals', side_effect=AssertionError('Fragments de couleur')):
            masks = complete_proposals(rgb, family='complete')
        self.assertEqual(len(masks), 1)
        self.assertGreater(np.count_nonzero(masks[0] & target) / np.count_nonzero(masks[0] | target), .9)

    def test_empty_scene_does_not_invent_an_object(self):
        self.assertEqual(complete_proposals(np.ones((80, 100, 3), np.float32), family='complete'), [])

    def test_clipping_bounds_near_constant_features_and_preserves_finite_values(self):
        source = np.array([[-1e9, -2, 0, 3, 1e9]])
        np.testing.assert_array_equal(clip_standardized(source), [[-4, -2, 0, 3, 4]])
        self.assertEqual(source[0, 0], -1e9)

    def test_prediction_does_not_read_annotations_or_the_uploaded_filename(self):
        mask = np.zeros((70, 100), bool)
        mask[15:55, 20:60] = True
        bundle = self.fixture_bundle()
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / 'pomme.jpg', Path(temporary) / 'autre_nom.png'
            image = Image.new('RGB', (100, 70), 'white')
            ImageDraw.Draw(image).ellipse((20, 15, 60, 55), fill='red')
            image.save(first, format='PNG')
            second.write_bytes(first.read_bytes())
            with patch('object_recognition.complete_proposals', return_value=[mask]), \
                    patch('object_recognition.extract_features', return_value=np.zeros(733)), \
                    patch('pandas.read_csv', side_effect=AssertionError('Lecture de données à l’inférence')):
                a, _, _ = predict_object_photo(first, bundle)
                b, _, _ = predict_object_photo(second, bundle)
            self.assertEqual(a['detections'], b['detections'])
            self.assertEqual(a['classes_presentes'], ['pomme'])
            self.assertTrue(a['detections'][0]['contours'])

    def test_model_code_mismatch_blocks_inference(self):
        bundle = self.fixture_bundle()
        bundle['object_source_sha256'] = 'outdated'
        with self.assertRaisesRegex(ValueError, 'recalculé'):
            predict_object_photo('unused', bundle)

    def test_model_selection_cannot_hide_an_entirely_missed_real_category(self):
        incomplete = dict(selection_score=.9, false_positives=0, per_class=[
            dict(domain='real_complete', class_name=c, tp=int(c != 'poivron'))
            for c in ('banane', 'poivron', 'pomme')])
        complete = dict(selection_score=.6, false_positives=1, per_class=[
            dict(domain='real_complete', class_name=c, tp=1)
            for c in ('banane', 'poivron', 'pomme')])
        self.assertGreater(selection_key(complete, .5), selection_key(incomplete, .5))


if __name__ == '__main__':
    unittest.main()
