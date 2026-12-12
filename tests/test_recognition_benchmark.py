"""Partitions, ascendance, métriques par objet et gel avant test."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recognition_protocol import (choose_scene_splits, validate_scene_partition, generate_composites,
                                  read_complete_scene, read_instance_shapes)
from recognition_benchmark import proposal_object_labels, summarize_detection_rows, evaluate_frozen
from general_recognition import universal_proposals, detections_from_features
from general_recognition import predict_general_photo, PARAMS


class SceneProtocolTests(unittest.TestCase):
    def fixture(self):
        return [dict(image_id=f'{label}{i}', scene_id=f'{label}{i}', classes=[label],
                     annotation_complete=True, sha256=f'file_{label}_{i}', pixel_sha256=f'pixels_{label}_{i}')
                for label in ('banane', 'poivron', 'pomme') for i in range(3)]

    def test_scene_allocation_is_deterministic_and_covers_categories(self):
        rows = self.fixture()
        mapping = choose_scene_splits(rows)
        self.assertEqual(mapping, choose_scene_splits(rows))
        for row in rows:
            row['split'] = mapping[row['scene_id']]
        validate_scene_partition(rows)
        for split in ('train', 'validation', 'test'):
            self.assertEqual({c for row in rows if row['split'] == split for c in row['classes']},
                             {'banane', 'poivron', 'pomme'})

    def test_scene_file_and_decoded_pixel_leaks_are_rejected(self):
        for column in ('scene_id', 'sha256', 'pixel_sha256'):
            rows = self.fixture()
            for i, row in enumerate(rows):
                row['split'] = ('train', 'validation', 'test')[i % 3]
            rows[1][column] = rows[0][column]
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'Fuite'):
                validate_scene_partition(rows)

    def test_partial_annotation_cannot_produce_false_positive_metrics(self):
        with self.assertRaisesRegex(ValueError, 'référence partielle'):
            read_complete_scene(Path('/tmp'), dict(annotation_complete=False))

    def test_composite_generation_is_reproducible_and_preserves_source_partition(self):
        yy, xx = np.ogrid[:70, :70]
        mask = (yy - 35)**2 + (xx - 35)**2 < 25**2
        rgb = np.ones((70, 70, 3), np.float32)
        rgb[mask] = [0.9, 0.1, 0.1]
        record = dict(split='train', scene_id='source_scene', image_id='source', class_name='pomme')
        examples = [(rgb, mask, record)]
        first = generate_composites(examples, 'train', 2)
        second = generate_composites(examples, 'train', 2)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a['rgb'], b['rgb'])
            self.assertLessEqual(set(a['parent_scenes']), {'source_scene'})
            occupancy = np.zeros(a['rgb'].shape[:2], int)
            for ref in a['references']:
                occupancy += ref['mask']
            self.assertLessEqual(occupancy.max(), 1)
        self.assertEqual(first[0]['references'], [])
        self.assertGreater(len(first[1]['references']), 0)
        with self.assertRaisesRegex(ValueError, 'scènes parentes'):
            generate_composites(examples, 'validation', 1)

    def test_model_change_after_selection_blocks_the_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'models').mkdir()
            (root / 'models/fruit_generalization.joblib').write_bytes(b'changed')
            folder = root / 'results/recognition/generalization'
            folder.mkdir(parents=True)
            (folder / 'selection.json').write_text(json.dumps({'model_sha256': 'old'}))
            with self.assertRaisesRegex(ValueError, 'après la sélection'):
                evaluate_frozen(root)

    def test_fragments_share_one_instance_and_other_products_are_not_targets(self):
        annotation = dict(imageWidth=80, imageHeight=60, shapes=[
            dict(label='banane', group_id=7, points=[[5, 5], [20, 5], [20, 20], [5, 20]]),
            dict(label='banane', group_id=7, points=[[25, 5], [40, 5], [40, 20], [25, 20]]),
            dict(label='autre', group_id=8, points=[[50, 5], [70, 5], [70, 20], [50, 20]])])
        refs = read_instance_shapes(annotation)
        self.assertEqual(len(refs), 1)
        self.assertTrue(refs[0]['mask'][10, 10])
        self.assertTrue(refs[0]['mask'][10, 30])
        annotation['shapes'][1]['label'] = 'pomme'
        with self.assertRaisesRegex(ValueError, 'même catégorie'):
            read_instance_shapes(annotation)


class ObjectEvaluationTests(unittest.TestCase):
    def test_fragments_and_merged_fruits_are_not_complete_object_positives(self):
        first = np.zeros((60, 100), bool)
        first[10:50, 10:40] = True
        second = np.zeros_like(first)
        second[10:50, 60:90] = True
        fragment = np.zeros_like(first)
        fragment[10:14, 10:40] = True
        ambiguous = np.zeros_like(first)
        ambiguous[10:22, 10:40] = True
        labels = proposal_object_labels([first, fragment, first | second, ambiguous],
                                        [{'mask': first}, {'mask': second}])
        np.testing.assert_array_equal(labels, [1, 0, 0, -1])

    def test_false_detections_and_missed_fruits_reduce_object_f1(self):
        rows = [dict(domain='real_complete', class_name=c, tp=1, fp=0, fn=0)
                for c in ('banane', 'poivron', 'pomme')]
        _, correct = summarize_detection_rows(rows)
        rows[0].update(fp=3, fn=2)
        table, failed = summarize_detection_rows(rows)
        self.assertEqual(correct['real_complete'], 1.0)
        self.assertLess(failed['real_complete'], 1.0)
        banana = next(r for r in table if r['class_name'] == 'banane')
        self.assertEqual(banana['precision'], 0.25)
        self.assertAlmostEqual(banana['recall'], 1 / 3)

    def test_general_proposals_do_not_route_by_background_type(self):
        rgb = np.ones((80, 120, 3), np.float32)
        yy, xx = np.ogrid[:80, :120]
        target = (yy - 40)**2 + (xx - 50)**2 < 20**2
        rgb[target] = [0.9, 0.1, 0.1]
        with patch('region_recognition.uniform_border', side_effect=AssertionError('Image-type routing')):
            masks = universal_proposals(rgb, {'ks': [3]})
        self.assertTrue(masks)
        self.assertTrue(any(np.count_nonzero(m & target) / np.count_nonzero(m | target) > 0.8 for m in masks))

    def test_high_class_score_does_not_keep_a_low_objectness_fragment(self):
        class Categories:
            classes_ = np.array(['banane', 'poivron', 'pomme'])
            def predict_proba(self, x):
                return np.tile([0.9, 0.05, 0.05], (len(x), 1))
        class Completeness:
            classes_ = np.array([0, 1])
            def predict_proba(self, x):
                return np.array([[0.1, 0.9], [0.8, 0.2]])
        first = np.zeros((50, 70), bool)
        first[10:40, 10:40] = True
        fragment = np.zeros_like(first)
        fragment[10:14, 10:30] = True
        bundle = dict(estimator=Categories(), objectness_estimator=Completeness(), objectness_columns=[0],
                      object_threshold=0.6, min_score=0.45)
        predictions = detections_from_features(bundle, [first, fragment], np.zeros((2, 733)))
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]['proposal_index'], 0)

    def test_new_inference_ignores_filename_and_does_not_read_dataset_metadata(self):
        from PIL import Image, ImageDraw
        class Categories:
            classes_ = np.array(['banane', 'poivron', 'pomme'])
            def predict_proba(self, x):
                return np.tile([0.9, 0.05, 0.05], (len(x), 1))
        class Completeness:
            classes_ = np.array([0, 1])
            def predict_proba(self, x):
                return np.tile([0.1, 0.9], (len(x), 1))
        bundle = dict(estimator=Categories(), objectness_estimator=Completeness(), objectness_columns=[0],
                      min_score=0.45, object_threshold=0.6, protocol_sha256='fixture', localisation_parameters=PARAMS)
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / 'banane.png', Path(temporary) / 'nom_sans_categorie.png'
            image = Image.new('RGB', (120, 80), 'white')
            ImageDraw.Draw(image).ellipse((30, 10, 85, 65), fill='red')
            image.save(first)
            second.write_bytes(first.read_bytes())
            with patch('pandas.read_csv', side_effect=AssertionError('Lecture de métadonnées à l’inférence')), \
                    patch('recognition_protocol.load_protocol', side_effect=AssertionError('Lecture du protocole à l’inférence')):
                a, _, _ = predict_general_photo(first, bundle)
                b, _, _ = predict_general_photo(second, bundle)
            self.assertGreater(len(a['detections']), 0)
            self.assertEqual(a['detections'], b['detections'])


if __name__ == '__main__':
    unittest.main()
