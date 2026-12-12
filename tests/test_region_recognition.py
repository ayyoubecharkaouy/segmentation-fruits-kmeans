"""Propositions, rejet du fond et absence de références pendant l'inférence."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import joblib
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import recognition
import region_recognition as regions


class Classifier:
    classes_ = np.array(recognition.CLASSES)

    def predict_proba(self, x):
        return np.tile([0.9, 0.05, 0.05], (len(x), 1))


class ForegroundClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, score):
        self.score = score

    def predict_proba(self, x):
        return np.tile([1 - self.score, self.score], (len(x), 1))


def bundle(score=0.9):
    return dict(estimator=Classifier(), background_estimator=ForegroundClassifier(score),
                feature_count=615, min_score=0.45, background_threshold=0.5,
                localisation=regions.METHOD, localisation_parameters=regions.PARAMETERS,
                score_interpretation='non calibré')


class RegionRecognitionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='classical-regions-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / 'photo.png'
        image = Image.new('RGB', (240, 120), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((20, 20, 90, 100), fill=(190, 20, 20))
        draw.ellipse((140, 30, 215, 100), fill=(220, 190, 10))
        image.save(self.path)

    def test_background_rejection_overrides_high_class_score(self):
        _, rgb = recognition.load_photo(self.path)
        proposals = recognition.object_masks(recognition.foreground_mask(rgb))
        with patch.object(regions, 'region_proposals', return_value=(proposals, 'lab_kmeans_region_proposals')):
            result, _, mask = recognition.predict_photo(self.path, bundle(0.05))
        self.assertEqual(result['detections'], [])
        self.assertEqual(result['classes_presentes'], [])
        self.assertEqual(len(result['rejected_regions']), 2)
        self.assertTrue(all(d['reason'] == 'background' for d in result['rejected_regions']))
        self.assertFalse(mask.any())

    def test_split_region_requires_consistent_class_and_foreground_scores(self):
        _, rgb = recognition.load_photo(self.path)
        proposals = recognition.object_masks(recognition.foreground_mask(rgb))
        classifier = bundle(0.6)
        with patch.object(regions, 'region_proposals', return_value=(proposals, 'uniform_border_split_regions')), \
                patch.object(classifier['estimator'], 'predict_proba', return_value=np.tile([0.6, 0.2, 0.2], (2, 1))), \
                patch.object(regions, '_regularize_instance') as refine:
            result, _, mask = recognition.predict_photo(self.path, classifier)
        refine.assert_not_called()
        self.assertTrue(result['background_rejection_applied'])
        self.assertEqual(result['detections'], [])
        self.assertTrue(all(d['reason'] == 'uncertain_region' for d in result['rejected_regions']))
        self.assertFalse(mask.any())

    def test_uniform_background_keeps_confirmed_foreground_components(self):
        result, _, mask = recognition.predict_photo(self.path, bundle(0.05))
        self.assertFalse(result['background_rejection_applied'])
        self.assertEqual(len(result['detections']), 2)
        self.assertTrue(mask.any())

    def test_large_touching_colour_regions_are_not_one_uniform_background_object(self):
        image = Image.new('RGB', (240, 160), 'white')
        draw = ImageDraw.Draw(image)
        for box, colour in (((15, 25, 100, 125), 'red'),
                            ((75, 25, 160, 125), 'green'),
                            ((135, 25, 220, 125), 'yellow')):
            draw.ellipse(box, fill=colour)
        rgb = np.asarray(image).astype(np.float32) / 255
        initial = recognition.foreground_mask(rgb)
        self.assertEqual(len(recognition.object_masks(initial)), 1)
        self.assertGreater(initial.mean(), regions.PARAMETERS['max_area_fraction'])
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_split_regions')
        self.assertEqual(len(proposals), 3)
        for target_colour in ((1, 0, 0), (0, 128 / 255, 0), (1, 1, 0)):
            target = np.all(np.isclose(rgb, target_colour), axis=2)
            best_iou = max(np.count_nonzero(part & target) / np.count_nonzero(part | target)
                           for part in proposals)
            self.assertGreater(best_iou, 0.9)
        self.assertTrue(all(not np.any(part & ~initial) for part in proposals))

    def test_large_single_colour_object_is_preserved_without_split_evidence(self):
        image = Image.new('RGB', (160, 140), 'white')
        ImageDraw.Draw(image).ellipse((10, 10, 150, 130), fill='red')
        rgb = np.asarray(image).astype(np.float32) / 255
        initial = recognition.foreground_mask(rgb)
        self.assertGreater(initial.mean(), regions.PARAMETERS['max_area_fraction'])
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_components')
        self.assertEqual(len(proposals), 1)
        np.testing.assert_array_equal(proposals[0], initial)

    def test_shadow_bridges_are_removed_at_several_object_sizes_and_light_levels(self):
        for canvas_scale, illumination in ((1, 1.0), (2, 0.8), (4, 0.6)):
            with self.subTest(canvas_scale=canvas_scale, illumination=illumination):
                background = round(255 * illumination)
                image = Image.new('RGB', (240 * canvas_scale, 160 * canvas_scale), (background,) * 3)
                draw = ImageDraw.Draw(image)
                draw.line((35, 90, 195, 90), fill=(round(150 * illumination),) * 3, width=6)
                targets = []
                for box, colour in (((15, 25, 100, 125), (230, 20, 20)),
                                    ((125, 25, 210, 125), (230, 200, 20))):
                    draw.ellipse(box, fill=tuple(round(v * illumination) for v in colour))
                    target = Image.new('1', image.size)
                    ImageDraw.Draw(target).ellipse(box, fill=1)
                    targets.append(np.asarray(target))
                rgb = np.asarray(image).astype(np.float32) / 255
                initial = recognition.foreground_mask(rgb)
                self.assertEqual(len(recognition.object_masks(initial)), 1)
                if canvas_scale > 1:
                    self.assertLess(initial.mean(), regions.PARAMETERS['max_area_fraction'])
                proposals, mode = regions.region_proposals(rgb)
                self.assertEqual(mode, 'uniform_border_split_regions')
                self.assertEqual(len(proposals), 2)
                for target in targets:
                    self.assertGreater(max(np.count_nonzero(p & target) / np.count_nonzero(p | target)
                                           for p in proposals), 0.95)

    def test_touching_colours_are_separated_without_requiring_large_image_coverage(self):
        for canvas_scale, angle in ((1, 0), (3, 90)):
            with self.subTest(canvas_scale=canvas_scale, angle=angle):
                image = Image.new('RGB', (240 * canvas_scale, 160 * canvas_scale), 'white')
                draw = ImageDraw.Draw(image)
                draw.ellipse((15, 25, 105, 125), fill='red')
                draw.ellipse((95, 25, 185, 125), fill='yellow')
                image = image.rotate(angle, expand=True, fillcolor='white')
                rgb = np.asarray(image).astype(np.float32) / 255
                proposals, mode = regions.region_proposals(rgb)
                self.assertEqual(mode, 'uniform_border_split_regions')
                self.assertEqual(len(proposals), 2)
                self.assertFalse(np.any(proposals[0] & proposals[1]))

    def test_round_bicolour_object_is_not_two_fruits(self):
        image = Image.new('RGB', (240, 160), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((45, 20, 185, 145), fill='red')
        draw.pieslice((45, 20, 185, 145), -90, 90, fill='yellow')
        rgb = np.asarray(image).astype(np.float32) / 255
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_components')
        self.assertEqual(len(proposals), 1)
        np.testing.assert_array_equal(proposals[0], recognition.foreground_mask(rgb))

    def test_curved_single_object_is_not_split_at_multiple_distance_peaks(self):
        image = Image.new('RGB', (260, 160), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((15, 20, 245, 150), fill='yellow')
        draw.ellipse((10, 0, 250, 105), fill='white')
        rgb = np.asarray(image).astype(np.float32) / 255
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_components')
        self.assertEqual(len(proposals), 1)

    def test_same_colour_objects_linked_by_a_thin_neck_are_separated(self):
        image = Image.new('RGB', (240, 160), 'white')
        draw = ImageDraw.Draw(image)
        draw.line((55, 85, 175, 85), fill='red', width=5)
        draw.ellipse((15, 25, 100, 125), fill='red')
        draw.ellipse((135, 25, 220, 125), fill='red')
        rgb = np.asarray(image).astype(np.float32) / 255
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_split_regions')
        self.assertEqual(len(proposals), 2)

    def test_low_chroma_single_object_is_preserved(self):
        image = Image.new('RGB', (160, 140), 'white')
        ImageDraw.Draw(image).ellipse((30, 20, 130, 120), fill=(110, 110, 110))
        rgb = np.asarray(image).astype(np.float32) / 255
        proposals, mode = regions.region_proposals(rgb)
        self.assertEqual(mode, 'uniform_border_components')
        self.assertEqual(len(proposals), 1)
        np.testing.assert_array_equal(proposals[0], recognition.foreground_mask(rgb))

    def test_small_highlight_hole_is_filled_but_background_pocket_is_preserved(self):
        mask = np.zeros((80, 100), bool)
        mask[10:70, 10:90] = True
        mask[20:23, 20:23] = False
        mask[30:60, 40:80] = False
        original = mask.copy()
        cleaned = regions._fill_small_holes(mask, 30)
        self.assertTrue(cleaned[21, 21])
        self.assertFalse(cleaned[45, 60])
        self.assertFalse(cleaned[0, 0])
        np.testing.assert_array_equal(mask, original)

    def test_instance_cleanup_removes_thin_background_appendage_and_preserves_body(self):
        yy, xx = np.ogrid[:100, :140]
        body = (yy - 45)**2 + (xx - 45)**2 <= 25**2
        mask = body.copy()
        mask[45, 45:130] = True
        original = mask.copy()
        cleaned = regions._regularize_instance(mask, 0.1)
        self.assertFalse(cleaned[45, 120])
        self.assertTrue(cleaned[45, 45])
        self.assertGreater(np.count_nonzero(cleaned & body) / np.count_nonzero(body), 0.98)
        self.assertFalse(np.any(cleaned & ~mask))
        np.testing.assert_array_equal(mask, original)


    def test_stem_and_surface_spots_do_not_define_extra_object_markers(self):
        for variant in ('stem', 'spots'):
            with self.subTest(variant=variant):
                image = Image.new('RGB', (240, 180), 'white')
                draw = ImageDraw.Draw(image)
                draw.ellipse((50, 60, 180, 155), fill=(230, 200, 20))
                if variant == 'stem':
                    draw.rectangle((108, 30, 119, 70), fill=(230, 200, 20))
                    draw.ellipse((104, 20, 123, 42), fill=(80, 30, 20))
                else:
                    for box in ((70, 80, 85, 92), (100, 100, 125, 116), (140, 85, 158, 101)):
                        draw.ellipse(box, fill=(90, 35, 15))
                rgb = np.asarray(image).astype(np.float32) / 255
                proposals, _ = regions.region_proposals(rgb)
                self.assertEqual(len(proposals), 1)

    def test_exported_contours_follow_original_coordinates_and_each_detection(self):
        result, original, _ = recognition.predict_photo(self.path, bundle())
        for detection in result['detections']:
            self.assertTrue(detection['contours'])
            points = np.concatenate(detection['contours'])
            self.assertTrue(np.isfinite(points).all())
            self.assertTrue(np.all(points >= 0))
            self.assertTrue(np.all(points <= np.array(original.size) - 1))
            x0, y0, x1, y1 = detection['bbox']
            self.assertGreaterEqual(points[:, 0].min(), x0 - 1)
            self.assertLessEqual(points[:, 0].max(), x1 + 1)
            self.assertGreaterEqual(points[:, 1].min(), y0 - 1)
            self.assertLessEqual(points[:, 1].max(), y1 + 1)

    def test_fast_appearance_extraction_matches_complete_descriptor(self):
        _, rgb = recognition.load_photo(self.path)
        mask = recognition.foreground_mask(rgb)
        complete = recognition.extract_features(rgb, mask, correct_alignment=True)
        fast = recognition.extract_features(rgb, mask, appearance_only=True)
        np.testing.assert_array_equal(complete[regions.APPEARANCE_COLUMNS], fast[regions.APPEARANCE_COLUMNS])

    def test_background_threshold_balances_classes_on_held_out_scores(self):
        scores = np.array([0.05, 0.1, 0.45, 0.55, 0.9, 0.95])
        reference = np.array([0, 0, 1, 0, 1, 1])
        selected, rows = regions.select_background_threshold(scores, reference, np.ones(6))
        achieved = next(row for row in rows if row['threshold'] == selected)
        self.assertEqual(achieved['balanced_accuracy'], max(row['balanced_accuracy'] for row in rows))
        selected, rows = regions.select_background_threshold(scores, reference, np.ones(6), min_recall=1)
        self.assertEqual(next(row for row in rows if row['threshold'] == selected)['fruit_recall'], 1)

    def test_corrected_alignment_preserves_elongated_shape_after_rotation(self):
        from skimage import transform
        yy, xx = np.ogrid[-50:51, -50:51]
        mask = (yy / 36)**2 + (xx / 10)**2 <= 1
        descriptors = []
        for angle in (0, 25, 45):
            rotated = transform.rotate(mask.astype(float), angle, resize=True, order=0) > 0.5
            rgb = np.ones((*rotated.shape, 3), dtype=np.float32)
            rgb[rotated] = [0.9, 0.7, 0.05]
            features = recognition.extract_features(rgb, rotated, correct_alignment=True)
            descriptors.append(features[61:317])
            extra = regions.extract_features(rgb, rotated)
            self.assertEqual(extra.shape, (733,))
            self.assertTrue(np.isfinite(extra).all())
        for descriptor in descriptors[1:]:
            similarity = np.dot(descriptors[0], descriptor) / np.linalg.norm(descriptors[0]) / np.linalg.norm(descriptor)
            self.assertGreater(similarity, 0.97)

    def test_no_reference_or_filename_information_is_used(self):
        renamed = self.root / 'not_the_same_name.png'
        renamed.write_bytes(self.path.read_bytes())
        with patch.object(regions.pd, 'read_csv', side_effect=AssertionError('Unexpected metadata read')):
            result, original, mask = recognition.predict_photo(self.path, bundle())
            other, _, _ = recognition.predict_photo(renamed, bundle())
        self.assertEqual(result['detections'], other['detections'])
        self.assertEqual(len(result['detections']), 2)
        self.assertEqual(result['classes_presentes'], ['banane'])
        self.assertEqual(original.size, (240, 120))
        self.assertTrue(mask.any())

    def test_blank_image_has_no_detections(self):
        Image.new('RGB', (120, 80), 'white').save(self.path)
        result, _, mask = recognition.predict_photo(self.path, bundle())
        self.assertEqual(result['candidate_count'], 0)
        self.assertEqual(result['detections'], [])
        self.assertFalse(mask.any())

    def test_rescaling_returns_boxes_in_original_photo_coordinates(self):
        with Image.open(self.path) as image:
            image.resize((720, 360)).save(self.path)
        result, original, _ = recognition.predict_photo(self.path, bundle(), max_side=240)
        self.assertEqual(original.size, (720, 360))
        self.assertEqual(result['processing_size'], [240, 120])
        self.assertEqual(len(result['detections']), 2)
        for item in result['detections']:
            x0, y0, x1, y1 = item['bbox']
            self.assertTrue(0 <= x0 < x1 <= 720 and 0 <= y0 < y1 <= 360)
        first = min(result['detections'], key=lambda item: item['bbox'][0])
        self.assertLess(abs(first['bbox'][0] - 60), 10)

    def test_incomplete_rejection_model_is_not_loaded(self):
        model = bundle()
        model.update(feature_version=recognition.FEATURE_VERSION, classes=list(recognition.CLASSES))
        model_path = self.root / 'model.joblib'
        joblib.dump(model, model_path)
        loaded = recognition.load_classifier(model_path)
        self.assertEqual(loaded['model_sha256'], hashlib.sha256(model_path.read_bytes()).hexdigest())
        del model['background_estimator']
        joblib.dump(model, model_path)
        with self.assertRaisesRegex(ValueError, 'rejet du fond'):
            recognition.load_classifier(model_path)

    def test_duplicate_suppression_compares_competing_classes(self):
        def item(box, category, score):
            return dict(bbox=box, label=category, score=score, foreground_score=0.9)
        first = item([10, 10, 80, 90], 'pomme', 0.9)
        duplicate = item([12, 12, 81, 91], 'poivron', 0.7)
        contained = item([20, 20, 50, 60], 'pomme', 0.8)
        separate = item([100, 20, 140, 100], 'banane', 0.85)
        self.assertEqual(regions.suppress_duplicates([duplicate, separate, contained, first]), [first, separate])

    def test_duplicate_suppression_keeps_distinct_masks_with_overlapping_boxes(self):
        crescent = np.zeros((100, 100), bool)
        crescent[10:90, 10:25] = True
        crescent[75:90, 10:90] = True
        enclosed = np.zeros_like(crescent)
        enclosed[30:65, 35:70] = True
        banana = dict(bbox=[10, 10, 90, 90], label='banane', score=0.9,
                      foreground_score=0.9, proposal_index=0)
        apple = dict(bbox=[35, 30, 70, 65], label='pomme', score=0.8,
                     foreground_score=0.9, proposal_index=1)
        duplicate = {**banana, 'score': 0.7, 'proposal_index': 2}
        kept = regions.suppress_duplicates([banana, apple, duplicate],
                                           masks=[crescent, enclosed, crescent.copy()])
        self.assertEqual(kept, [banana, apple])

    def test_kmeans_proposals_are_deterministic_on_heterogeneous_background(self):
        rgb = np.empty((100, 160, 3), np.float32)
        rgb[:, :80] = [0.0, 0.7, 0.1]
        rgb[:, 80:] = [0.4, 0.2, 0.0]
        yy, xx = np.ogrid[:100, :160]
        target = (yy - 50)**2 + (xx - 80)**2 < 20**2
        rgb[target] = [0.9, 0.0, 0.0]
        self.assertFalse(regions.uniform_border(rgb))
        first, mode = regions.region_proposals(rgb)
        second, _ = regions.region_proposals(rgb)
        self.assertEqual(mode, 'lab_kmeans_region_proposals')
        self.assertEqual(len(first), len(second))
        self.assertTrue(first)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.dtype, np.bool_)
            self.assertEqual(a.shape, rgb.shape[:2])
        self.assertTrue(any(np.count_nonzero(m & target) / np.count_nonzero(m | target) > 0.9 for m in first))

    def test_watershed_separates_objects_connected_by_a_narrow_bridge(self):
        rgb = np.empty((110, 180, 3), np.float32)
        rgb[:, :90] = [0, 0.6, 0.1]
        rgb[:, 90:] = [0.4, 0.2, 0]
        yy, xx = np.ogrid[:110, :180]
        left = (yy - 55)**2 + (xx - 55)**2 < 22**2
        right = (yy - 55)**2 + (xx - 120)**2 < 22**2
        bridge = np.zeros((110, 180), bool)
        bridge[53:58, 55:121] = True
        rgb[left | right | bridge] = [0.95, 0, 0]
        proposals, _ = regions.region_proposals(rgb)
        for target in (left, right):
            self.assertTrue(any(np.count_nonzero(m & target) / np.count_nonzero(m | target) > 0.75 for m in proposals))

    def test_augmentation_preserves_input_and_mask_alignment(self):
        _, rgb = recognition.load_photo(self.path)
        mask = recognition.foreground_mask(rgb)
        rgb_before, mask_before = rgb.copy(), mask.copy()
        examples = list(regions._augment(rgb, mask))
        self.assertEqual(examples[0][0], 'original')
        self.assertGreaterEqual(len(examples), 7)
        for _, changed, m in examples:
            self.assertEqual(changed.shape[:2], m.shape)
            self.assertEqual(m.dtype, np.bool_)
            self.assertTrue(np.isfinite(changed).all())
            self.assertGreaterEqual(changed.min(), 0)
            self.assertLessEqual(changed.max(), 1)
        np.testing.assert_array_equal(rgb, rgb_before)
        np.testing.assert_array_equal(mask, mask_before)

    def test_background_annotations_cannot_use_test_photos(self):
        directory = self.root / 'data/recognition'
        directory.mkdir(parents=True)
        pd.DataFrame([dict(image_id='external', filename='data/test/photo.png',
                           recognition_split='test')]).to_csv(directory / 'dataset.csv', index=False)
        (directory / 'background_regions.json').write_text(json.dumps({'external': {}}))
        with self.assertRaisesRegex(ValueError, 'apprentissage'):
            list(regions._background_examples(self.root))

    def test_background_annotations_reject_changed_image(self):
        directory = self.root / 'data/recognition'
        directory.mkdir(parents=True)
        processed = self.root / 'data/processed'
        processed.mkdir()
        path = processed / 'image.png'
        path.write_bytes(self.path.read_bytes())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pd.DataFrame([dict(image_id='image', filename='data/processed/image.png', sha256=digest,
                           recognition_split='train', scene_id='scene')]).to_csv(directory / 'dataset.csv', index=False)
        (directory / 'background_regions.json').write_text(json.dumps({'image': {'image_sha256': 'outdated'}}))
        with self.assertRaisesRegex(ValueError, 'modifiée'):
            list(regions._background_examples(self.root))


if __name__ == '__main__':
    unittest.main()
