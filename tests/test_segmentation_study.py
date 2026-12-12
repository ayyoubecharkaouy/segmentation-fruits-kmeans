"""Contrats des règles de fond, de la stabilité et du futur test indépendant."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import robustness_study as study
from annotation_io import read_polygon_mask
from evaluate_external_segmentation import evaluate_external, validate_protocol
from segmentation_io import load_srgb_photo, pixel_fingerprint
from segmentation_metrics import METHODS, border_band, create_predicted_mask, compute_overlap_scores, predict_foreground


def annotation(size=(32, 28), points=None):
    width, height = size
    return dict(imageWidth=width, imageHeight=height,
                shapes=[dict(label='fruit', shape_type='polygon',
                             points=points or [[10, 8], [22, 8], [22, 20], [10, 20]])])


def photo(offset=0):
    yy, xx = np.mgrid[:28, :32]
    rgb = np.empty((28, 32, 3), np.uint8)
    rgb[:] = (220 + offset, 220, 220)
    rgb[:14] = (180 + offset, 180, 180)
    rgb[8:21, 10:23] = np.stack([180 + xx[8:21, 10:23],
                                20 + yy[8:21, 10:23],
                                10 + xx[8:21, 10:23]], axis=-1)
    return Image.fromarray(rgb)


class ForegroundRuleTests(unittest.TestCase):
    def test_border_has_no_duplicated_corners(self):
        self.assertEqual(int(border_band((20, 30)).sum()), 20 * 30 - 18 * 28)
        with self.assertRaises(ValueError):
            border_band((0, 30))

    def test_majority_background_is_not_assumed_to_be_group_zero(self):
        labels = np.full((20, 30), 3, int)
        labels[6:14, 8:22] = 0
        mask, background = create_predicted_mask(labels)
        self.assertEqual(background, 3)
        np.testing.assert_array_equal(mask, labels == 0)

    def test_group_permutation_does_not_change_unambiguous_masks(self):
        labels = np.zeros((30, 32), int)
        labels[8:22, 10:23] = 1
        renamed = np.where(labels == 0, 7, 2)
        self.assertEqual(adjusted_rand_score(labels.ravel(), renamed.ravel()), 1)
        rgb = np.ones((30, 32, 3), np.float32)
        rgb[labels == 1] = [0.9, 0.1, 0.05]
        for method in METHODS:
            a, _ = predict_foreground(labels, rgb, method)
            b, _ = predict_foreground(renamed, rgb, method)
            np.testing.assert_array_equal(a, b)

    def test_neutral_multitone_background_excludes_both_gray_groups(self):
        rgb = np.asarray(photo(), np.float32) / 255
        labels = np.zeros(rgb.shape[:2], int)
        labels[14:] = 1
        labels[8:21, 10:23] = 2
        reference = labels == 2
        baseline, _ = predict_foreground(labels, rgb)
        revised, details = predict_foreground(labels, rgb, 'neutral_multibg_connected')
        self.assertEqual(details['applied_method'], 'neutral_multibg_connected')
        self.assertGreater(compute_overlap_scores(reference, revised)[0], compute_overlap_scores(reference, baseline)[0])
        np.testing.assert_array_equal(revised, reference)

    def test_colored_border_does_not_remove_every_group(self):
        labels = np.tile(np.repeat([0, 1, 2], 10), (30, 1))
        palette = np.array([[0.8, 0.02, 0], [0.02, 0.7, 0], [0, 0.1, 0.8]], np.float32)
        mask, details = predict_foreground(labels, palette[labels], 'neutral_multibg_connected')
        self.assertTrue(mask.any())
        self.assertEqual(details['applied_method'], 'border_majority_2pct')

    def test_connected_rule_rescues_an_isolated_region_of_the_background_color(self):
        labels = np.zeros((30, 30), int)
        labels[8:22, 8:22] = 1
        labels[11:19, 11:19] = 0
        reference = np.zeros_like(labels, bool)
        reference[8:22, 8:22] = True
        mask, _ = predict_foreground(labels, method='border_connected')
        np.testing.assert_array_equal(mask, reference)

    def test_overlap_empty_masks_and_invalid_shapes(self):
        empty = np.zeros((10, 12), bool)
        self.assertTrue(all(np.isnan(s) for s in compute_overlap_scores(empty, empty)))
        self.assertEqual(compute_overlap_scores(~empty, empty), (0, 0))
        with self.assertRaises(ValueError):
            compute_overlap_scores(empty, np.zeros((12, 10), bool))
        with self.assertRaises(ValueError):
            compute_overlap_scores(empty.astype(int), empty)
        with self.assertRaises(ValueError):
            predict_foreground(np.ones((5, 5), float))


class StudyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='fruit-segmentation-study-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for directory in ['data/processed', 'data/masks', 'data/evaluation_external/images',
                          'data/evaluation_external/annotations']:
            (self.root / directory).mkdir(parents=True)
        rows = []
        for index, name in enumerate(['tune_a', 'tune_b', 'heldout']):
            photo(index).save(self.root / 'data/processed' / f'{name}.png')
            (self.root / 'data/masks' / f'{name}.json').write_text(json.dumps(annotation()))
            rows.append(dict(image_id=name, scene_id=f'scene_{name}',
                             background='uni_clair', split='evaluation' if name == 'heldout' else 'mise_au_point'))
        pd.DataFrame(rows).to_csv(self.root / 'data/metadata.csv', index=False)
        (self.root / 'data/annotation_selection.txt').write_text('tune_a\ntune_b\nheldout\n')

    def _study(self):
        return study.run_study(self.root, seeds=(0, 42), spaces=('RGB',), ks=(3,))

    def _external_manifest(self, duplicate=False, confirmed='oui'):
        folder = self.root / 'data/evaluation_external'
        if duplicate:
            shutil.copy2(self.root / 'data/processed/tune_a.png', folder / 'images/new.png')
        else:
            photo(10).save(folder / 'images/new.png')
        (folder / 'annotations/new.json').write_text(json.dumps(annotation()))
        manifest = folder / 'manifest.csv'
        pd.DataFrame([dict(image_id='new_image', filename='images/new.png',
                           annotation='annotations/new.json', scene_id='new_scene',
                           independence_confirmed=confirmed)]).to_csv(manifest, index=False)
        return manifest

    def test_selection_precedes_heldout_reference_and_cache_reuses_partitions(self):
        original = study.reference_for
        def checked(root, image_id, size):
            if image_id == 'heldout':
                profile = json.loads((self.root / 'results/robustness/frozen_protocol.json').read_text())
                self.assertEqual(profile['status'], 'frozen_from_tuning_only')
                self.assertNotIn('heldout', profile['tuning_reference_audit'])
            return original(root, image_id, size)
        with patch.object(study, 'reference_for', side_effect=checked):
            frozen, summary = self._study()
        self.assertEqual(frozen['n_tuning_images'], 2)
        self.assertTrue((summary.n_images == 2).all())
        self.assertTrue((summary.n_seeds == 2).all())
        with patch.object(study, 'segment_kmeans', side_effect=AssertionError('Unnecessary refit')):
            repeated, _ = self._study()
        self.assertEqual(frozen['method'], repeated['method'])

    def test_partial_reference_requires_approval_before_overriding_original(self):
        (self.root / 'data/masks/img051.json').write_text(json.dumps(annotation()))
        folder = self.root / 'data/segmentation_annotations'
        folder.mkdir()
        updated = folder / 'img051.json'
        updated.write_text(json.dumps(annotation(points=[[5, 5], [25, 5], [25, 24], [5, 24]])))
        before, audit = study.reference_for(self.root, 'img051', (32, 28))
        self.assertFalse(audit['eligible_for_selection'])
        (folder / 'review.json').write_text(json.dumps({'img051': dict(
            status='approved_complete', annotation_sha256=study.digest(updated))}))
        after, audit = study.reference_for(self.root, 'img051', (32, 28))
        self.assertTrue(audit['eligible_for_selection'])
        self.assertGreater(after.sum(), before.sum())
        updated.write_text(updated.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'approbation'):
            study.reference_for(self.root, 'img051', (32, 28))

    def test_shared_scene_is_rejected(self):
        path = self.root / 'data/metadata.csv'
        data = pd.read_csv(path)
        data.loc[data.image_id == 'heldout', 'scene_id'] = 'scene_tune_a'
        data.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'partitions'):
            self._study()

    def test_empty_external_manifest_produces_no_accuracy(self):
        manifest = self.root / 'data/evaluation_external/manifest.csv'
        manifest.write_text('image_id,filename,annotation,scene_id,independence_confirmed\n')
        result = evaluate_external(manifest, root=self.root)
        self.assertEqual(result['status'], 'awaiting_new_annotated_images')
        self.assertNotIn('iou_mean', result)
        self.assertFalse((self.root / 'results/external_segmentation/scores.csv').exists())

    def test_external_evaluation_rejects_already_seen_photo(self):
        self._study()
        manifest = self._external_manifest(duplicate=True)
        with self.assertRaisesRegex(ValueError, 'déjà étudiée'):
            evaluate_external(manifest, root=self.root)
        self.assertFalse((self.root / 'results/external_segmentation/scores.csv').exists())

    def test_external_evaluation_requires_declaration_and_frozen_code(self):
        self._study()
        manifest = self._external_manifest(confirmed='non')
        with self.assertRaisesRegex(ValueError, 'explicitement'):
            evaluate_external(manifest, root=self.root)
        path = self.root / 'results/robustness/frozen_protocol.json'
        profile = json.loads(path.read_text())
        profile['mask_code_sha256'] = 'changed'
        path.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, 'code a changé'):
            validate_protocol(path)

    def test_new_external_photo_uses_the_frozen_configuration(self):
        self._study()
        manifest = self._external_manifest(confirmed=1)
        result = evaluate_external(manifest, root=self.root)
        self.assertEqual(result['n_images'], 1)
        self.assertTrue(0 <= result['iou_mean'] <= 1)
        self.assertTrue((self.root / 'results/external_segmentation/scores.csv').is_file())

    def test_invalid_polygon_and_mismatched_dimensions_are_rejected(self):
        path = self.root / 'data/masks/tune_a.json'
        with self.assertRaisesRegex(ValueError, 'alignée'):
            read_polygon_mask(path, expected_size=(100, 100))
        bad = annotation()
        bad['shapes'][0]['points'][0] = [float('nan'), 5]
        path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, 'Coordonnées'):
            read_polygon_mask(path)

    def test_image_preparation_handles_transparency_without_enlargement(self):
        path = self.root / 'alpha.png'
        image = Image.new('RGBA', (30, 20), (0, 0, 0, 0))
        image.save(path)
        original, rgb = load_srgb_photo(path)
        self.assertEqual(original.size, (30, 20))
        np.testing.assert_array_equal(rgb[0, 0], [1, 1, 1])
        self.assertEqual(pixel_fingerprint(rgb), pixel_fingerprint(rgb.copy()))


if __name__ == '__main__':
    unittest.main()
