"""Affichage des prédictions locales : coordonnées, exports et fichiers temporaires."""

import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from web_recognition import predict_uploaded_photo
from recognition import mask_contours
from object_recognition import METHOD as OBJECT_METHOD
from learned_recognition import METHOD as LEARNED_METHOD


class WebRecognitionTests(unittest.TestCase):
    def test_learned_candidate_uses_its_own_inference_without_legacy_guard(self):
        bundle = dict(localisation=LEARNED_METHOD)
        with patch('web_recognition.predict_learned_photo', return_value=(self.result, self.original, self.mask)) as infer, \
                patch('web_recognition.predict_photo') as legacy, \
                patch('web_recognition.guard_uploaded_prediction') as guard:
            payload = predict_uploaded_photo(self.content, 'outside.png', bundle)
        self.assertEqual(payload['result']['image'], 'outside.png')
        infer.assert_called_once()
        legacy.assert_not_called()
        guard.assert_not_called()

    def setUp(self):
        self.original = Image.new('RGB', (240, 160), 'white')
        buffer = io.BytesIO()
        self.original.save(buffer, format='PNG')
        self.content = buffer.getvalue()
        self.mask = np.zeros((80, 120), dtype=bool)
        self.mask[25:65, 20:90] = True
        self.result = dict(image='temporary', processing_size=[120, 80],
                           classes_presentes=['pomme'],
                           detections=[dict(label='pomme', score=0.8, bbox=[40, 50, 180, 130])])

    def test_contour_scales_to_original_and_export_hides_temporary_path(self):
        paths = []
        bundle = object()

        def infer(path, received):
            self.assertIs(received, bundle)
            self.assertEqual(path.read_bytes(), self.content)
            paths.append(path)
            return self.result, self.original, self.mask

        with patch('web_recognition.predict_photo', side_effect=infer), \
                patch('web_recognition.load_classifier') as load:
            payload = predict_uploaded_photo(self.content, r'C:\uploads\photo.png', bundle)
        load.assert_not_called()
        self.assertFalse(paths[0].exists())
        exported = json.loads(payload['json'])
        self.assertEqual(exported['image'], 'photo.png')
        self.assertEqual(exported['detections'][0]['bbox'], [40, 50, 180, 130])
        image = np.asarray(Image.open(io.BytesIO(payload['image'])))
        self.assertEqual(image.shape, (160, 240, 3))
        np.testing.assert_array_equal(image[90, 40], [0, 225, 220])
        np.testing.assert_array_equal(image[90, 100], [255, 255, 255])
        self.assertTrue(np.any(np.all(image == [227, 75, 75], axis=2)))
        np.testing.assert_array_equal(np.asarray(self.original), 255)

    def test_empty_prediction_keeps_photo_and_does_not_invent_labels(self):
        self.result.update(detections=[], classes_presentes=[])
        with patch('web_recognition.predict_photo', return_value=(
                self.result, self.original, np.zeros_like(self.mask))):
            payload = predict_uploaded_photo(self.content, '../unknown.png', object())
        self.assertEqual(payload['result']['classes_presentes'], [])
        self.assertEqual(payload['result']['image'], 'unknown.png')
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(payload['image']))),
                                      np.asarray(self.original))

    def test_touching_regions_keep_their_internal_boundary(self):
        left = self.mask.copy()
        left[:, 60:] = False
        right = self.mask & ~left
        self.result['detections'] = [
            dict(label='pomme', score=0.8, bbox=[40, 50, 120, 130],
                 contours=mask_contours(left, self.original.size)),
            dict(label='banane', score=0.8, bbox=[120, 50, 180, 130],
                 contours=mask_contours(right, self.original.size)),
        ]
        self.result['classes_presentes'] = ['banane', 'pomme']
        with patch('web_recognition.predict_photo', return_value=(self.result, self.original, self.mask)):
            payload = predict_uploaded_photo(self.content, 'touching.png', object())
        image = np.asarray(Image.open(io.BytesIO(payload['image'])))
        np.testing.assert_array_equal(image[90, 120], [0, 225, 220])

    def test_invalid_upload_never_calls_predictor(self):
        with patch('web_recognition.predict_photo') as predict:
            with self.assertRaises(ValueError):
                predict_uploaded_photo(b'bad image', 'photo.jpg', object())
        predict.assert_not_called()

    def test_complete_object_model_does_not_enter_the_old_fragment_pipeline(self):
        bundle = dict(localisation=OBJECT_METHOD)
        with patch('web_recognition.predict_object_photo', return_value=(self.result, self.original, self.mask)) as predict, \
                patch('web_recognition.predict_photo', side_effect=AssertionError('Ancien moteur')), \
                patch('web_recognition.guard_uploaded_prediction', side_effect=AssertionError('Ancien rejet')):
            payload = predict_uploaded_photo(self.content, 'objects.png', bundle)
        predict.assert_called_once()
        self.assertEqual(payload['result']['image'], 'objects.png')

    def test_unsupported_region_has_no_confident_category_tag(self):
        self.result['detections'][0].update(label='indetermine', candidate_label='poivron',
                                           recognition_status='outside_training_support')
        self.result['classes_presentes'] = []
        with patch('web_recognition.predict_photo', return_value=(self.result, self.original, self.mask)):
            payload = predict_uploaded_photo(self.content, 'image.png', object())
        pixels = np.asarray(Image.open(io.BytesIO(payload['image'])))
        np.testing.assert_array_equal(pixels, np.asarray(self.original))
        self.assertFalse(np.any(np.all(pixels == [24, 160, 112], axis=2)))
        self.assertEqual(payload['result']['classes_presentes'], [])

    def test_inference_failure_cleans_up_uploaded_file(self):
        paths = []

        def fail(path, bundle):
            paths.append(path)
            raise ValueError('Échec du classifieur')

        with patch('web_recognition.predict_photo', side_effect=fail):
            with self.assertRaisesRegex(ValueError, 'classifieur'):
                predict_uploaded_photo(self.content, 'photo.png', object())
        self.assertFalse(paths[0].parent.exists())

    def test_isolated_banana_tip_is_not_kept_as_an_additional_fruit(self):
        root = Path(__file__).resolve().parents[1]
        source = root / 'data/processed/img019.png'
        if not source.exists() or not (root / 'models/fruit_classifier.joblib').exists():
            self.skipTest('Image de régression ou modèle local absent.')
        payload = predict_uploaded_photo(source.read_bytes(), 'fruit_isole.png')
        self.assertEqual([d['label'] for d in payload['result']['detections']], ['banane'])

    @unittest.skipUnless(os.environ.get('FRUIT_REGRESSION_PHOTO'),
                         'Photo de régression privée : définir FRUIT_REGRESSION_PHOTO.')
    def test_private_external_photo_has_two_distinct_fruit_predictions(self):
        # Le fichier reste hors du dépôt et hors de l'apprentissage. Le nom
        # fourni au moteur est volontairement indépendant de sa provenance.
        source = Path(os.environ['FRUIT_REGRESSION_PHOTO'])
        payload = predict_uploaded_photo(source.read_bytes(), 'photo_externe.jpg')
        detections = payload['result']['detections']
        self.assertEqual(sorted(d['label'] for d in detections), ['banane', 'pomme'])
        self.assertTrue(all(d['contours'] for d in detections))
        self.assertEqual(payload['result']['image'], 'photo_externe.jpg')


if __name__ == '__main__':
    unittest.main()
