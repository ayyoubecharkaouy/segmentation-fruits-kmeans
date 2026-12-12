"""Contrats des imports web et de la comparaison K-means du sujet."""

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from web_inference import SPACES, analyse_image, validate_upload


def png_bytes(uniform=False):
    pixels = np.full((24, 24, 3), 255, dtype=np.uint8)
    if not uniform:
        yy, xx = np.mgrid[:24, :24]
        pixels[:12, :12] = [200, 30, 20]
        pixels[12:, :12] = [230, 200, 20]
        pixels[:12, 12:] = [20, 130, 40]
        pixels = (pixels.astype(int) - (xx % 4 + yy % 3)[..., None]).clip(0, 255).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format='PNG')
    return stream.getvalue()


class WebInferenceTests(unittest.TestCase):
    def test_invalid_or_empty_upload_never_runs_kmeans(self):
        with patch('web_inference.segment_kmeans') as fit:
            for content in (b'', 'ceci n’est pas une image'.encode('utf-8')):
                with self.assertRaises(ValueError):
                    analyse_image(content, 'fake.png')
            fit.assert_not_called()

    def test_oversized_upload_is_rejected(self):
        with patch('web_inference.MAX_UPLOAD_BYTES', 2):
            with self.assertRaisesRegex(ValueError, '20 Mo'):
                validate_upload(png_bytes())

    def test_extreme_dimensions_are_rejected_before_inference(self):
        with patch('web_inference.MAX_IMAGE_PIXELS', 100):
            with self.assertRaisesRegex(ValueError, 'millions de pixels'):
                validate_upload(png_bytes())

    def test_unsupported_format_is_rejected(self):
        stream = io.BytesIO()
        Image.new('RGB', (4, 4)).save(stream, format='BMP')
        with self.assertRaisesRegex(ValueError, 'Format non pris en charge'):
            validate_upload(stream.getvalue())

    def test_invalid_k_values_are_rejected(self):
        for ks in ((), (2,), (7,), (3, 3), (True,)):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                analyse_image(png_bytes(), 'photo.png', ks)

    def test_mpo_jpeg_uses_primary_image_and_preserves_exif_orientation(self):
        primary = Image.new('RGB', (40, 24), 'red')
        primary.paste('green', (20, 0, 40, 24))
        secondary = Image.new('RGB', (40, 24), 'black')
        exif = Image.Exif()
        exif[274] = 6
        buffer = io.BytesIO()
        primary.save(buffer, format='MPO', save_all=True, append_images=[secondary], exif=exif)
        content = buffer.getvalue()
        with Image.open(io.BytesIO(content)) as image:
            self.assertEqual(image.format, 'MPO')
            self.assertEqual(image.n_frames, 2)
        validate_upload(content)
        payload = analyse_image(content, 'photo.jpg', (3,))
        self.assertEqual(payload['result']['original_size'], [24, 40])
        self.assertEqual(len(payload['result']['metrics']), 3)
        with Image.open(io.BytesIO(payload['original'])) as image:
            self.assertEqual(image.size, (24, 40))
            self.assertGreater(np.asarray(image)[..., 0].mean(), 70)
            self.assertGreater(np.asarray(image)[..., 1].mean(), 40)

    def test_all_twelve_configurations_export_usable_maps_and_rgb_images(self):
        payload = analyse_image(png_bytes(), '../../corbeille.png')
        result = payload['result']
        self.assertEqual(result['image'], 'corbeille.png')
        self.assertEqual({(r['color_space'], r['k']) for r in result['metrics']},
                         {(space, k) for space in SPACES for k in (3, 4, 5, 6)})
        self.assertEqual(result['processing_size'], [24, 24])
        self.assertNotIn('detections', result)
        self.assertNotIn('total_fruits', result)
        with zipfile.ZipFile(io.BytesIO(payload['archive'])) as archive:
            metadata = json.loads(archive.read('parametres_et_mesures.json'))
            self.assertEqual(metadata['parameters']['seed'], 42)
            self.assertEqual(metadata['parameters']['silhouette_sample_size'], 576)
            self.assertEqual(len(archive.namelist()), 39)
            self.assertEqual(archive.read('mesures.csv'), payload['csv'])
            for row in result['metrics']:
                stem = f"{row['color_space']}_k{row['k']}_seed42"
                labels = np.load(io.BytesIO(archive.read(f'{stem}_labels.npy')), allow_pickle=False)
                self.assertEqual(labels.shape, (24, 24))
                self.assertLess(int(labels.max()), row['k'])
                self.assertGreaterEqual(row['mse_rgb'], 0)
                self.assertTrue(-1 <= row['silhouette'] <= 1)
                with Image.open(io.BytesIO(archive.read(f'{stem}_couleurs.png'))) as image:
                    pixels = np.asarray(image).reshape(-1, 3)
                    self.assertLessEqual(len(np.unique(pixels, axis=0)), row['k'])

    def test_uniform_image_reports_undefined_silhouette_without_invalid_json(self):
        payload = analyse_image(png_bytes(uniform=True), 'C:\\photos\\fruits.png', (3,))
        self.assertEqual(payload['result']['image'], 'fruits.png')
        for row in payload['result']['metrics']:
            self.assertIsNone(row['silhouette'])
            self.assertEqual(row['observed_clusters'], 1)
            self.assertAlmostEqual(row['mse_rgb'], 0)
        with zipfile.ZipFile(io.BytesIO(payload['archive'])) as archive:
            self.assertNotIn(b'NaN', archive.read('parametres_et_mesures.json'))


if __name__ == '__main__':
    unittest.main()
