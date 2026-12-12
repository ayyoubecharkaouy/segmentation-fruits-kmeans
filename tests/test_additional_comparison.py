"""Refuser la réutilisation d'une archive non alignée ou incohérente."""

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_additional_images as study


class ArchiveValidationTests(unittest.TestCase):
    def make_archive(self, folder, wrong_pixels=False, wrong_labels=False):
        rgb = np.ones((20, 24, 3), np.float32)
        rgb[6:14, 8:16] = [1, 0, 0]
        photo = folder / 'photo.png'
        Image.fromarray((rgb * 255).astype(np.uint8)).save(photo)
        labels = np.zeros((20, 24), np.uint8)
        labels[6:14, 8:16] = 1
        rows = []
        path = folder / 'export.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            buffer = io.BytesIO()
            pixels = np.zeros_like(rgb) if wrong_pixels else rgb
            Image.fromarray((pixels * 255).astype(np.uint8)).save(buffer, format='PNG')
            archive.writestr('image_preparee.png', buffer.getvalue())
            for space in study.SPACES:
                for k in (3, 4, 5, 6):
                    rows.append(dict(color_space=space, k=k, seed=42, mse_rgb=0))
                    buffer = io.BytesIO()
                    values = labels.copy()
                    if wrong_labels:
                        values[0, 0] = 99
                    np.save(buffer, values, allow_pickle=False)
                    archive.writestr(f'{space}_k{k}_seed42_labels.npy', buffer.getvalue())
            archive.writestr('parametres_et_mesures.json', json.dumps(dict(image='photo.png', original_size=[24, 20],
                parameters=dict(seed=42, n_init=10, max_iter=300, init='k-means++', algorithm='lloyd'), metrics=rows)))
        return path, photo

    def test_consistent_twelve_maps_can_be_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, photo = self.make_archive(Path(temporary))
            self.assertEqual(len(study.validate_archive(path, photo)), 12)

    def test_another_image_cannot_reuse_the_same_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, photo = self.make_archive(Path(temporary), wrong_pixels=True)
            with self.assertRaisesRegex(ValueError, 'Pixels'):
                study.validate_archive(path, photo)

    def test_invalid_group_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, photo = self.make_archive(Path(temporary), wrong_labels=True)
            with self.assertRaisesRegex(ValueError, 'Carte de groupes'):
                study.validate_archive(path, photo)


if __name__ == '__main__':
    unittest.main()
