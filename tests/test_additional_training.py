"""Revue positive partielle, empreintes et séparation des séances."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from additional_training import collect_additional_positives, REGISTRY
from recognition_protocol import digest, pixel_digest


class AdditionalTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / REGISTRY).parent.mkdir(parents=True)
        (self.root / 'data/raw/source').mkdir(parents=True)
        self.photo = self.root / 'photo.png'
        self.annotation = self.root / 'annotation.json'
        self.raw = self.root / 'raw.jpg'
        Image.new('RGB', (64, 64), 'red').save(self.photo)
        self.write_dated(self.raw, '2026:01:01 10:00:00')
        self.write_dated(self.root / 'data/raw/source/heldout.jpg', '2026:01:02 10:00:00')
        self.annotation.write_text(json.dumps(dict(imageWidth=64, imageHeight=64, shapes=[
            dict(group_id=1, label='pomme', points=[[10,10],[50,10],[50,50],[10,50]])])))
        self.entry = dict(split='train', exhaustive_target_annotation=False, filename='photo.png',
            annotation='annotation.json', raw_filename='raw.jpg', sha256=digest(self.photo),
            annotation_sha256=digest(self.annotation), raw_sha256=digest(self.raw),
            capture_day='20260101', scene_id='additional_scene', class_name='pomme',
            reviewed_group_ids=[1], whole_visible_region_groups=[])
        self.protocol = dict(images=[dict(image_id='heldout', split='validation', pixel_sha256='other')],
                             scene_splits={'heldout_scene':'validation'})
        self.save_registry()

    def tearDown(self):
        self.temporary.cleanup()

    def write_dated(self, path, date):
        exif = Image.Exif()
        exif[306] = date
        Image.new('RGB',(64,64),'white').save(path, exif=exif)

    def save_registry(self):
        (self.root / REGISTRY).write_text(json.dumps(dict(images={'extra':self.entry})))

    def test_partial_review_produces_only_the_selected_training_positive(self):
        samples, audit = collect_additional_positives(self.root, self.protocol)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0][2]['split'], 'train')
        self.assertFalse(samples[0][2]['objectness_positive'])
        self.assertFalse(audit['exhaustive_target_annotation'])

    def test_capture_session_shared_with_validation_is_rejected(self):
        self.write_dated(self.raw, '2026:01:02 10:00:01')
        self.entry.update(raw_sha256=digest(self.raw), capture_day='20260102')
        self.save_registry()
        with self.assertRaisesRegex(ValueError, 'Séance non indépendante'):
            collect_additional_positives(self.root, self.protocol)

    def test_identical_decoded_pixels_in_holdout_are_rejected(self):
        self.protocol['images'][0]['pixel_sha256'] = pixel_digest(self.photo)
        with self.assertRaisesRegex(ValueError, 'Fuite'):
            collect_additional_positives(self.root, self.protocol)

    def test_changed_annotation_requires_another_review(self):
        self.annotation.write_text(self.annotation.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'a changé'):
            collect_additional_positives(self.root, self.protocol)

    def test_positive_review_cannot_be_declared_an_exhaustive_scene(self):
        self.entry['exhaustive_target_annotation'] = True
        self.save_registry()
        with self.assertRaisesRegex(ValueError, 'réservée aux positifs'):
            collect_additional_positives(self.root, self.protocol)


if __name__ == '__main__':
    unittest.main()
