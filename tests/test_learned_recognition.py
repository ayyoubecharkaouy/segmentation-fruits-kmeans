"""Garde-fous des références et de la séparation spatiale du nouveau candidat."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from skimage.draw import disk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from learned_recognition_data import instance_masks, pixel_labels
from learned_recognition import pixel_features, spatial_instances, classify_instances, predict_learned_photo, source_hash


class LearnedReferencesTests(unittest.TestCase):
    def test_unannotated_pixels_are_unknown_until_scene_is_complete(self):
        target = np.zeros((20, 30), bool); target[4:12, 5:14] = True
        negative = np.zeros_like(target); negative[10:18, 12:22] = True
        scene = dict(rgb=np.zeros((20, 30, 3)), complete=False,
                     references=[dict(label='pomme', mask=target), dict(label='autre', mask=negative)])
        labels = pixel_labels(scene)
        self.assertEqual(labels[0, 0], -1)
        self.assertTrue(np.all(labels[target] == 1))
        self.assertTrue(np.all(labels[negative & ~target] == 0))
        scene['complete'] = True
        self.assertEqual(pixel_labels(scene)[0, 0], 0)

    def test_disconnected_visible_fragments_keep_one_identity(self):
        annotation = dict(imageWidth=60, imageHeight=40, shapes=[
            dict(label='banane', group_id=1, points=[[2,2],[12,2],[12,12],[2,12]], shape_type='polygon'),
            dict(label='banane', group_id=1, points=[[30,20],[45,20],[45,35],[30,35]], shape_type='polygon'),
            dict(label='autre', group_id=2, points=[[0,0],[50,0],[50,38],[0,38]], shape_type='polygon')])
        refs = instance_masks(annotation)
        self.assertEqual(len(refs), 2)
        target = next(r['mask'] for r in refs if r['label'] == 'banane')
        other = next(r['mask'] for r in refs if r['label'] == 'autre')
        self.assertTrue(target[5,5] and target[25,35])
        self.assertFalse(np.any(target & other))

    def test_same_instance_cannot_have_conflicting_labels(self):
        annotation = dict(imageWidth=20, imageHeight=20, shapes=[
            dict(label=c, group_id=1, points=[[1,1],[10,1],[10,10]], shape_type='polygon')
            for c in ('banane','pomme')])
        with self.assertRaises(ValueError):
            instance_masks(annotation)

    def test_objects_can_be_kept_for_later_rejection_without_promoting_background(self):
        other=np.zeros((20,30),bool);other[2:8,3:10]=True
        background=np.zeros_like(other);background[12:18,20:28]=True
        scene=dict(rgb=np.zeros((20,30,3)),complete=False,references=[
            dict(label='autre',mask=other),dict(label='autre',mask=background,is_background=True)])
        labels=pixel_labels(scene,include_non_targets=True)
        self.assertTrue(np.all(labels[other]==1))
        self.assertTrue(np.all(labels[background]==0))
        self.assertEqual(labels[0,0],-1)


class LearnedInstancesTests(unittest.TestCase):
    def test_photo_name_does_not_change_inference_and_no_annotation_is_read(self):
        class PixelClassifier:
            classes_ = np.array([0,1])
            def predict_proba(self, values):
                positive = ((values[:,0] > .6) & (values[:,1] < .2)).astype(float)
                return np.c_[1-positive,positive]
        class RegionClassifier:
            classes_ = np.array(['autre','banane','poivron','pomme'])
            def predict_proba(self, values):
                return np.tile([.01,.01,.01,.97],(len(values),1))
        pixels = np.full((100,140,3),230,np.uint8)
        for center in ((50,35),(50,105)):
            rr,cc=disk(center,20,shape=pixels.shape[:2]);pixels[rr,cc]=[205,25,25]
        bundle=dict(source_sha256=source_hash(),protocol_sha256='frozen',pixel_estimator=PixelClassifier(),
                    region_estimator=RegionClassifier(),config=dict(pixel_threshold=.55,split_instances=True,min_score=.4))
        with tempfile.TemporaryDirectory() as directory:
            results=[]
            for name in ('banane_img001.png','arbitrary_external.png'):
                path=Path(directory)/name;Image.fromarray(pixels).save(path)
                with patch('pathlib.Path.read_text',side_effect=AssertionError('Annotation consultée à l’inférence')):
                    result,_,_=predict_learned_photo(path,bundle)
                results.append(result['detections'])
        self.assertEqual(results[0],results[1])
        self.assertEqual([d['label'] for d in results[0]],['pomme','pomme'])

    def test_evaluation_does_not_count_a_correct_apple_as_two_other_false_positives(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from train_learned_recognition import evaluate
        class Classifier:
            classes_ = np.array(['autre','banane','poivron','pomme'])
            def predict_proba(self, values):
                return np.tile([.01,.01,.01,.97],(len(values),1))
        mask = np.zeros((40,50),bool); mask[5:30,10:40]=True
        scene = dict(image_id='example',complete=True,rgb=np.zeros((40,50,3)),domain='real',
                     references=[dict(label='pomme',mask=mask)])
        config = dict(pixel_threshold=.55,split_instances=False,min_score=.4)
        cache = {('example',.55,False):([mask],np.zeros((1,733)),mask.astype(float))}
        result = evaluate(dict(region_estimator=Classifier(),config=config),[scene],cache)
        self.assertEqual(sum(r['tp'] for r in result['rows']),1)
        self.assertEqual(sum(r['fp'] for r in result['rows']),0)
        self.assertEqual(sum(r['fn'] for r in result['rows']),0)

    def test_same_colour_separate_objects_remain_separate(self):
        rgb = np.full((100, 140, 3), .9, np.float32)
        support = np.zeros((100, 140), np.float32)
        for center in ((50,35),(50,105)):
            rr, cc = disk(center, 20, shape=support.shape)
            support[rr,cc] = .95; rgb[rr,cc] = [.8,.1,.1]
        masks = spatial_instances(rgb, support)
        self.assertEqual(len(masks), 2)
        self.assertFalse(np.any(masks[0] & masks[1]))

    def test_watershed_separates_contact_without_colour_label_as_instance(self):
        rgb = np.full((100,140,3), .9, np.float32)
        support = np.zeros((100,140), np.float32)
        for center in ((50,40),(50,82)):
            rr, cc = disk(center, 22, shape=support.shape)
            support[rr,cc] = .95; rgb[rr,cc] = [.8,.1,.1]
        masks = spatial_instances(rgb, support)
        self.assertEqual(len(masks), 2)
        self.assertFalse(np.any(masks[0] & masks[1]))

    def test_features_are_finite_for_uniform_and_tiny_photos(self):
        for shape in ((1,1,3),(40,70,3)):
            values = pixel_features(np.full(shape, .5, np.float32))
            self.assertEqual(values.shape, (*shape[:2],30))
            self.assertTrue(np.isfinite(values).all())

    def test_explicit_other_class_is_rejected_instead_of_forcing_fruit(self):
        class OtherClassifier:
            classes_ = np.array(['autre','banane','poivron','pomme'])
            def predict_proba(self, vectors):
                return np.tile([.9,.04,.03,.03], (len(vectors),1))
        rgb = np.full((60,80,3), .4, np.float32)
        mask = np.zeros((60,80),bool); mask[10:50,15:65] = True
        accepted, rejected = classify_instances(dict(region_estimator=OtherClassifier(), config=dict(min_score=.4)),rgb,[mask])
        self.assertEqual(accepted, [])
        self.assertEqual(rejected[0]['reason'], 'non_target')


if __name__ == '__main__':
    unittest.main()
