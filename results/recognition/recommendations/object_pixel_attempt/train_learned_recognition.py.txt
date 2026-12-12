"""Apprentissage train, choix sur validation, puis diagnostic des scènes réservées."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from learned_recognition_data import build_scenes, pixel_labels, DIRECTORY
from learned_recognition import (METHOD, MODEL, MAX_SIDE, REGION_COLUMNS, source_hash, pixel_features,
    foreground_probability, spatial_instances, classify_instances, predict_arrays)
from recognition import CLASSES
from region_recognition import extract_features, _augment
from recognition_protocol import digest, save_json
from general_recognition import mask_bbox
from evaluate_recognition import match_detections, box_iou
from recognition_benchmark import mask_iou

OUTPUT = ROOT / 'results/recognition/recommendations'


def training_pixels(scenes, include_non_targets=False):
    rng = np.random.default_rng(42)
    values, labels, weights, audit = [], [], [], []
    for scene in scenes:
        if scene['split'] != 'train':
            raise ValueError('Pixels hors apprentissage.')
        known = pixel_labels(scene,include_non_targets).ravel()
        for augmentation, rgb in [('original', scene['rgb']),
                                  ('exposure', np.clip(scene['rgb'] * rng.uniform(.75, 1.25), 0, 1))]:
            features = pixel_features(rgb).reshape(-1, 30)
            for target in (0, 1):
                indices = np.flatnonzero(known == target)
                indices = rng.choice(indices, min(900, len(indices)), replace=False)
                if not len(indices):
                    continue
                values.append(features[indices]); labels.extend([target] * len(indices))
                # Chaque photo a le même poids par catégorie présente.
                weights.extend([1 / len(indices)] * len(indices))
                audit.append(dict(image_id=scene['image_id'], label=target, n_pixels=len(indices),
                                  augmentation=augmentation, quality=scene['quality']))
    labels = np.asarray(labels)
    weights = np.asarray(weights)
    for target in (0, 1):
        weights[labels == target] /= weights[labels == target].sum()
    return np.concatenate(values), labels, weights * len(weights) / 2, audit


def training_regions(scenes):
    values, labels, records = [], [], []
    for scene in scenes:
        if scene['split'] != 'train':
            raise ValueError('Régions hors apprentissage.')
        for ref in scene['references']:
            if ref['mask'].sum() < 30:
                continue
            for variant, rgb, mask in _augment(scene['rgb'], ref['mask']):
                values.append(extract_features(rgb, mask)); labels.append(ref['label'])
                records.append(dict(image_id=scene['image_id'], class_name=ref['label'], augmentation=variant))
    counts = Counter((r['class_name'], r['image_id']) for r in records)
    images = {label: len({r['image_id'] for r in records if r['class_name'] == label}) for label in set(labels)}
    weights = np.array([1 / (images[r['class_name']] * counts[r['class_name'], r['image_id']]) for r in records])
    weights *= len(weights) / weights.sum()
    return np.stack(values), np.asarray(labels), weights, records


def classifiers():
    for name, estimator in (
        ('forest', RandomForestClassifier(n_estimators=180, min_samples_leaf=2, max_features=.7, random_state=42, n_jobs=1)),
        ('svm_c1', SVC(C=1, gamma='scale', probability=True, random_state=42)),
        ('svm_c3', SVC(C=3, gamma='scale', probability=True, random_state=42)),
    ):
        steps = [('select', ColumnTransformer([('features', 'passthrough', REGION_COLUMNS)]))]
        if name.startswith('svm'):
            steps.append(('scale', StandardScaler()))
        yield name, Pipeline(steps + [('classifier', estimator)])


def evaluate(bundle, scenes, cached=None):
    rows, images, oracle = [], [], []
    for scene in scenes:
        if not scene['complete']:
            continue
        if cached is None:
            detections, masks, probability, rejected = predict_arrays(scene['rgb'], bundle)
        else:
            masks, vectors, probability = cached[scene['image_id'], bundle['config']['pixel_threshold'], bundle['config']['split_instances']]
            classifier = bundle['region_estimator']
            scores = classifier.predict_proba(vectors) if len(vectors) else []
            detections, rejected = [], []
            for i, score in enumerate(scores):
                label = str(classifier.classes_[int(np.argmax(score))])
                if label != 'autre' and max(score) >= bundle['config']['min_score']:
                    detections.append(dict(label=label, score=float(max(score)), bbox=mask_bbox(masks[i]), proposal_index=i))
                else:
                    rejected.append(i)
        refs = [r for r in scene['references'] if r['label'] in CLASSES]
        for category in CLASSES:
            reference = [mask_bbox(r['mask']) for r in refs if r['label'] == category]
            tp, fp, fn = match_detections([d for d in detections if d['label'] == category], reference, category)
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], class_name=category,
                             tp=tp, fp=fp, fn=fn, n_reference=len(reference)))
        target = pixel_labels(scene,bundle.get('pixel_foreground')=='visible_objects') == 1
        foreground = probability >= bundle['config']['pixel_threshold']
        best = [max((mask_iou(r['mask'], m) for m in masks), default=0) for r in refs]
        image_rows = rows[-3:]
        images.append(dict(image_id=scene['image_id'], domain=scene['domain'],
            n_reference=len(refs), n_predictions=len(detections), n_proposals=len(masks), n_rejected=len(rejected),
            foreground_iou=mask_iou(target, foreground), proposal_recall_mask_iou_50=float(np.mean(np.array(best) >= .5)) if best else None,
            **{key: sum(row[key] for row in image_rows) for key in ('tp', 'fp', 'fn')}))
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['domain', 'class_name'])[['tp', 'fp', 'fn', 'n_reference']].sum().reset_index()
    for key, denominator in (('precision', summary.tp + summary.fp), ('recall', summary.tp + summary.fn)):
        summary[key] = np.divide(summary.tp, denominator, out=np.zeros(len(summary)), where=denominator != 0)
    denominator = 2*summary.tp + summary.fp + summary.fn
    summary['f1'] = np.divide(2*summary.tp, denominator, out=np.zeros(len(summary)), where=denominator != 0)
    domain_f1 = {}
    for domain, group in summary.groupby('domain'):
        tp, fp, fn = (int(group[key].sum()) for key in ('tp', 'fp', 'fn'))
        domain_f1[domain] = 2*tp / max(1, 2*tp+fp+fn)
    return dict(rows=rows, images=images, per_class=summary.to_dict('records'), domain_micro_f1=domain_f1,
                objective=min(domain_f1.values()), mean_f1=float(np.mean(list(domain_f1.values()))))


def evaluate_oracle(bundle, scenes):
    rows = []
    for scene in scenes:
        if not scene['complete']:
            continue
        for ref in scene['references']:
            if ref['mask'].sum() < 30:
                continue
            scores = bundle['region_estimator'].predict_proba(extract_features(scene['rgb'], ref['mask'])[None])[0]
            label = str(bundle['region_estimator'].classes_[scores.argmax()])
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], expected=ref['label'],
                             predicted=label, score=float(max(scores)), correct=label == ref['label']))
    return rows


def export(evaluation, split):
    for key in ('rows', 'images', 'per_class'):
        pd.DataFrame(evaluation[key]).to_csv(OUTPUT / f'learned_{split}_{key}.csv', index=False)
    save_json(OUTPUT / f'learned_{split}_summary.json', {k:v for k,v in evaluation.items() if k not in ('rows','images','per_class')})


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--foreground-objects', action='store_true',
                        help='Conserver les objets non cibles annotés au premier plan avant leur classification.')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scenes, protocol = build_scenes()
    if args.evaluate_only:
        from learned_recognition import load_learned_classifier
        bundle = load_learned_classifier()
        if bundle['protocol_sha256'] != digest(ROOT / DIRECTORY / 'protocol.json'):
            raise ValueError('Le protocole a changé.')
    else:
        print('Apprentissage des pixels connus de train…', flush=True)
        x, y, weights, pixel_audit = training_pixels(scenes['train'],args.foreground_objects)
        print(f'{len(y)} pixels connus, {x.shape[1]} caractéristiques ; forêt en cinq lots…', flush=True)
        cache_key = hashlib.sha256((source_hash() + digest(ROOT/'src/learned_recognition_data.py')
            + digest(Path(__file__)) + digest(ROOT/DIRECTORY/'protocol.json') + str(args.foreground_objects)).encode()).hexdigest()
        pixel_cache = OUTPUT/'cache'/f'pixels_{cache_key}.joblib'
        pixel_cache.parent.mkdir(parents=True,exist_ok=True)
        pixel = (joblib.load(pixel_cache) if pixel_cache.exists() else
                 RandomForestClassifier(n_estimators=10, min_samples_leaf=6, max_depth=14,
                                        max_features='sqrt', random_state=42, n_jobs=1, warm_start=True))
        completed = len(getattr(pixel,'estimators_',[]))
        for trees in range(10,51,10):
            if trees <= completed:
                continue
            pixel.set_params(n_estimators=trees)
            pixel.fit(x, y, sample_weight=weights)
            joblib.dump(pixel,pixel_cache,compress=3)
            print(f'Forêt de pixels : {trees}/50 arbres sauvegardés.',flush=True)
        print(f'{len(y)} pixels ; extraction des régions train…', flush=True)
        x, y, weights, region_audit = training_regions(scenes['train'])
        candidates = []
        for name, classifier in classifiers():
            classifier.fit(x, y, classifier__sample_weight=weights)
            candidates.append((name, classifier))
        print(f'{len(y)} régions augmentées ; sélection sur validation…', flush=True)
        cache = {}
        for scene in scenes['validation']:
            probability = foreground_probability(scene['rgb'], pixel)
            for threshold in (.4, .55, .7):
                for split in (False, True):
                    masks = spatial_instances(scene['rgb'], probability, threshold, split)
                    vectors = np.stack([extract_features(scene['rgb'], m) for m in masks]) if masks else np.empty((0, 733))
                    cache[scene['image_id'], threshold, split] = masks, vectors, probability
        bundle = dict(localisation=METHOD, pixel_estimator=pixel,
            pixel_foreground='visible_objects' if args.foreground_objects else 'target_fruits',
            source_sha256=source_hash(), protocol_sha256=digest(ROOT / DIRECTORY / 'protocol.json'),
            dataset_source_sha256=digest(ROOT / 'src/learned_recognition_data.py'),
            trainer_sha256=digest(Path(__file__)), max_side=MAX_SIDE,
            scene_splits={split: sorted({s for row in protocol['images'] if row['split']==split for s in [row['scene_id']]})
                          for split in ('train','validation','test')},
            training_image_ids=sorted(s['image_id'] for s in scenes['train']),
            independent_test=False, reference_quality='approximate_visible_polygons')
        selection, best, chosen = [], None, None
        for name, classifier in candidates:
            for threshold in (.4, .55, .7):
                for split in (False, True):
                    for score in (.4, .55):
                        config = dict(classifier=name, pixel_threshold=threshold, split_instances=split, min_score=score)
                        trial = {**bundle, 'region_estimator': classifier, 'config': config}
                        result = evaluate(trial, scenes['validation'], cache)
                        selection.append({**config, **{k: result[k] for k in ('objective','mean_f1','domain_micro_f1')}})
                        rank = (result['objective'], result['mean_f1'], -sum(r['fp'] for r in result['rows']))
                        if best is None or rank > best:
                            best, chosen = rank, trial
        bundle = chosen
        print('Configuration figée :', bundle['config'], 'validation :', best, flush=True)
        # Figé et écrit AVANT toute lecture des performances test.
        joblib.dump(bundle, MODEL, compress=3)
        save_json(OUTPUT / 'learned_selection.json', dict(selection_criterion='Worst domain micro F1, mean domain F1, fewer false positives; validation only',
                  selected=bundle['config'], candidates=selection, pixel_foreground=bundle['pixel_foreground'],model_sha256=digest(MODEL)))
        save_json(OUTPUT / 'learned_training_audit.json', dict(pixel_samples=pixel_audit, regions=region_audit,
                  source_sha256=bundle['source_sha256'], protocol_sha256=bundle['protocol_sha256'],
                  source_scenes=bundle['scene_splits'], independent_test=False))
    for split in ('validation', 'test'):
        print(f'Évaluation figée : {split}…', flush=True)
        result = evaluate(bundle, scenes[split])
        export(result, split)
        pd.DataFrame(evaluate_oracle(bundle, scenes[split])).to_csv(OUTPUT / f'learned_{split}_oracle.csv', index=False)
        print(split, result['domain_micro_f1'], flush=True)


if __name__ == '__main__':
    main()
