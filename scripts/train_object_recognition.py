"""Réentraîner les propositions complètes, avec sélection sur validation seulement."""
import json
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from object_recognition import (MODEL, METHOD, SOURCE_SHA256, COLUMNS, complete_proposals,
                                make_classifier, detections_from_objects)
from balanced_recognition import COLUMNS as TEXTURE_COLUMNS
from additional_training import collect_additional_positives
from recognition import CLASSES, load_photo
from region_recognition import extract_features, _augment, _fit_classifier, _binary_weights
from recognition_protocol import load_protocol, collect_partition_examples, digest, save_json
from recognition_benchmark import (partition_scenes, mask_iou, summarize_detection_rows,
                                    export_evaluation, source_hash)
from general_recognition import mask_bbox
from evaluate_recognition import match_detections, object_classification_pairs, box_iou

OUTPUT = ROOT / 'results/recognition/complete_objects'


def selection_key(evaluation, area_power):
    """La moyenne ne doit pas cacher une catégorie entièrement oubliée."""
    real = [row for row in evaluation['per_class'] if row['domain'] == 'real_complete']
    covered = {row['class_name'] for row in real if row['tp'] > 0}
    coverage = covered == set(CLASSES)
    return coverage, evaluation['selection_score'], -evaluation['false_positives'], area_power


def describe(scene, family='hybrid'):
    import hashlib
    rgb = scene['rgb']
    key = hashlib.sha256((SOURCE_SHA256 + source_hash() + family).encode() + str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    path = OUTPUT / 'cache' / f'{scene["image_id"]}_{key[:16]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return list(data['masks']), data['vectors']
    masks = complete_proposals(rgb, family)
    vectors = np.stack([extract_features(rgb, m) for m in masks]) if masks else np.empty((0, 733), np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, masks=np.stack(masks) if masks else np.empty((0, *rgb.shape[:2]), bool), vectors=vectors)
    return masks, vectors


def evaluate(bundle, scenes, name):
    rows, images, pairs = [], [], []
    for scene in scenes:
        masks, vectors = describe(scene, bundle['proposal_family'])
        detections = detections_from_objects(bundle, masks, vectors)
        boxes = [mask_bbox(r['mask']) for r in scene['references']]
        labels = [r['label'] for r in scene['references']]
        for label in CLASSES:
            predictions = [d for d in detections if d['label'] == label]
            refs = [b for b, c in zip(boxes, labels) if c == label]
            tp, fp, fn = match_detections(predictions, refs, label, threshold=.5)
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], class_name=label,
                             tp=tp, fp=fp, fn=fn, n_reference=len(refs), n_predictions=len(predictions)))
        tp, fp, fn = match_detections(detections, boxes, labels)
        covered = sum(max((box_iou(b, mask_bbox(m)) for m in masks), default=0) >= .5 for b in boxes)
        images.append(dict(image_id=scene['image_id'], domain=scene['domain'], tp=tp, fp=fp, fn=fn,
                           n_reference=len(boxes), n_predictions=len(detections), n_proposals=len(masks),
                           proposal_recall=covered / len(boxes) if boxes else None))
        pairs.extend(object_classification_pairs(detections, boxes, labels))
    summaries, macro = summarize_detection_rows(rows)
    empty = [r for r in images if not r['n_reference']]
    return dict(config=dict(name=name, classifier=bundle['classifier'], object_threshold=bundle['object_threshold'],
                            rank_area_power=bundle['rank_area_power'], proposal_family=bundle['proposal_family']), rows=rows, per_image=images,
                per_class=summaries, confusion_pairs=pairs, domain_macro_f1=macro,
                selection_score=min(macro.values()), false_positives=sum(r['fp'] for r in rows),
                empty_images=len(empty), false_positives_per_empty_image=np.mean([r['fp'] for r in empty]) if empty else None)


@threadpool_limits.wrap(limits=1)
def main(refit=False):
    report = OUTPUT / 'refit' if refit else OUTPUT
    report.mkdir(parents=True, exist_ok=True)
    frozen_selection = json.loads((OUTPUT / 'selection.json').read_text()) if refit else None
    if refit and (digest(MODEL) != frozen_selection['model_sha256'] or
                  SOURCE_SHA256 != frozen_selection['object_source_sha256']):
        raise ValueError('Le candidat sélectionné a changé avant le réentraînement.')
    parent = json.loads((ROOT / 'results/recognition/generalization/selection.json').read_text())
    protocol_path = ROOT / 'data/recognition_benchmark/protocol.json'
    if source_hash() != parent['source_sha256'] or digest(protocol_path) != parent['protocol_sha256']:
        raise ValueError('Le protocole parent ou son code a changé.')
    protocol = load_protocol()
    examples = collect_partition_examples(ROOT, protocol)
    additional_examples, additional_audit = collect_additional_positives(ROOT, protocol)
    if refit and additional_audit != frozen_selection['additional_training']:
        raise ValueError('La revue des données a changé depuis la sélection.')
    print('Positifs supplémentaires revus :', len(additional_examples), 'régions ;', len(additional_audit['images']), 'images.', flush=True)
    train = partition_scenes(ROOT, protocol, examples, 'train')
    validation = partition_scenes(ROOT, protocol, examples, 'validation')
    fit_splits = ('train', 'validation') if refit else ('train',)
    if refit:
        train += validation
    class_x, class_records, object_x, object_y, object_records = [], [], [], [], []

    def positive(rgb, mask, record, include_objectness=True):
        for augmentation, pixels, changed in _augment(rgb, mask):
            vector = extract_features(pixels, changed)
            row = {**record, 'augmentation': augmentation}
            class_x.append(vector)
            class_records.append(row)
            if include_objectness:
                object_x.append(vector)
                object_y.append(1)
                object_records.append(row)

    for split in fit_splits:
        for rgb, mask, record in examples[split]:
            positive(rgb, mask, record)
    for rgb, mask, record in additional_examples:
        positive(rgb, mask, record, include_objectness=record['objectness_positive'])
    for i, scene in enumerate(train, 1):
        print(f'Régions train {i}/{len(train)} : {scene["image_id"]}', flush=True)
        row = dict(image_id=scene['image_id'], scene_id='|'.join(scene['parent_scenes']), split=scene['split'])
        for ref in scene['references']:
            if ref['mask'].sum() >= max(30, ref.get('rendered_area', 30) * .65):
                positive(scene['rgb'], ref['mask'], {**row, 'class_name': ref['label']})
        masks, vectors = describe(scene)
        for mask, vector in zip(masks, vectors):
            overlap = max((mask_iou(mask, ref['mask']) for ref in scene['references']), default=0)
            covered = sum(np.count_nonzero(mask & ref['mask']) / max(ref['mask'].sum(), 1) >= .5
                          for ref in scene['references'])
            label = 0 if covered > 1 or overlap <= .35 else 1 if overlap >= .7 else -1
            if label >= 0:
                object_x.append(vector)
                object_y.append(label)
                object_records.append(row)
    index = {r['image_id']: r for r in protocol['images']}
    negatives = json.loads((ROOT / 'data/recognition/background_regions.json').read_text())
    for image_id, entry in negatives.items():
        record = index[image_id]
        if record['split'] not in fit_splits:
            continue
        if digest(ROOT / record['filename']) != entry['image_sha256']:
            raise ValueError('Un exemple négatif a changé.')
        _, rgb = load_photo(ROOT / record['filename'], max_side=256)
        h, w = rgb.shape[:2]
        for a, b, c, d in entry['boxes_normalized']:
            mask = np.zeros((h, w), bool)
            mask[round(b*h):round(d*h), round(a*w):round(c*w)] = True
            if mask.sum() >= 30:
                object_x.append(extract_features(rgb, mask))
                object_y.append(0)
                object_records.append(dict(image_id=image_id, scene_id=record['scene_id'], split=record['split']))
    class_records, object_records = pd.DataFrame(class_records), pd.DataFrame(object_records)
    if not class_records.split.isin(fit_splits).all() or not object_records.split.isin(fit_splits).all():
        raise ValueError('Une partition non autorisée a été utilisée pour ajuster le modèle.')
    class_records.to_csv(report / 'classification_training_ledger.csv', index=False)
    object_records.assign(object_label=object_y).to_csv(report / 'objectness_training_ledger.csv', index=False)
    rejector = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features=.7, random_state=42, n_jobs=1)
    rejector.fit(np.stack(object_x)[:, COLUMNS], object_y,
                 sample_weight=_binary_weights(object_records, np.array(object_y)))
    if refit:
        from object_recognition import load_object_classifier
        selected_bundle = load_object_classifier(MODEL)
        classifier = _fit_classifier(clone(selected_bundle['estimator']), np.stack(class_x),
                                     class_records.class_name, class_records)
        training_scenes = {s for s, split in protocol['scene_splits'].items() if split in fit_splits}
        training_scenes.update(additional_audit['scenes'])
        bundle = {**selected_bundle, 'estimator': classifier, 'objectness_estimator': rejector,
                  'training_scene_ids': sorted(training_scenes), 'validation_scene_ids': [],
                  'selection_validation_scene_ids': selected_bundle['validation_scene_ids'],
                  'selection_model_sha256': frozen_selection['model_sha256'],
                  'training_scope': 'train_and_validation_after_selection'}
        bundle.pop('model_sha256', None)
        destination = ROOT / 'models/fruit_objects_refit.joblib'
        joblib.dump(bundle, destination, compress=3)
        test_scenes = partition_scenes(ROOT, protocol, examples, 'test')
        evaluation = evaluate(bundle, test_scenes, 'refit_fixed_configuration')
        export_evaluation(evaluation, report / 'test')
        save_json(report / 'audit.json', dict(model_sha256=digest(destination),
            selection_model_sha256=frozen_selection['model_sha256'], object_source_sha256=SOURCE_SHA256,
            training_scope=bundle['training_scope'], fit_splits=list(fit_splits),
            classes=list(CLASSES), additional_training=additional_audit,
            protocol_sha256=digest(protocol_path), n_classification_regions=len(class_records),
            test_used_for_fitting=False, independent_real_complex_test=False,
            note='La validation a servi au choix, puis au réentraînement. Ses anciens scores ne mesurent pas ce modèle.',
            diagnostic_domain_macro_f1=evaluation['domain_macro_f1']))
        print('Réentraînement terminé :', destination, evaluation['domain_macro_f1'], flush=True)
        return
    table, best = [], None
    for name in ('balanced_1', 'balanced_10', 'forest', 'linear_1', 'linear_10', 'texture_forest'):
        if name.startswith('linear_'):
            candidate = make_classifier(name.replace('linear_', 'balanced_'))
            candidate.set_params(classifier__kernel='linear')
        elif name == 'texture_forest':
            candidate = Pipeline([('select', ColumnTransformer([('features', 'passthrough', TEXTURE_COLUMNS)])),
                                  ('classifier', RandomForestClassifier(n_estimators=200, min_samples_leaf=1,
                                                                       max_features=.7, random_state=42, n_jobs=1))])
        else:
            candidate = make_classifier(name)
        classifier = _fit_classifier(candidate, np.stack(class_x), class_records.class_name, class_records)
        for family in ('complete', 'hybrid'):
            for threshold in (.4, .6):
                for area in (0., .5):
                    bundle = dict(estimator=classifier, objectness_estimator=rejector, objectness_columns=COLUMNS,
                                  classifier=name, min_score=.45, object_threshold=threshold, rank_area_power=area,
                                  proposal_family=family)
                    label = f'{name}_{family}_objects{threshold}_area{area}'
                    result = evaluate(bundle, validation, label)
                    export_evaluation(result, OUTPUT / 'validation' / label)
                    key = selection_key(result, area)
                    table.append(dict(**result['config'], covers_three_real_classes=key[0],
                                      score=result['selection_score'], fp=result['false_positives'],
                                      **result['domain_macro_f1']))
                    print(label, result['selection_score'], result['false_positives'], flush=True)
                    if best is None or key > best[0]:
                        best = key, bundle, result
    pd.DataFrame(table).to_csv(OUTPUT / 'validation_comparison.csv', index=False)
    _, bundle, result = best
    bundle.update(localisation=METHOD, feature_version='color_shape_texture_local_v2', classes=list(CLASSES),
                  object_source_sha256=SOURCE_SHA256, protocol_sha256=digest(protocol_path),
                  parent_source_sha256=source_hash(), additional_training=additional_audit,
                  **{f'{prefix}_scene_ids': sorted(s for s, p in protocol['scene_splits'].items() if p == split)
                     for prefix, split in [('training', 'train'), ('validation', 'validation'), ('test', 'test')]})
    bundle['training_scene_ids'] = sorted(set(bundle['training_scene_ids']) | set(additional_audit['scenes']))
    joblib.dump(bundle, MODEL, compress=3)
    selection = dict(selection_split='validation', config=result['config'], validation_score=result['selection_score'],
                     selection_rule='Couverture des trois classes sur validation réelle, puis F1 du domaine le plus faible, puis faux positifs.',
                     covers_three_real_classes=selection_key(result, bundle['rank_area_power'])[0],
                     additional_training=additional_audit,
                     model_sha256=digest(MODEL), object_source_sha256=SOURCE_SHA256,
                     parent_source_sha256=source_hash(), protocol_sha256=digest(protocol_path),
                     test_previously_used_for_diagnostics=True, independent_real_complex_test=False)
    save_json(OUTPUT / 'selection.json', selection)
    print('Candidat figé ; début du test de diagnostic.', flush=True)
    test = partition_scenes(ROOT, protocol, examples, 'test')
    evaluation = evaluate(bundle, test, 'frozen_complete_objects')
    export_evaluation(evaluation, OUTPUT / 'test')
    save_json(OUTPUT / 'test/protocol_audit.json', dict(**selection,
        images={d: sum(s['domain'] == d for s in test) for d in sorted({s['domain'] for s in test})}))
    print('Test (diagnostic) :', evaluation['domain_macro_f1'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit-train-validation', action='store_true',
                        help='Réentraîner la configuration figée sur train et validation ; garder le test à part.')
    main(parser.parse_args().refit_train_validation)
