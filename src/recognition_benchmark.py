"""Apprentissage neuf, sélection sur validation et évaluation par objet figée."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from evaluate_recognition import box_iou, match_detections, object_classification_pairs
from general_recognition import METHOD, FEATURE_VERSION, PARAMS, mask_bbox, describe_proposals, detections_from_features
from recognition import CLASSES, ROOT, load_photo
from recognition_protocol import (digest, save_json, prepare_protocol, load_protocol, collect_partition_examples,
                                  read_complete_scene, generate_composites)
from region_recognition import extract_features, region_proposals, _make_classifier, _fit_classifier, _binary_weights

OUTPUT = ROOT / 'results/recognition/generalization'
MODEL = ROOT / 'models/fruit_generalization.joblib'
SYNTHETIC_COUNTS = dict(train=24, validation=9, test=9)


def source_hash():
    sources = ('recognition_protocol.py', 'general_recognition.py', 'recognition_benchmark.py',
               'recognition.py', 'region_recognition.py')
    return hashlib.sha256(b''.join((Path(__file__).parent / n).read_bytes() for n in sources)).hexdigest()


def resize_scene(rgb, references, max_side=PARAMS['max_side']):
    h, w = rgb.shape[:2]
    ratio = min(1, max_side / max(h, w))
    if ratio == 1:
        return rgb, references
    size = (round(w * ratio), round(h * ratio))
    pixels = np.asarray(Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS), np.float32) / 255
    refs = [{**r, 'mask': np.asarray(Image.fromarray(r['mask']).resize(size, Image.Resampling.NEAREST))}
            for r in references]
    return pixels, refs


def partition_scenes(root, protocol, examples, split):
    scenes = []
    for row in protocol['images']:
        if row['split'] != split or not row['annotation_complete']:
            continue
        rgb, references = read_complete_scene(root, row)
        rgb, references = resize_scene(rgb, references)
        domain = 'real_complex_complete' if row['domain'] == 'natural_scene' else 'real_complete'
        scenes.append(dict(image_id=row['image_id'], split=split, domain=domain,
                           rgb=rgb, references=references, parent_scenes=[row['scene_id']]))
    scenes.extend(generate_composites(examples[split], split, SYNTHETIC_COUNTS[split]))
    for scene in scenes:
        if any(protocol['scene_splits'][s] != split for s in scene['parent_scenes']):
            raise ValueError('Une scène parente traverse les partitions.')
    return scenes


def cached_description(scene, mode, output):
    rgb = scene['rgb']
    key = hashlib.sha256(source_hash().encode() + mode.encode() + str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    path = output / 'cache' / f'{scene["image_id"]}_{mode}_{key[:16]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            masks = [m for m in data['masks']]
            vectors = data['features']
    else:
        if mode == 'universal':
            masks, vectors = describe_proposals(rgb)
        else:
            masks, _ = region_proposals(rgb)
            vectors = np.stack([extract_features(rgb, m) for m in masks]) if masks else np.empty((0, 733), np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, masks=np.stack(masks) if masks else np.empty((0, *rgb.shape[:2]), bool), features=vectors)
    if vectors.shape != (len(masks), 733) or any(m.shape != rgb.shape[:2] or m.dtype != bool for m in masks):
        raise ValueError('Cache de propositions incompatible.')
    return masks, vectors


def mask_iou(first, second):
    intersection = np.count_nonzero(first & second)
    union = np.count_nonzero(first | second)
    return intersection / union if union else 0.0


def proposal_object_labels(masks, references):
    """Un fragment intérieur est un mauvais objet, même si sa couleur est fruitée."""
    labels = []
    for mask in masks:
        overlap = max((mask_iou(mask, r['mask']) for r in references), default=0.0)
        covered_instances = sum(np.count_nonzero(mask & r['mask']) / max(r['mask'].sum(), 1) >= 0.5
                                for r in references)
        labels.append(0 if covered_instances > 1 else 1 if overlap >= 0.5 else 0 if overlap <= 0.15 else -1)
    return np.asarray(labels, np.int8)


def summarize_detection_rows(rows):
    summaries = []
    for domain in sorted({r['domain'] for r in rows}):
        for category in CLASSES:
            selected = [r for r in rows if r['domain'] == domain and r['class_name'] == category]
            tp, fp, fn = (sum(r[k] for r in selected) for k in ('tp', 'fp', 'fn'))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            summaries.append(dict(domain=domain, class_name=category, tp=tp, fp=fp, fn=fn,
                                  precision=precision, recall=recall, f1=f1))
    macro = {domain: float(np.mean([r['f1'] for r in summaries if r['domain'] == domain]))
             for domain in sorted({r['domain'] for r in summaries})}
    return summaries, macro


def evaluate_config(bundle, scenes, config, output):
    rows, image_rows, pairs = [], [], []
    for scene in scenes:
        masks, vectors = cached_description(scene, config['proposal_mode'], output)
        predictions = detections_from_features(bundle, masks, vectors,
                                                score_threshold=0.45, object_threshold=config['object_threshold'])
        boxes = [mask_bbox(r['mask']) for r in scene['references']]
        labels = [r['label'] for r in scene['references']]
        for category in CLASSES:
            pred = [d for d in predictions if d['label'] == category]
            ref = [b for b, c in zip(boxes, labels) if c == category]
            tp, fp, fn = match_detections(pred, ref, category, threshold=0.5)
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], class_name=category,
                             tp=tp, fp=fp, fn=fn, n_reference=len(ref), n_predictions=len(pred)))
        proposal_boxes = [mask_bbox(m) for m in masks]
        covered = sum(max((box_iou(b, p) for p in proposal_boxes), default=0) >= 0.5 for b in boxes)
        tp, fp, fn = match_detections(predictions, boxes, labels)
        image_rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], tp=tp, fp=fp, fn=fn,
                               n_reference=len(boxes), n_predictions=len(predictions), n_proposals=len(masks),
                               proposal_recall=covered / len(boxes) if boxes else None))
        pairs.extend(object_classification_pairs(predictions, boxes, labels))
    summaries, macro = summarize_detection_rows(rows)
    # Une réussite sur les fonds simples ne doit pas masquer un échec sur les
    # compositions variées. Choisir sur le domaine de validation le plus faible.
    objective = float(min(macro.values())) if macro else 0.0
    empty = [row for row in image_rows if row['n_reference'] == 0]
    return dict(config=config, rows=rows, per_image=image_rows, per_class=summaries,
                domain_macro_f1=macro, selection_score=objective,
                empty_images=len(empty),
                false_positives_per_empty_image=float(np.mean([r['fp'] for r in empty])) if empty else None,
                confusion_pairs=pairs, false_positives=sum(r['fp'] for r in rows))


def export_evaluation(evaluation, folder):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(evaluation['rows']).to_csv(folder / 'objects_by_image_and_class.csv', index=False)
    pd.DataFrame(evaluation['per_image']).to_csv(folder / 'images.csv', index=False)
    pd.DataFrame(evaluation['per_class']).to_csv(folder / 'precision_recall_f1.csv', index=False)
    confusion = pd.DataFrame(0, index=[*CLASSES, 'hors_reference'], columns=[*CLASSES, 'aucun'])
    for expected, predicted in evaluation['confusion_pairs']:
        confusion.loc[expected, predicted] += 1
    confusion.to_csv(folder / 'object_confusion.csv')
    save_json(folder / 'summary.json', {k: v for k, v in evaluation.items() if k not in ('rows', 'per_image', 'per_class', 'confusion_pairs')})


@threadpool_limits.wrap(limits=1)
def train_benchmark(root=ROOT):
    root = Path(root)
    output = root / 'results/recognition/generalization'
    output.mkdir(parents=True, exist_ok=True)
    protocol = prepare_protocol(root)
    starting_source_hash = source_hash()
    examples = collect_partition_examples(root, protocol)
    training = partition_scenes(root, protocol, examples, 'train')
    validation = partition_scenes(root, protocol, examples, 'validation')
    print('Exemples :', {s: len(x) for s, x in examples.items()}, flush=True)
    class_vectors, class_rows, object_vectors, object_rows, object_y = [], [], [], [], []
    training_image_ids = {record['image_id'] for _, _, record in examples['train']}
    for rgb, mask, record in examples['train']:
        vector = extract_features(rgb, mask)
        class_vectors.append(vector)
        class_rows.append(record)
        object_vectors.append(vector)
        object_rows.append(record)
        object_y.append(1)
    for index, scene in enumerate(training, 1):
        print(f'Apprentissage régions {index}/{len(training)} : {scene["image_id"]}', flush=True)
        row = dict(image_id=scene['image_id'], scene_id='|'.join(scene['parent_scenes']), split='train')
        for ref in scene['references']:
            if ref['mask'].sum() >= max(30, ref.get('rendered_area', 30) * 0.65):
                vector = extract_features(scene['rgb'], ref['mask'])
                class_vectors.append(vector)
                class_rows.append({**row, 'class_name': ref['label']})
                object_vectors.append(vector)
                object_rows.append(row)
                object_y.append(1)
        for mode in ('universal', 'legacy'):
            masks, vectors = cached_description(scene, mode, output)
            labels = proposal_object_labels(masks, scene['references'])
            for vector, label in zip(vectors, labels):
                if label >= 0:
                    object_vectors.append(vector)
                    object_rows.append(row)
                    object_y.append(int(label))
    # Négatifs photographiques explicitement annotés, uniquement des scènes train.
    index = {r['image_id']: r for r in protocol['images']}
    regions = json.loads((root / 'data/recognition/background_regions.json').read_text())
    for image_id, entry in regions.items():
        if index[image_id]['split'] != 'train':
            continue
        row = index[image_id]
        if digest(root / row['filename']) != entry['image_sha256']:
            raise ValueError('Image des régions négatives modifiée.')
        _, rgb = load_photo(root / row['filename'], max_side=PARAMS['max_side'])
        for a, b, c, d in entry['boxes_normalized']:
            h, w = rgb.shape[:2]
            mask = np.zeros((h, w), bool)
            mask[round(b * h):round(d * h), round(a * w):round(c * w)] = True
            if mask.sum() >= 30:
                training_image_ids.add(image_id)
                object_vectors.append(extract_features(rgb, mask))
                object_rows.append(dict(image_id=image_id, scene_id=row['scene_id'], split='train'))
                object_y.append(0)
    x = np.stack(class_vectors)
    records = pd.DataFrame(class_rows)
    object_x, object_y = np.stack(object_vectors), np.asarray(object_y)
    object_records = pd.DataFrame(object_rows)
    if set(object_y) != {0, 1} or set(records.class_name) != set(CLASSES):
        raise ValueError('L’apprentissage doit couvrir les trois catégories et les deux états de région.')
    columns = list(range(61)) + list(range(605, 733))
    rejector = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                     max_features=0.7, random_state=42, n_jobs=1)
    rejector.fit(object_x[:, columns], object_y, sample_weight=_binary_weights(object_records, object_y))
    pd.DataFrame(class_rows).to_csv(output / 'classification_training_ledger.csv', index=False)
    object_records.assign(object_label=object_y).to_csv(output / 'objectness_training_ledger.csv', index=False)
    ledger = [{k: v for k, v in s.items() if k not in ('rgb', 'references')} for s in training + validation]
    save_json(output / 'composition_ancestry.json', ledger)
    candidates = []
    models = {}
    for classifier in ('svm_probability_c0.3', 'svm_probability_c1'):
        print('Ajustement du classifieur :', classifier, flush=True)
        estimator = _fit_classifier(_make_classifier(classifier, x.shape[1], records.class_name, records.scene_id),
                                    x, records.class_name.to_numpy(), records)
        models[classifier] = dict(estimator=estimator, objectness_estimator=rejector, objectness_columns=columns,
                                  min_score=0.45, localisation_parameters=PARAMS)
        for threshold in (0.4, 0.6, 0.8):
            candidates.append(dict(name=f'{classifier}_objects_{threshold}', classifier=classifier,
                                   proposal_mode='universal', object_threshold=threshold, kind='candidate'))
    candidates.extend([dict(name='without_objectness', classifier='svm_probability_c1',
                            proposal_mode='universal', object_threshold=0.0, kind='ablation'),
                       dict(name='legacy_proposals', classifier='svm_probability_c1',
                            proposal_mode='legacy', object_threshold=0.6, kind='baseline')])
    evaluations, table = [], []
    for config in candidates:
        print('Validation complète :', config['name'], flush=True)
        evaluation = evaluate_config(models[config['classifier']], validation, config, output)
        export_evaluation(evaluation, output / 'validation' / config['name'])
        evaluations.append(evaluation)
        table.append({**config, 'selection_score': evaluation['selection_score'],
                      'false_positives': evaluation['false_positives'],
                      'false_positives_per_empty_image': evaluation['false_positives_per_empty_image'],
                      **evaluation['domain_macro_f1']})
    pd.DataFrame(table).to_csv(output / 'validation_comparison.csv', index=False)
    eligible = [e for e in evaluations if e['config']['kind'] == 'candidate']
    selected = max(eligible, key=lambda e: (e['selection_score'], -e['false_positives']))
    config = selected['config']
    # Aucun résultat de test n'est calculé avant ce gel de la configuration.
    if source_hash() != starting_source_hash:
        raise ValueError('Le code a changé pendant l’expérience ; ne pas figer un modèle provenant de deux versions.')
    bundle = {**models[config['classifier']], 'object_threshold': config['object_threshold'],
              'classes': list(CLASSES), 'feature_version': FEATURE_VERSION, 'feature_count': 733,
              'localisation': METHOD, 'classifier': config['classifier'], 'n_regions': len(records),
              'training_image_ids': sorted(training_image_ids),
              'training_scene_ids': sorted(s for s, split in protocol['scene_splits'].items() if split == 'train'),
              'validation_scene_ids': sorted(s for s, split in protocol['scene_splits'].items() if split == 'validation'),
              'test_scene_ids': sorted(s for s, split in protocol['scene_splits'].items() if split == 'test'),
              'protocol_sha256': digest(root / 'data/recognition_benchmark/protocol.json'),
              'source_sha256': source_hash(), 'training_protocol': 'scene_disjoint_object_benchmark_v1',
              'selection_split': 'validation', 'selection_score': selected['selection_score'],
              'independent_real_world_test': False}
    model_path = root / 'models/fruit_generalization.joblib'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    baseline = next(e for e in evaluations if e['config']['kind'] == 'baseline')
    selection = dict(status='frozen_before_test', config=config, model_sha256=digest(model_path),
                     protocol_sha256=bundle['protocol_sha256'], source_sha256=bundle['source_sha256'],
                     selection_split='validation', validation_score=selected['selection_score'],
                     baseline_validation_score=baseline['selection_score'],
                     real_complex_test_ready=set(CLASSES) <= {
                         c for r in protocol['images'] if r['split'] == 'test' and r['annotation_complete']
                         and r['domain'] == 'natural_scene' for c in r['classes']},
                     complete_real_reference_count=sum(r['annotation_complete'] for r in protocol['images']),
                     scope='F1 macro par domaine ; sélection du meilleur score du domaine de validation le plus faible.',
                     note='Un composite évalue un cas contrôlé et ne prouve pas une généralisation aux scènes naturelles complexes.')
    save_json(output / 'selection.json', selection)
    return selection


@threadpool_limits.wrap(limits=1)
def evaluate_frozen(root=ROOT):
    root = Path(root)
    output = root / 'results/recognition/generalization'
    selection = json.loads((output / 'selection.json').read_text())
    model_path = root / 'models/fruit_generalization.joblib'
    protocol_path = root / 'data/recognition_benchmark/protocol.json'
    if digest(model_path) != selection['model_sha256'] or digest(protocol_path) != selection['protocol_sha256']:
        raise ValueError('Le modèle ou les partitions ont changé après la sélection.')
    if source_hash() != selection['source_sha256']:
        raise ValueError('Le code a changé après le gel ; relancer le protocole complet.')
    protocol = load_protocol(root)
    bundle = joblib.load(model_path)
    train, valid, test = map(set, (bundle['training_scene_ids'], bundle['validation_scene_ids'], bundle['test_scene_ids']))
    if train & valid or train & test or valid & test:
        raise ValueError('Fuite de scènes dans le modèle sauvegardé.')
    examples = collect_partition_examples(root, protocol)
    scenes = partition_scenes(root, protocol, examples, 'test')
    evaluation = evaluate_config(bundle, scenes, selection['config'], output)
    export_evaluation(evaluation, output / 'test')
    save_json(output / 'test' / 'protocol_audit.json', dict(
        model_sha256=selection['model_sha256'], protocol_sha256=selection['protocol_sha256'],
        selection_split='validation', test_used_for_selection=False, scene_sets_disjoint=True,
        real_complete_images=sum(s['domain'].startswith('real_') for s in scenes),
        controlled_composites=sum(s['domain'] == 'controlled_composite' for s in scenes),
        real_complex_images=sum(s['domain'] == 'real_complex_complete' for s in scenes), independent_real_world_test=False))
    return evaluation
