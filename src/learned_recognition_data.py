"""Références par instance et partitions vérifiées pour la segmentation apprise."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from recognition import ROOT, CLASSES, load_photo, _polygon_mask
from recognition_protocol import (load_protocol, digest, pixel_digest, save_json,
    collect_partition_examples, read_complete_scene, generate_composites)
from additional_training import capture_day, collect_additional_positives

DIRECTORY = Path('data/recognition_stage2')
MAX_SIDE = 384


def resized(rgb, refs, max_side=MAX_SIDE):
    h, w = rgb.shape[:2]
    factor = min(1, max_side / max(h, w))
    if factor == 1:
        return rgb, refs
    size = (round(w * factor), round(h * factor))
    pixels = np.asarray(Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).resize(
        size, Image.Resampling.LANCZOS), np.float32) / 255
    return pixels, [{**r, 'mask': np.asarray(Image.fromarray(r['mask']).resize(size, Image.Resampling.NEAREST))}
                    for r in refs]


def instance_masks(annotation):
    groups = {}
    for shape in annotation['shapes']:
        label = shape['label']
        if label not in (*CLASSES, 'autre') or shape.get('group_id') is None:
            raise ValueError('Chaque région doit avoir une catégorie et un identifiant.')
        key = shape['group_id']
        mask = _polygon_mask(shape, (annotation['imageWidth'], annotation['imageHeight']))
        if key in groups:
            if groups[key]['label'] != label:
                raise ValueError('Catégories contradictoires pour une instance.')
            groups[key]['mask'] |= mask
        else:
            groups[key] = dict(label=label, instance_id=key, mask=mask)
    # Un polygone négatif approximatif ne peut pas écraser une cible annotée.
    targets = np.zeros((annotation['imageHeight'], annotation['imageWidth']), bool)
    for ref in groups.values():
        if ref['label'] in CLASSES:
            targets |= ref['mask']
    for ref in groups.values():
        if ref['label'] == 'autre':
            ref['mask'] &= ~targets
    return [ref for ref in groups.values() if ref['mask'].any()]


def prepare_review_images(root, reviews):
    for row in reviews['images']:
        raw = (root / row['raw_filename']).resolve()
        if not raw.is_relative_to(root.resolve()) or digest(raw) != row['raw_sha256']:
            raise ValueError('Photo brute revue absente ou modifiée.')
        output = (root / row['filename']).resolve()
        annotation = (root / row['annotation']).resolve()
        if any(not path.is_relative_to(root.resolve()) for path in (output, annotation)):
            raise ValueError('Chemin de référence extérieur au projet.')
        if not output.exists():
            _, rgb = load_photo(raw)
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(output)
        if pixel_digest(output) != row['pixel_sha256'] or digest(annotation) != row['annotation_sha256']:
            raise ValueError(f'Référence revue modifiée : {row["image_id"]}')


def freeze_protocol(root=ROOT):
    root = Path(root)
    parent = load_protocol(root)
    reviews_path = root / DIRECTORY / 'reviews.json'
    reviews = json.loads(reviews_path.read_text())
    prepare_review_images(root, reviews)
    # Les PNG préparés sont régénérables et exclus de Git. Le collecteur vérifie
    # ensuite leurs empreintes, celles des JPG bruts et celles des annotations.
    registry = json.loads((root / 'data/recognition_benchmark/training_positive_reviews.json').read_text())
    for row in registry['images'].values():
        prepared = (root / row['filename']).resolve()
        raw = (root / row['raw_filename']).resolve()
        if any(not path.is_relative_to(root.resolve()) for path in (prepared, raw)):
            raise ValueError('Chemin de positif extérieur au projet.')
        if not prepared.exists():
            _, rgb = load_photo(raw)
            prepared.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(prepared)
    _, extra = collect_additional_positives(root, parent)
    # Graphe d'alias : une scène et les journées qui la composent restent ensemble.
    leaders = {}
    def find(key):
        leaders.setdefault(key, key)
        if leaders[key] != key:
            leaders[key] = find(leaders[key])
        return leaders[key]
    def union(a, b):
        a, b = find(a), find(b)
        leaders[max(a, b)] = min(a, b)
    rows = {}
    def record(image_id, scene_id, split, pixels, day=None):
        key = 'scene:' + scene_id
        if day:
            union(key, 'day:' + day)
        else:
            find(key)
        value = dict(image_id=image_id, scene_alias=key, split=split, pixel_sha256=pixels, capture_day=day)
        if image_id in rows:
            old = rows[image_id]
            if old['split'] != split or old['pixel_sha256'] != pixels:
                raise ValueError('Une image traverse les partitions ou change de pixels.')
            union(old['scene_alias'], key)
        rows[image_id] = value
    for row in parent['images']:
        raw = next((p for p in (root / 'data/raw').glob(f'*/{row["image_id"]}.*')
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png')), None)
        record(row['image_id'], row['scene_id'], row['split'], row['pixel_sha256'], capture_day(raw) if raw else None)
    extra_registry = json.loads((root / 'data/recognition_benchmark/training_positive_reviews.json').read_text())
    for image_id, row in extra_registry['images'].items():
        record(image_id, row['scene_id'], 'train', pixel_digest(root / row['filename']), row['capture_day'])
    for row in reviews['images']:
        if capture_day(root / row['raw_filename']) != row['capture_day']:
            raise ValueError('Journée de capture modifiée.')
        record(row['image_id'], row['scene_id'], row['split'], row['pixel_sha256'], row['capture_day'])
    partitions, pixels = defaultdict(set), defaultdict(set)
    for row in rows.values():
        row['scene_id'] = find(row.pop('scene_alias'))
        partitions[row['scene_id']].add(row['split'])
        pixels[row['pixel_sha256']].add(row['split'])
    if any(len(value) > 1 for value in [*partitions.values(), *pixels.values()]):
        raise ValueError('Fuite de scène, de séance ou de pixels entre partitions.')
    protocol = dict(version=1, parent_protocol_sha256=digest(root / 'data/recognition_benchmark/protocol.json'),
        reviews_sha256=digest(reviews_path), positive_reviews_sha256=extra['registry_sha256'],
        images=sorted(rows.values(), key=lambda r: r['image_id']),
        scope='Nouveau protocole conservant les partitions parentales et des références naturelles revues.',
        independent_test=False, test_scope='Scènes réservées, corpus déjà consulté pendant le développement.')
    destination = root / DIRECTORY / 'protocol.json'
    if destination.exists() and json.loads(destination.read_text()) != protocol:
        raise ValueError('Le protocole figé a changé ; archiver ses résultats avant reconstruction.')
    save_json(destination, protocol)
    return parent, reviews, protocol


def build_scenes(root=ROOT, composite_counts=None):
    root = Path(root)
    parent, reviews, protocol = freeze_protocol(root)
    index = {r['image_id']: r for r in protocol['images']}
    examples = collect_partition_examples(root, parent)
    extra, _ = collect_additional_positives(root, parent)
    by_image = defaultdict(list)
    for split, samples in examples.items():
        for rgb, mask, record in samples:
            by_image[record['image_id']].append(dict(label=record['class_name'], mask=mask))
    scenes = {split: [] for split in ('train', 'validation', 'test')}
    seen = set()
    for row in reviews['images']:
        data = json.loads((root / row['annotation']).read_text())
        _, rgb = load_photo(root / row['filename'])
        if rgb.shape[:2] != (data['imageHeight'], data['imageWidth']):
            raise ValueError('Dimensions de référence incorrectes.')
        rgb, refs = resized(rgb, instance_masks(data))
        scenes[row['split']].append(dict(image_id=row['image_id'], split=row['split'], rgb=rgb, references=refs,
            complete=row['complete_targets'], domain='real_natural',
            parent_scenes=[index[row['image_id']]['scene_id']], quality=row['annotation_quality']))
        seen.add(row['image_id'])
    # Références existantes : seules les annotations complètes servent à l'évaluation.
    for row in parent['images']:
        if row['annotation_complete']:
            rgb, refs = read_complete_scene(root, row)
            rgb, refs = resized(rgb, refs)
            complete, quality = True, 'manual_visible_region'
        elif row['split'] == 'train' and row['image_id'] in by_image:
            _, rgb = load_photo(root / row['filename'])
            rgb, refs = resized(rgb, by_image[row['image_id']])
            complete = row['domain'] == 'isolated'
            quality = 'pseudo_single_foreground' if complete else 'partial_positive_only'
        else:
            continue
        scenes[row['split']].append(dict(image_id=row['image_id'], split=row['split'], domain='real_isolated' if row['domain']=='isolated' else 'real_natural',
            rgb=rgb, references=refs, complete=complete, quality=quality,
            parent_scenes=[index[row['image_id']]['scene_id']]))
        seen.add(row['image_id'])
    extra_by_image = defaultdict(list)
    for rgb, mask, record in extra:
        if record['image_id'] not in seen:
            extra_by_image[record['image_id']].append((rgb, dict(label=record['class_name'], mask=mask)))
    for image_id, values in extra_by_image.items():
        rgb, refs = resized(values[0][0], [v[1] for v in values])
        scenes['train'].append(dict(image_id=image_id, split='train', domain='real_natural', rgb=rgb, references=refs,
            complete=False, quality='partial_positive_only', parent_scenes=[index[image_id]['scene_id']]))
    counts = composite_counts or dict(train=24, validation=9, test=9)
    old_to_new = {r['scene_id']: index[r['image_id']]['scene_id'] for r in parent['images']}
    for split in scenes:
        for scene in generate_composites(examples[split], split, counts[split], side=MAX_SIDE):
            scene.update(complete=True, quality='controlled_composite')
            scene['parent_scenes'] = sorted({old_to_new[s] for s in scene['parent_scenes']})
            scenes[split].append(scene)
    # Des négatifs annotés restent utilisables dans les scènes partielles, sans
    # transformer tous les pixels non annotés en fond.
    backgrounds = json.loads((root / 'data/recognition/background_regions.json').read_text())
    parent_rows = {r['image_id']: r for r in parent['images']}
    for image_id, entry in backgrounds.items():
        row = parent_rows[image_id]
        if row['split'] != 'train':
            continue
        if digest(root / row['filename']) != entry['image_sha256']:
            raise ValueError('Négatif existant modifié.')
        scene = next((s for s in scenes['train'] if s['image_id'] == image_id), None)
        if scene is None:
            _, rgb = load_photo(root / row['filename'], max_side=MAX_SIDE)
            scene = dict(image_id=image_id, split='train', rgb=rgb, references=[], complete=False,
                domain='real_natural', quality='explicit_background_only', parent_scenes=[index[image_id]['scene_id']])
            scenes['train'].append(scene)
        h, w = scene['rgb'].shape[:2]
        for a, b, c, d in entry['boxes_normalized']:
            mask = np.zeros((h, w), bool)
            mask[round(b*h):round(d*h), round(a*w):round(c*w)] = True
            if mask.sum() >= 30:
                scene['references'].append(dict(label='autre', mask=mask, is_background=True))
    mapping = {r['scene_id']: r['split'] for r in protocol['images']}
    for split, samples in scenes.items():
        if any(mapping[s] != split for scene in samples for s in scene['parent_scenes']):
            raise ValueError('Une composition ou référence traverse les partitions.')
    return scenes, protocol


def pixel_labels(scene, include_non_targets=False):
    labels = np.full(scene['rgb'].shape[:2], 0 if scene['complete'] else -1, np.int8)
    for ref in scene['references']:
        if ref['label'] == 'autre':
            labels[ref['mask']] = int(include_non_targets and not ref.get('is_background',False))
    for ref in scene['references']:
        if ref['label'] in CLASSES:
            labels[ref['mask']] = 1
    return labels
