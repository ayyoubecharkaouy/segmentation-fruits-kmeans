"""Données et partitions par scène pour mesurer la reconnaissance par objet.

Les compositions contrôlées ne remplacent pas un test de photos naturelles.
Les masques partiels ne permettent jamais de compter des faux positifs.
"""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import color

from recognition import CLASSES, ROOT, canonical_class, load_photo, foreground_mask, object_masks, _polygon_mask
from region_recognition import _original_examples

SEED = 42
SPLITS = ('train', 'validation', 'test')
PROTOCOL_DIR = ROOT / 'data/recognition_benchmark'
# Inspection visuelle des références existantes : un produit cible visible et
# un polygone couvrant ce produit, sans autre fruit cible dans le cadre.
COMPLETE_MANUAL = {'img001', 'img003', 'img007', 'img009', 'img013', 'img020',
                   'img021', 'img024', 'img027', 'img055', 'img056'}
AMBIGUOUS_CROPS = {'img011', 'img017'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def pixel_digest(path):
    image, _ = load_photo(path)
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def validate_scene_partition(rows):
    """Refuser les scènes, fichiers ou pixels identiques traversant les partitions."""
    frame = pd.DataFrame(rows)
    selected = frame[frame['split'].isin(SPLITS)]
    if not set(selected['split']) == set(SPLITS):
        raise ValueError('Les trois partitions doivent être présentes.')
    for column in ('scene_id', 'sha256', 'pixel_sha256'):
        if column not in selected or selected[column].isna().any():
            raise ValueError(f'Information de séparation manquante : {column}')
        if (selected.groupby(column)['split'].nunique() > 1).any():
            raise ValueError(f'Fuite entre partitions : {column}')
    if frame['image_id'].duplicated().any():
        raise ValueError('Identifiants d’image dupliqués.')
    return frame


def choose_scene_splits(images, seed=SEED):
    """Choisir sur les métadonnées uniquement, sans résultat de modèle."""
    scenes = sorted({row['scene_id'] for row in images})
    n_validation = max(3, round(len(scenes) * 0.2))
    n_test = n_validation
    rng = np.random.default_rng(seed)
    for _ in range(20000):
        order = rng.permutation(scenes).tolist()
        mapping = {scene: ('validation' if i < n_validation else 'test' if i < n_validation + n_test else 'train')
                   for i, scene in enumerate(order)}
        valid = True
        for split in SPLITS:
            subset = [r for r in images if mapping[r['scene_id']] == split]
            classes = {c for r in subset for c in r['classes']}
            if not set(CLASSES) <= classes:
                valid = False
            if split != 'train':
                complete = {c for r in subset if r['annotation_complete'] for c in r['classes']}
                if not set(CLASSES) <= complete:
                    valid = False
        if valid:
            return mapping
    raise ValueError('Données insuffisantes pour trois partitions couvrant les catégories et références complètes.')


def prepare_protocol(root=ROOT):
    root = Path(root)
    folder = root / 'data/recognition_benchmark'
    existing = folder / 'protocol.json'
    if existing.exists():
        return load_protocol(root)
    source = pd.read_csv(root / 'data/recognition/dataset.csv').fillna('')
    rows = []
    for item in source.itertuples(index=False):
        if item.recognition_split != 'train':
            continue
        photo = root / item.filename
        if digest(photo) != item.sha256:
            raise ValueError(f'Photo modifiée depuis l’inventaire : {item.image_id}')
        annotation = root / 'data/masks' / f'{item.image_id}.json'
        classes = sorted({canonical_class(c) for c in item.fruit_types.split('|')} & set(CLASSES))
        rows.append(dict(image_id=item.image_id, filename=item.filename, source=item.source,
                         scene_id=item.scene_id, classes=classes, split='', sha256=item.sha256,
                         pixel_sha256=pixel_digest(photo),
                         annotation=str(annotation.relative_to(root)) if annotation.exists() else None,
                         annotation_sha256=digest(annotation) if annotation.exists() else None,
                         annotation_complete=item.image_id in COMPLETE_MANUAL,
                         review_actor='assistant_visual_audit' if item.image_id in COMPLETE_MANUAL else None,
                         status='crop_review_required' if item.image_id in AMBIGUOUS_CROPS else 'available',
                         domain='isolated' if item.source in ('fruits360_simple', 'kaggle_chili') else 'natural_scene'))
    approved_file = folder / 'accepted_instance_reviews.json'
    approved = json.loads(approved_file.read_text()) if approved_file.exists() else {}
    for image_id, review in approved.items():
        photo, annotation = root / review['filename'], root / review['annotation']
        if digest(photo) != review['sha256'] or digest(annotation) != review['annotation_sha256']:
            raise ValueError(f'Une référence approuvée a changé : {image_id}')
        rows.append(dict(image_id=image_id, filename=review['filename'], source='reviewed_external',
                         scene_id=review['scene_id'], classes=review['classes'], split='',
                         sha256=review['sha256'], pixel_sha256=pixel_digest(photo),
                         annotation=review['annotation'], annotation_sha256=review['annotation_sha256'],
                         annotation_complete=True, review_actor=review['reviewer'],
                         status='available', domain='natural_scene'))
    mapping = choose_scene_splits(rows)
    for row in rows:
        row['split'] = mapping[row['scene_id']]
    validate_scene_partition(rows)
    protocol = dict(version=1, seed=SEED, images=rows, scene_splits=mapping,
                    partition_basis='Métadonnées et couverture des références ; aucun score du modèle.',
                    previous_models_eligible=False,
                    scope='Scènes tenues à l’écart de nouveaux poids ; références réelles complètes principalement sur fonds simples.',
                    independent_real_world_test=False,
                    annotation_policy='Seules les références marquées complètes permettent le calcul de FP et de précision.',
                    known_limitations=['Petit nombre de scènes et de références réelles complètes.',
                                       'Le corpus et les méthodes ont déjà été examinés pendant le développement.',
                                       'Les anciennes photos de diagnostic ne servent ni au fit ni à la sélection.'])
    save_json(existing, protocol)
    export = [{**r, 'classes': '|'.join(r['classes'])} for r in rows]
    pd.DataFrame(export).to_csv(folder / 'scene_manifest.csv', index=False)
    prepare_review_queue(root, rows)
    return protocol


def load_protocol(root=ROOT):
    root = Path(root)
    protocol = json.loads((root / 'data/recognition_benchmark/protocol.json').read_text())
    validate_scene_partition(protocol['images'])
    for row in protocol['images']:
        path = (root / row['filename']).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != row['sha256']:
            raise ValueError(f'Image du protocole absente ou modifiée : {row["image_id"]}')
        if pixel_digest(path) != row['pixel_sha256']:
            raise ValueError(f'Pixels modifiés : {row["image_id"]}')
        if row['annotation'] and digest(root / row['annotation']) != row['annotation_sha256']:
            raise ValueError(f'Annotation modifiée : {row["image_id"]}')
    return protocol


def prepare_review_queue(root, rows):
    """Préparer les brouillons existants, sans déclarer leur exhaustivité."""
    folder = root / 'data/recognition_benchmark'
    queue = [dict(image_id=r['image_id'], source=r['filename'],
                  annotation=r['annotation'], status='instance_and_exhaustiveness_review_required',
                  expected_classes='|'.join(r['classes']),
                  instruction='Vérifier un identifiant par fruit, sa catégorie et tous les produits visibles.')
             for r in rows if not r['annotation_complete'] and (r['annotation'] or r['status'] != 'available')]
    candidates = root / 'data/evaluation_external/candidates.csv'
    reviews_file = root / 'data/evaluation_external/annotation_reviews.json'
    reviews = json.loads(reviews_file.read_text()) if reviews_file.exists() else {}
    if candidates.exists():
        for r in pd.read_csv(candidates).fillna('').to_dict('records'):
            image_id = r['image_id']
            photo = root / 'data/evaluation_external' / r['filename']
            source_annotation = root / 'data/evaluation_external/annotations' / f'{image_id}.json'
            output = folder / 'review_annotations' / f'{image_id}.json'
            if source_annotation.exists() and not output.exists():
                image, prepared = load_photo(photo)
                rgb_image = Image.fromarray(np.rint(prepared * 255).astype(np.uint8))
                image_path = folder / 'review_images' / f'{image_id}.png'
                image_path.parent.mkdir(parents=True, exist_ok=True)
                rgb_image.save(image_path)
                annotation = json.loads(source_annotation.read_text())
                if image.size != (annotation['imageWidth'], annotation['imageHeight']):
                    raise ValueError(f'Annotation externe non alignée : {image_id}')
                sx, sy = rgb_image.width / image.width, rgb_image.height / image.height
                shapes = []
                for i, shape in enumerate(annotation['shapes']):
                    shapes.append({**shape, 'label': canonical_class(r['fruit_types']),
                                   'group_id': shape.get('group_id') if shape.get('group_id') is not None else i + 1,
                                   'points': [[x * sx, y * sy] for x, y in shape['points']]})
                save_json(output, dict(version='5.0.0', flags={'draft': True}, shapes=shapes,
                                       imagePath=f'../review_images/{image_id}.png', imageData=None,
                                       imageWidth=rgb_image.width, imageHeight=rgb_image.height))
            queue.append(dict(image_id=image_id, source=str(photo.relative_to(root)),
                              annotation=str(output.relative_to(root)) if output.exists() else '',
                              status='instance_and_exhaustiveness_review_required',
                              binary_mask_review=reviews.get(image_id, {}).get('status', 'unreviewed'),
                              expected_classes=canonical_class(r['fruit_types']),
                              instruction='Un group_id par fruit ; réunir ses fragments, vérifier les catégories, les oublis et la scène.'))
    pd.DataFrame(queue).to_csv(folder / 'annotation_review_queue.csv', index=False)


def collect_partition_examples(root, protocol):
    index = {r['image_id']: r for r in protocol['images']}
    by_split = {split: [] for split in SPLITS}
    for rgb, mask, record in _original_examples(root):
        row = index[record['image_id']]
        if row['status'] == 'crop_review_required':
            continue
        by_split[row['split']].append((rgb, mask, {**record, 'split': row['split']}))
    for row in protocol['images']:
        if row['source'] != 'reviewed_external':
            continue
        rgb, references = read_complete_scene(root, row)
        for index, reference in enumerate(references):
            by_split[row['split']].append((rgb, reference['mask'], dict(image_id=row['image_id'],
                scene_id=row['scene_id'], class_name=reference['label'], split=row['split'],
                shape_index=index, label_source='reviewed_instance', image_sha256=row['sha256'])))
    for split, samples in by_split.items():
        if {r['class_name'] for _, _, r in samples} != set(CLASSES):
            raise ValueError(f'Exemples positifs insuffisants : {split}')
    return by_split


def read_complete_scene(root, row):
    if not row['annotation_complete']:
        raise ValueError('Impossible de compter les faux positifs avec une référence partielle.')
    _, rgb = load_photo(root / row['filename'])
    annotation = json.loads((root / row['annotation']).read_text())
    if (annotation['imageHeight'], annotation['imageWidth']) != rgb.shape[:2]:
        raise ValueError('Référence réelle non alignée.')
    fallback = row['classes'][0] if len(row['classes']) == 1 else None
    references = read_instance_shapes(annotation, fallback)
    return rgb, references


def read_instance_shapes(annotation, fallback=None):
    """Réunir les fragments ayant le même group_id, sans confondre leurs catégories."""
    width, height = annotation['imageWidth'], annotation['imageHeight']
    groups = {}
    for index, shape in enumerate(annotation['shapes']):
        label = canonical_class(shape['label'])
        if label == 'fruit' and fallback:
            label = fallback
        if label not in (*CLASSES, 'autre'):
            raise ValueError(f'Catégorie d’instance inconnue : {label}')
        points = shape.get('points', [])
        if len(points) < 3 or shape.get('shape_type', 'polygon') != 'polygon':
            raise ValueError('Un contour d’instance doit être un polygone complet.')
        if any(len(p) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)
               or not (0 <= p[0] <= width and 0 <= p[1] <= height) for p in points):
            raise ValueError('Coordonnées d’instance invalides.')
        group = ('group', shape['group_id']) if shape.get('group_id') is not None else ('shape', index)
        mask = _polygon_mask(shape, (width, height))
        if group in groups:
            if groups[group]['label'] != label:
                raise ValueError('Les fragments d’un fruit doivent avoir la même catégorie.')
            groups[group]['mask'] |= mask
        else:
            groups[group] = dict(label=label, mask=mask)
    return [r for r in groups.values() if r['label'] in CLASSES]


def accept_instance_review(root, image_id, scene_id, reviewer):
    """Commande explicite de revue ; jamais appelée par la préparation automatique."""
    root = Path(root)
    folder = root / 'data/recognition_benchmark'
    if not image_id.startswith('ext') or not image_id[3:].isdigit():
        raise ValueError('Identifiant externe invalide.')
    annotation_path = folder / 'review_annotations' / f'{image_id}.json'
    photo = folder / 'review_images' / f'{image_id}.png'
    annotation = json.loads(annotation_path.read_text())
    with Image.open(photo) as image:
        if image.size != (annotation['imageWidth'], annotation['imageHeight']):
            raise ValueError('La référence n’est pas alignée.')
    references = read_instance_shapes(annotation)
    if not scene_id.strip() or not reviewer.strip():
        raise ValueError('Renseigner la scène et le responsable de revue.')
    registry = folder / 'accepted_instance_reviews.json'
    accepted = json.loads(registry.read_text()) if registry.exists() else {}
    accepted[image_id] = dict(filename=str(photo.relative_to(root)), annotation=str(annotation_path.relative_to(root)),
                              sha256=digest(photo), annotation_sha256=digest(annotation_path),
                              scene_id=scene_id.strip(), classes=sorted({r['label'] for r in references}),
                              reviewer=reviewer.strip(), exhaustive_target_annotation=True,
                              declaration='Contours, catégories, regroupement des fragments et absence d’oubli vérifiés.')
    save_json(registry, accepted)
    return accepted[image_id]


def generate_composites(examples, split, count, seed=SEED, side=256):
    """Composer des crops de la seule partition donnée, avec ascendance explicite."""
    if not examples or any(record.get('split') != split for _, _, record in examples):
        raise ValueError('Une composition doit utiliser uniquement ses scènes parentes autorisées.')
    rng = np.random.default_rng(seed + SPLITS.index(split) * 10000)
    pools = {}
    for example in examples:
        record = example[2]
        pools.setdefault(record['class_name'], {}).setdefault(record['image_id'], []).append(example)
    categories = sorted(pools)
    scenes = []
    for index in range(count):
        yy, xx = np.mgrid[:side, :side]
        base = rng.uniform(0.15, 0.95, size=3)
        background = np.ones((side, side, 3), np.float32) * base
        # Fonds uniformes, dégradés, textures et objets non cibles procéduraux.
        if index % 3:
            illumination = rng.uniform(-0.15, 0.15) * (xx + yy) / side
            background = np.clip(background + illumination[..., None] + rng.normal(0, 0.025, background.shape), 0, 1)
            for _ in range(3):
                a, b = rng.integers(0, side, 2)
                patch = (yy - a)**2 + (xx - b)**2 < rng.integers(8, 28)**2
                background[patch] = rng.uniform(0, 1, size=3)
        rgb = background.astype(np.float32)
        # Des scènes sans cible mesurent aussi la capacité à ne rien inventer.
        n_objects = 0 if index % 5 == 0 else int(rng.integers(2, 6))
        references, ancestry = [], []
        for _ in range(n_objects):
            # Équilibrer d'abord les catégories, puis les images sources : les
            # 32 pommes d'une caisse ne doivent pas dominer tous les mélanges.
            category = categories[int(rng.integers(len(categories)))]
            image_ids = sorted(pools[category])
            image_id = image_ids[int(rng.integers(len(image_ids)))]
            options = pools[category][image_id]
            source_rgb, source_mask, record = options[int(rng.integers(len(options)))]
            y, x = np.nonzero(source_mask)
            slices = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
            crop = Image.fromarray(np.rint(np.where(source_mask[..., None], source_rgb, 1)[slices] * 255).astype(np.uint8))
            mask_image = Image.fromarray(source_mask[slices].astype(np.uint8) * 255)
            longest = int(rng.integers(45, 105))
            scale = longest / max(crop.size)
            size = tuple(max(3, round(v * scale)) for v in crop.size)
            crop = crop.resize(size, Image.Resampling.LANCZOS)
            mask_image = mask_image.resize(size, Image.Resampling.NEAREST)
            angle = float(rng.uniform(-40, 40))
            crop = crop.rotate(angle, expand=True, fillcolor='white')
            mask_image = mask_image.rotate(angle, expand=True, resample=Image.Resampling.NEAREST)
            pixels = np.asarray(crop, np.float32) / 255
            pixels = np.clip(pixels * rng.uniform(0.75, 1.2), 0, 1)
            mask = np.asarray(mask_image) > 0
            left = int(rng.integers(0, side - crop.width + 1))
            top = int(rng.integers(0, side - crop.height + 1))
            placed = np.zeros((side, side), bool)
            placed[top:top + crop.height, left:left + crop.width] = mask
            for ref in references:
                ref['mask'] &= ~placed
            target = rgb[top:top + crop.height, left:left + crop.width]
            target[mask] = pixels[mask]
            references.append(dict(label=record['class_name'], mask=placed,
                                   source_image=record['image_id'], source_scene=record['scene_id'],
                                   rendered_area=int(mask.sum())))
            ancestry.append(record['scene_id'])
        references = [r for r in references if r['mask'].sum() >= 30]
        scenes.append(dict(image_id=f'synthetic_{split}_{index:03}', split=split, domain='controlled_composite',
                           rgb=rgb, references=references, parent_scenes=sorted(set(ancestry)),
                           independent_real_photo=False))
    return scenes
