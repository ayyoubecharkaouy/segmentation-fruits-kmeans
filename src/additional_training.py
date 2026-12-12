"""Positifs revus pour la classification ; aucune déclaration d'exhaustivité."""
import json
from pathlib import Path

from PIL import Image

from recognition import load_photo, _polygon_mask, CLASSES
from recognition_protocol import digest, pixel_digest

REGISTRY = Path('data/recognition_benchmark/training_positive_reviews.json')


def capture_day(path):
    with Image.open(path) as image:
        exif = image.getexif()
        value = str(exif.get(36867, exif.get(306, '')))
    return value[:10].replace(':', '') if value else None


def held_out_days(root, protocol):
    days = set()
    for row in protocol['images']:
        if row['split'] == 'train':
            continue
        for path in (root / 'data/raw').glob(f'*/{row["image_id"]}.*'):
            if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                day = capture_day(path)
                if day:
                    days.add(day)
    return days


def collect_additional_positives(root, protocol):
    root = Path(root).resolve()
    registry_path = root / REGISTRY
    if not registry_path.exists():
        return [], dict(registry_sha256=None, images=[], scenes=[])
    registry = json.loads(registry_path.read_text())
    forbidden_days = held_out_days(root, protocol)
    forbidden_pixels = {r['pixel_sha256'] for r in protocol['images'] if r['split'] != 'train'}
    forbidden_scenes = {s for s, split in protocol['scene_splits'].items() if split != 'train'}
    examples, image_ids, scenes = [], [], set()
    for image_id, entry in registry['images'].items():
        if entry['split'] != 'train' or entry['exhaustive_target_annotation']:
            raise ValueError('La revue est réservée aux positifs de classification train.')
        paths = [root / entry[key] for key in ('filename', 'annotation', 'raw_filename')]
        if any(not path.resolve().is_relative_to(root) for path in paths):
            raise ValueError('Chemin de revue extérieur au projet.')
        photo, annotation, raw = paths
        for path, key in zip(paths, ('sha256', 'annotation_sha256', 'raw_sha256')):
            if digest(path) != entry[key]:
                raise ValueError(f'Une image ou annotation revue a changé : {image_id}')
        day = capture_day(raw)
        if not day or day != entry['capture_day'] or day in forbidden_days:
            raise ValueError(f'Séance non indépendante de la validation ou du test : {image_id}')
        if entry['scene_id'] in forbidden_scenes or pixel_digest(photo) in forbidden_pixels:
            raise ValueError(f'Fuite de scène ou de pixels : {image_id}')
        data = json.loads(annotation.read_text())
        _, rgb = load_photo(photo)
        if (data['imageHeight'], data['imageWidth']) != rgb.shape[:2]:
            raise ValueError('Annotation supplémentaire non alignée.')
        shape_index = {shape['group_id']: (i, shape) for i, shape in enumerate(data['shapes'])}
        for group_id in entry['reviewed_group_ids']:
            i, shape = shape_index[group_id]
            if shape['label'] != entry['class_name'] or shape['label'] not in CLASSES:
                raise ValueError('Catégorie du positif supplémentaire incompatible.')
            mask = _polygon_mask(shape, (rgb.shape[1], rgb.shape[0]))
            if mask.sum() < 150:
                raise ValueError('Positif supplémentaire trop petit.')
            examples.append((rgb, mask, dict(image_id=image_id, scene_id=entry['scene_id'], split='train',
                class_name=entry['class_name'], shape_index=i, label_source='reviewed_positive_only',
                geometry_annotation='approximate', image_sha256=entry['sha256'],
                objectness_positive=group_id in entry.get('whole_visible_region_groups', []))))
        image_ids.append(image_id)
        scenes.add(entry['scene_id'])
    return examples, dict(registry_sha256=digest(registry_path), images=image_ids, scenes=sorted(scenes),
                         n_regions=len(examples), exhaustive_target_annotation=False,
                         excluded_capture_days=sorted(forbidden_days))
