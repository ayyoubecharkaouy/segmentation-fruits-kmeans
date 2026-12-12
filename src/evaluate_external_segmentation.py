"""Évaluer une configuration figée sur de nouvelles images annotées."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

from annotation_io import read_polygon_mask
from color_spaces import prepare_color_features
from robustness_study import ROOT, SPACES, digest, write_json
from segmentation import segment_kmeans
from segmentation_io import load_srgb_photo, pixel_fingerprint
from segmentation_metrics import METHODS, RULE_PARAMETERS, pixel_diagnostics, predict_foreground


def validate_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if protocol.get('status') != 'frozen_from_tuning_only' or protocol.get('rule_parameters') != RULE_PARAMETERS:
        raise ValueError('La configuration doit être figée et compatible avec les règles courantes.')
    if protocol.get('seed') != 42 or protocol.get('n_init') != 10 or protocol.get('max_iter') != 300:
        raise ValueError('Paramètres K-means non compatibles avec cette évaluation.')
    if protocol.get('color_space') not in SPACES or protocol.get('k') not in (3,4,5,6) or protocol.get('method') not in METHODS:
        raise ValueError('Espace couleur, nombre de groupes ou règle de fond invalide.')
    for key, filename in [('feature_code_sha256', 'color_spaces.py'),
                          ('kmeans_code_sha256', 'segmentation.py'),
                          ('mask_code_sha256', 'segmentation_metrics.py')]:
        if protocol.get(key) != digest(Path(__file__).with_name(filename)):
            raise ValueError('Le code a changé depuis le gel ; relancer l’étude avant un nouveau test.')
    return protocol


def _inside(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Chemin absent ou extérieur au jeu indépendant : {value}')
    return path


@threadpool_limits.wrap(limits=1)
def evaluate_external(manifest=None, protocol_path=None, root=ROOT):
    root = Path(root).resolve()
    manifest = Path(manifest) if manifest else root / 'data/evaluation_external/manifest.csv'
    output = root / 'results/external_segmentation'
    data = pd.read_csv(manifest, keep_default_na=False)
    if data.empty:
        status = dict(status='awaiting_new_annotated_images', n_images=0,
                      note='Aucune mesure indépendante : le manifeste ne contient pas de nouvelle image annotée.')
        write_json(output / 'status.json', status)
        return status
    protocol_path = Path(protocol_path) if protocol_path else root / 'results/robustness/frozen_protocol.json'
    protocol = validate_protocol(protocol_path)
    for image_id, audit in protocol.get('tuning_reference_audit', {}).items():
        if digest(root / audit['annotation_path']) != audit['annotation_sha256']:
            raise ValueError(f'La référence de mise au point a changé : {image_id} ; relancer l’étude.')
    required = {'image_id', 'filename', 'annotation', 'scene_id', 'independence_confirmed'}
    if not required <= set(data.columns) or data['image_id'].duplicated().any():
        raise ValueError('Colonnes obligatoires manquantes ou identifiants dupliqués.')
    if not data['independence_confirmed'].astype(str).str.strip().str.lower().isin(['oui', 'yes', 'true', '1']).all():
        raise ValueError('Confirmer explicitement l’indépendance de chaque photo dans le manifeste.')
    seen = protocol.get('seen_images', {})
    known_bytes, known_pixels = set(seen.get('file_sha256', [])), set(seen.get('pixel_sha256', []))
    known_ids, known_scenes = set(seen.get('image_ids', [])), set(seen.get('scene_ids', []))
    if not known_bytes or not known_pixels:
        raise ValueError('Le protocole ne décrit pas les images déjà étudiées.')
    # Valider tout le jeu avant de calculer ou publier le moindre score.
    examples, new_bytes, new_pixels = [], set(), set()
    for row in data.to_dict('records'):
        if not row['image_id'].strip() or not row['scene_id'].strip():
            raise ValueError('Chaque image doit avoir un identifiant et une scène.')
        if row['image_id'] in known_ids or row['scene_id'] in known_scenes:
            raise ValueError('Une image ou une scène est déjà connue du développement.')
        image_path, annotation_path = _inside(manifest.parent, row['filename']), _inside(manifest.parent, row['annotation'])
        file_sha = digest(image_path)
        original, rgb = load_srgb_photo(image_path)
        pixel_sha = pixel_fingerprint(rgb)
        if file_sha in known_bytes or pixel_sha in known_pixels:
            raise ValueError(f'Photo déjà étudiée : {row["image_id"]}')
        if file_sha in new_bytes or pixel_sha in new_pixels:
            raise ValueError('Deux lignes décrivent la même photo.')
        new_bytes.add(file_sha)
        new_pixels.add(pixel_sha)
        reference = read_polygon_mask(annotation_path, expected_size=original.size)
        if not reference.any():
            raise ValueError('Une photo de ce jeu doit contenir au moins un fruit annoté.')
        reference = np.asarray(Image.fromarray(reference.astype(np.uint8) * 255).resize(
            (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 0
        examples.append((row, rgb, reference, file_sha, digest(annotation_path)))
    rows = []
    for row, rgb, reference, file_sha, annotation_sha in examples:
        features = dict(zip(SPACES, prepare_color_features(rgb)))[protocol['color_space']]
        _, labels = segment_kmeans(features, protocol['k'], seed=protocol['seed'])
        mask, details = predict_foreground(labels.reshape(rgb.shape[:2]), rgb, protocol['method'])
        rows.append(dict(image_id=row['image_id'], scene_id=row['scene_id'],
                         background=row.get('background', ''), lighting=row.get('lighting', ''),
                         source=row.get('source', ''), image_sha256=file_sha, annotation_sha256=annotation_sha,
                         applied_method=details['applied_method'], **pixel_diagnostics(reference, mask)))
    frame = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'scores.csv', index=False)
    summary = dict(status='completed_declared_independent_evaluation', n_images=len(frame),
                   n_scenes=int(frame.scene_id.nunique()), iou_mean=float(frame.iou.mean()),
                   dice_mean=float(frame.dice.mean()), protocol_sha256=digest(protocol_path),
                   manifest_sha256=digest(manifest), source='new_images_with_manual_annotations',
                   independence='déclaration explicite ; copies exactes et pixels normalisés contrôlés ; quasi-doublons non certifiés')
    write_json(output / 'status.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    try:
        result = evaluate_external(args.manifest, args.protocol, args.root)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Évaluation impossible : {error}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
