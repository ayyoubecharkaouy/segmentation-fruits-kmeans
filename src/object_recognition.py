"""Proposer des objets complets avant de classer leurs caractéristiques locales."""
import hashlib
from pathlib import Path

import numpy as np
from skimage import color, morphology
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from balanced_recognition import COLUMNS as BALANCED_COLUMNS, balance_feature_families
from threadpoolctl import threadpool_limits

from recognition import foreground_mask, object_masks, load_photo, mask_contours, CLASSES
from region_recognition import PARAMETERS, _split_uniform_region, _fill_small_holes, _regularize_instance, extract_features
from general_recognition import universal_proposals, mask_bbox

MODEL = Path(__file__).resolve().parents[1] / 'models/fruit_objects.joblib'
METHOD = 'complete_kmeans_regions_v1'
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# Les moments Hu signés et les textures sensibles au style ne participent pas
# à cette variante. Aucune coordonnée absolue ni taille de fichier n'est utilisée.
COLUMNS = list(range(6)) + list(range(13, 61)) + list(range(685, 733))


@threadpool_limits.wrap(limits=1)
def complete_proposals(rgb, family='hybrid'):
    """Même parcours sur chaque photo : noyaux chromatiques, forme et K-means."""
    lab = color.rgb2lab(rgb)
    h, w = rgb.shape[:2]
    width = max(1, round(.02 * min(h, w)))
    border = np.ones((h, w), bool)
    border[width:-width, width:-width] = False
    ab = lab[..., 1:]
    contrast = np.linalg.norm(ab - np.median(ab[border], axis=0), axis=-1)
    values = contrast[border]
    median = np.median(values)
    threshold = max(6., float(median + 3 * 1.4826 * np.median(np.abs(values - median))))
    chromatic = contrast > threshold
    complete = []
    minimum = max(30, int(.003 * h * w))
    for component in object_masks(foreground_mask(rgb)):
        core = morphology.opening(component & chromatic, morphology.disk(1))
        core = _fill_small_holes(core, minimum) & component
        support = core if core.sum() >= component.sum() / 2 else component
        parts = _split_uniform_region(lab, support, PARAMETERS, depth=PARAMETERS['k'])
        complete.extend(parts if len(parts) > 1 else [support])
    # Les propositions complètes arrivent avant les variantes de couleur.
    # La décision finale reste apprise, sans connaître le type de photo.
    unique = {}
    if family not in ('complete', 'hybrid'):
        raise ValueError('Famille de propositions inconnue.')
    candidates = complete if family == 'complete' else complete + universal_proposals(rgb)
    for mask in candidates:
        if minimum <= mask.sum() <= .85 * mask.size:
            mask = _regularize_instance(mask, .1)
            if mask.sum() >= minimum:
                unique.setdefault(np.packbits(mask).tobytes(), mask)
    return list(unique.values())[:100]


def clip_standardized(values):
    """Borner l'effet des mesures presque constantes dans le petit apprentissage."""
    return np.clip(values, -4., 4.)


def make_classifier(name):
    if name.startswith('balanced_'):
        return Pipeline([
            ('select', ColumnTransformer([('features', 'passthrough', BALANCED_COLUMNS)])),
            ('scale', StandardScaler()),
            ('clip', FunctionTransformer(clip_standardized)),
            ('families', FunctionTransformer(balance_feature_families, kw_args={'weights': (1/3, 1/3, 1/3)})),
            ('classifier', SVC(C=float(name.removeprefix('balanced_')), gamma=1., probability=True, random_state=42)),
        ])
    steps = [('select', ColumnTransformer([('features', 'passthrough', COLUMNS)]))]
    if name == 'forest':
        return Pipeline(steps + [('classifier', RandomForestClassifier(
            n_estimators=200, min_samples_leaf=1, max_features=.7, random_state=42, n_jobs=1))])
    c = float(name.removeprefix('svm_'))
    return Pipeline(steps + [('scale', StandardScaler()),
                            ('clip', FunctionTransformer(clip_standardized)),
                            ('classifier', SVC(C=c, gamma='scale', probability=True, random_state=42))])


def detections_from_objects(bundle, masks, vectors):
    if not len(masks):
        return []
    categories = bundle['estimator'].predict_proba(vectors)
    rejector = bundle['objectness_estimator']
    objectness = rejector.predict_proba(vectors[:, bundle['objectness_columns']])[:, list(rejector.classes_).index(1)]
    candidates = []
    for index, (mask, probabilities, completeness) in enumerate(zip(masks, categories, objectness)):
        best = int(probabilities.argmax())
        if probabilities[best] < bundle['min_score'] or completeness < bundle['object_threshold']:
            continue
        score = float(probabilities[best])
        candidates.append(dict(label=str(bundle['estimator'].classes_[best]), score=score,
            proposal_index=index, bbox=mask_bbox(mask), foreground_score=float(completeness),
            objectness_score=float(completeness),
            ranking_score=float(score * completeness * (mask.sum() / mask.size)**bundle['rank_area_power']),
            class_scores={str(c): float(v) for c, v in zip(bundle['estimator'].classes_, probabilities)}))
    kept = []
    for item in sorted(candidates, key=lambda d: d['ranking_score'], reverse=True):
        first = masks[item['proposal_index']]
        duplicate = False
        for other in kept:
            second = masks[other['proposal_index']]
            intersection = np.count_nonzero(first & second)
            union = first.sum() + second.sum() - intersection
            if intersection / max(union, 1) > .45 or intersection / max(min(first.sum(), second.sum()), 1) > .85:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


@threadpool_limits.wrap(limits=1)
def predict_object_photo(path, bundle):
    if bundle.get('object_source_sha256') != SOURCE_SHA256:
        raise ValueError('Le modèle des objets doit être recalculé après une modification de son moteur.')
    original, rgb = load_photo(path, max_side=256)
    masks = complete_proposals(rgb, bundle.get('proposal_family', 'hybrid'))
    vectors = np.stack([extract_features(rgb, m) for m in masks]) if masks else np.empty((0, 733))
    detections = detections_from_objects(bundle, masks, vectors)
    union = np.zeros(rgb.shape[:2], bool)
    scale = np.array([original.width / rgb.shape[1], original.height / rgb.shape[0]])
    for index, detection in enumerate(detections):
        mask = masks[detection['proposal_index']]
        union |= mask
        box = detection['bbox']
        detection['bbox'] = [*np.floor(np.array(box[:2]) * scale).astype(int).tolist(),
                             *np.minimum(original.size, np.ceil(np.array(box[2:]) * scale)).astype(int).tolist()]
        detection['contours'] = mask_contours(mask, original.size)
        detection['region_id'] = index + 1
    labels = sorted({d['label'] for d in detections})
    result = dict(image=str(path), image_size=list(original.size), processing_size=[rgb.shape[1], rgb.shape[0]],
                  detections=detections, classes_presentes=labels,
                  regions_par_classe={c: sum(d['label'] == c for d in detections) for c in labels},
                  candidate_count=len(masks), localisation=METHOD, implementation_sha256=SOURCE_SHA256,
                  model_sha256=bundle.get('model_sha256'), protocol_sha256=bundle['protocol_sha256'],
                  min_score=bundle['min_score'], object_threshold=bundle['object_threshold'],
                  rank_area_power=bundle['rank_area_power'],
                  scope='Propositions complètes et classification classique ; les scores ne garantissent pas la justesse.')
    return result, original, union


def load_object_classifier(path=MODEL):
    import joblib
    bundle = joblib.load(path)
    required = {'estimator', 'objectness_estimator', 'objectness_columns', 'min_score', 'object_threshold',
                'rank_area_power', 'protocol_sha256', 'training_scene_ids', 'validation_scene_ids', 'test_scene_ids'}
    if not required <= bundle.keys() or bundle.get('localisation') != METHOD or bundle.get('object_source_sha256') != SOURCE_SHA256:
        raise ValueError('Modèle des objets absent, incomplet ou incompatible.')
    splits = [set(bundle[key]) for key in ('training_scene_ids', 'validation_scene_ids', 'test_scene_ids')]
    if any(splits[a] & splits[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Fuite de scènes dans le modèle des objets.')
    bundle['model_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return bundle
