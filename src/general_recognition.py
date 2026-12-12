"""Propositions communes à toutes les photos et rejet appris des fragments.

Aucun choix de méthode fondé sur le type d'image, le fichier ou ses annotations.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from threadpoolctl import threadpool_limits

from recognition import load_photo, foreground_mask, object_masks, mask_contours
from region_recognition import PARAMETERS, _lab_region_proposals, _regularize_instance, extract_features, suppress_duplicates

METHOD = 'universal_kmeans_objectness_v1'
FEATURE_VERSION = 'color_shape_texture_local_v2'
ENGINE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / 'models/fruit_generalization.joblib'
PARAMS = dict(ks=[3, 4, 5, 6], min_area_fraction=0.003, max_area_fraction=0.85,
              max_proposals=80, max_side=256, nms_iou=0.45, containment=0.85,
              opening_fraction=0.10)


def mask_bbox(mask):
    yy, xx = np.nonzero(mask)
    if not len(yy):
        raise ValueError('Une région ne peut pas être vide.')
    return [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]


@threadpool_limits.wrap(limits=1)
def universal_proposals(rgb, parameters=None):
    params = {**PARAMS, **(parameters or {})}
    masks = object_masks(foreground_mask(rgb))
    for k in params['ks']:
        options = {**PARAMETERS, 'k': k, 'min_area_fraction': params['min_area_fraction'],
                   'max_area_fraction': params['max_area_fraction']}
        masks.extend(_lab_region_proposals(rgb, options))
    unique = {}
    minimum = max(30, int(rgb.shape[0] * rgb.shape[1] * params['min_area_fraction']))
    for mask in masks:
        if minimum <= mask.sum() <= params['max_area_fraction'] * mask.size:
            cleaned = _regularize_instance(mask, params['opening_fraction'])
            if cleaned.sum() < minimum:
                continue
            key = np.packbits(cleaned).tobytes()
            unique.setdefault(key, cleaned)
    ordered = sorted(unique.values(), key=lambda mask: -int(mask.sum()))
    return ordered[:params['max_proposals']]


def describe_proposals(rgb, parameters=None):
    masks = universal_proposals(rgb, parameters)
    vectors = np.stack([extract_features(rgb, mask) for mask in masks]) if masks else np.empty((0, 733), np.float32)
    return masks, vectors


def detections_from_features(bundle, masks, vectors, score_threshold=None, object_threshold=None):
    if not len(masks):
        return []
    class_threshold = bundle.get('min_score', 0.45) if score_threshold is None else score_threshold
    region_threshold = bundle.get('object_threshold', 0.5) if object_threshold is None else object_threshold
    if not 0 <= class_threshold <= 1 or not 0 <= region_threshold <= 1:
        raise ValueError('Les seuils doivent être compris entre 0 et 1.')
    probabilities = bundle['estimator'].predict_proba(vectors)
    estimator = bundle['objectness_estimator']
    columns = bundle['objectness_columns']
    objectness = estimator.predict_proba(vectors[:, columns])[:, list(estimator.classes_).index(1)]
    candidates = []
    for index, (mask, scores, complete_score) in enumerate(zip(masks, probabilities, objectness)):
        best = int(scores.argmax())
        if scores[best] < class_threshold or complete_score < region_threshold:
            continue
        candidates.append(dict(region_id=index + 1, proposal_index=index,
                               label=str(bundle['estimator'].classes_[best]), score=float(scores[best]),
                               foreground_score=float(complete_score), objectness_score=float(complete_score),
                               class_scores={str(c): float(v) for c, v in zip(bundle['estimator'].classes_, scores)},
                               bbox=mask_bbox(mask), area_processing_pixels=int(mask.sum())))
    params = {**PARAMS, **bundle.get('localisation_parameters', {})}
    return suppress_duplicates(candidates, params['nms_iou'], params['containment'], masks=masks)


@threadpool_limits.wrap(limits=1)
def predict_general_photo(path, bundle, min_score=None, max_side=None):
    # La résolution fait partie du protocole évalué, au lieu de dépendre du type
    # ou du contenu de la photo importée.
    params = {**PARAMS, **bundle['localisation_parameters']}
    original, rgb = load_photo(path, max_side=params['max_side'])
    masks, vectors = describe_proposals(rgb, params)
    detections = detections_from_features(bundle, masks, vectors, score_threshold=min_score)
    union = np.zeros(rgb.shape[:2], bool)
    sx, sy = original.width / rgb.shape[1], original.height / rgb.shape[0]
    for index, item in enumerate(detections):
        mask = masks[item['proposal_index']]
        union |= mask
        item['region_id'] = index + 1
        x0, y0, x1, y1 = item['bbox']
        item['bbox'] = [int(np.floor(x0 * sx)), int(np.floor(y0 * sy)),
                        min(original.width, int(np.ceil(x1 * sx))), min(original.height, int(np.ceil(y1 * sy)))]
        item['contours'] = mask_contours(mask, original.size)
    labels = sorted({d['label'] for d in detections})
    result = dict(image=str(path), image_size=list(original.size), processing_size=[rgb.shape[1], rgb.shape[0]],
                  classes_presentes=labels, regions_par_classe={c: sum(d['label'] == c for d in detections) for c in labels},
                  detections=detections, candidate_count=len(masks), localisation=METHOD,
                  inference_revision=METHOD, implementation_sha256=ENGINE_SHA256,
                  model_sha256=bundle.get('model_sha256'), protocol_sha256=bundle['protocol_sha256'],
                  min_score=bundle['min_score'], object_threshold=bundle['object_threshold'],
                  score_interpretation='Scores de catégorie et de région complète ; probabilités non calibrées sur les scènes réelles.',
                  scope='Modèle classique évalué par scènes ; composites contrôlés distincts des photos naturelles.')
    return result, original, union
