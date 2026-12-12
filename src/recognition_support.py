"""Abstention quand une région ne ressemble à aucun support appris de sa classe.

Un score SVM élevé hors du domaine appris peut provenir du biais du modèle.
Le seuil est dérivé des supports d'apprentissage, sans lire d'image de test.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from recognition import CLASSES, load_photo
from region_recognition import region_proposals, extract_features, _regularize_instance, PARAMETERS
from general_recognition import universal_proposals

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def support_envelopes(estimator):
    steps = getattr(estimator, 'named_steps', {})
    classifier = steps.get('classifier')
    if classifier is None or not hasattr(classifier, 'support_vectors_') or getattr(classifier, 'kernel', None) != 'rbf':
        return None
    labels = np.repeat(classifier.classes_, classifier.n_support_)
    envelopes = {}
    for label in classifier.classes_:
        vectors = np.unique(classifier.support_vectors_[labels == label], axis=0)
        if len(vectors) < 2:
            continue
        distances = cdist(vectors, vectors, 'sqeuclidean')
        np.fill_diagonal(distances, np.inf)
        threshold = max(float(np.quantile(distances.min(axis=1), 0.99)), 1e-9)
        envelopes[str(label)] = dict(vectors=vectors, threshold=threshold, count=len(vectors))
    return envelopes


def support_evidence(estimator, vectors, labels):
    envelopes = support_envelopes(estimator)
    if envelopes is None:
        return [None] * len(labels)
    transformed = estimator[:-1].transform(vectors)
    evidence = []
    for row, label in zip(transformed, labels):
        envelope = envelopes.get(str(label))
        if envelope is None:
            evidence.append(None)
            continue
        distance = float(cdist(row[None, :], envelope['vectors'], 'sqeuclidean').min())
        evidence.append(dict(squared_distance=distance, threshold=envelope['threshold'],
                             ratio=distance / envelope['threshold'], supported=distance <= envelope['threshold']))
    return evidence


def guard_detections(estimator, vectors, detections):
    """Les vecteurs doivent correspondre, dans le même ordre, aux détections."""
    if len(vectors) != len(detections):
        raise ValueError('Vecteurs et détections non alignés.')
    if not detections:
        return []
    evidence = support_evidence(estimator, vectors, [d['label'] for d in detections])
    guarded = [dict(d) for d in detections]
    for detection, item in zip(guarded, evidence):
        if item is not None:
            detection['training_support'] = item
            if not item['supported']:
                detection['candidate_label'] = detection['label']
                detection['label'] = 'indetermine'
                detection['recognition_status'] = 'outside_training_support'
    return guarded


def guard_uploaded_prediction(path, bundle, result):
    """Vérifier les régions exactes du moteur, sans reconstruire un masque de boîte."""
    if not isinstance(bundle, dict) or not result.get('detections'):
        return result
    estimator = bundle.get('estimator')
    if support_envelopes(estimator) is None:
        return result
    _, rgb = load_photo(path, max_side=max(result['processing_size']))
    if rgb.shape[:2] != (result['processing_size'][1], result['processing_size'][0]):
        raise ValueError('La vérification du support est désalignée sur la photo.')
    if result.get('localisation') == 'universal_kmeans_objectness_v1':
        masks = universal_proposals(rgb, bundle['localisation_parameters'])
    elif result.get('localisation') == 'kmeans_regions_with_background_rejection_v2':
        masks, _ = region_proposals(rgb, bundle['localisation_parameters'])
    else:
        return result
    vectors = []
    for detection in result['detections']:
        index = detection['proposal_index']
        if not 0 <= index < len(masks):
            raise ValueError('La région ne correspond plus aux propositions du moteur.')
        mask = masks[index]
        if detection.get('mask_refined'):
            mask = _regularize_instance(mask, PARAMETERS['instance_opening_fraction'])
        vectors.append(extract_features(rgb, mask))
    detections = guard_detections(estimator, np.stack(vectors), result['detections'])
    counts = {label: sum(d['label'] == label for d in detections) for label in CLASSES}
    return {**result, 'detections': detections, 'classes_presentes': sorted(c for c, n in counts.items() if n),
            'regions_par_classe': {c: n for c, n in counts.items() if n},
            'unrecognized_regions': sum(d['label'] == 'indetermine' for d in detections),
            'recognition_guard': dict(method='classwise_support_loo_quantile99', source_sha256=SOURCE_SHA256,
                                      scope='Abstention de prudence ; ne prouve pas la justesse des régions acceptées.')}
