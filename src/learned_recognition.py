"""Segmentation apprise couleur/texture, instances spatiales, rejet des non-cibles.

Une seule procédure et une seule échelle pour toutes les photos. Aucune référence,
aucun nom de fichier et aucune information de séance ne participe à l'inférence.
"""
import hashlib
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage as ndi
from skimage import color, morphology
from threadpoolctl import threadpool_limits

from recognition import CLASSES, ROOT, load_photo, object_masks, mask_contours
from region_recognition import PARAMETERS, _split_uniform_region, _fill_small_holes, extract_features
from general_recognition import mask_bbox

METHOD = 'learned_foreground_spatial_instances_v1'
MODEL = ROOT / 'models/fruit_learned.joblib'
MAX_SIDE = 384
FEATURE_COLUMNS = list(range(13, 61)) + list(range(605, 685)) + list(range(697, 733))
REGION_COLUMNS = list(range(61)) + list(range(605, 733))


def source_hash():
    names = ('learned_recognition.py', 'recognition.py', 'region_recognition.py', 'general_recognition.py')
    return hashlib.sha256(b''.join((Path(__file__).parent / name).read_bytes() for name in names)).hexdigest()


def pixel_features(rgb):
    """Couleur et statistiques locales à trois échelles, sans coordonnées absolues."""
    rgb = np.asarray(rgb, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError('Une image RGB finie dans [0,1] est requise.')
    lab = color.rgb2lab(rgb).astype(np.float32) / np.array([100., 128., 128.], np.float32)
    hsv = color.rgb2hsv(rgb)
    channels = [rgb, lab, (hsv[..., 1] * np.cos(2*np.pi*hsv[..., 0]))[..., None],
                (hsv[..., 1] * np.sin(2*np.pi*hsv[..., 0]))[..., None], hsv[..., 2:3]]
    for sigma in (1., 2., 4.):
        mean = ndi.gaussian_filter(lab, (sigma, sigma, 0))
        square = ndi.gaussian_filter(lab * lab, (sigma, sigma, 0))
        deviation = np.sqrt(np.maximum(0., square - mean * mean))
        gradient = np.hypot(ndi.gaussian_filter(lab[..., 0], sigma, order=(1, 0)),
                            ndi.gaussian_filter(lab[..., 0], sigma, order=(0, 1)))
        channels.extend((mean, deviation, gradient[..., None]))
    return np.concatenate(channels, axis=-1).astype(np.float32)


def foreground_probability(rgb, estimator):
    values = pixel_features(rgb)
    shape = values.shape[:2]
    pixels = values.reshape(-1, values.shape[-1])
    positive = list(estimator.classes_).index(1)
    probabilities = np.empty(len(pixels), np.float32)
    for start in range(0, len(pixels), 16384):
        probabilities[start:start+16384] = estimator.predict_proba(pixels[start:start+16384])[:, positive]
    return probabilities.reshape(shape)


@threadpool_limits.wrap(limits=1)
def spatial_instances(rgb, probabilities, threshold=.55, split=True):
    if probabilities.shape != rgb.shape[:2]:
        raise ValueError('Les probabilités doivent être alignées sur les pixels.')
    minimum = max(30, round(.0015 * probabilities.size))
    support = probabilities >= threshold
    support = morphology.closing(support, morphology.disk(1))
    support = morphology.remove_small_objects(support, min_size=minimum)
    lab = color.rgb2lab(rgb) if split else None
    params = {**PARAMETERS, 'min_area_fraction': .0015, 'n_init': 3}
    masks = []
    for component in object_masks(support):
        # Limiter le comblement aux petits trous ; les espaces entre fruits restent libres.
        component = _fill_small_holes(component, max(8, round(.02 * component.sum())))
        parts = _split_uniform_region(lab, component, params, depth=3) if split else [component]
        masks.extend(mask for mask in parts if minimum <= mask.sum() <= .95 * mask.size)
    return masks


def classify_instances(bundle, rgb, masks, min_score=None):
    if not masks:
        return [], []
    vectors = np.stack([extract_features(rgb, mask) for mask in masks])
    classifier = bundle['region_estimator']
    scores = classifier.predict_proba(vectors)
    threshold = bundle['config']['min_score'] if min_score is None else min_score
    detections, rejected = [], []
    for index, (mask, probabilities) in enumerate(zip(masks, scores)):
        best = int(np.argmax(probabilities))
        label, score = str(classifier.classes_[best]), float(probabilities[best])
        item = dict(label=label, score=score, proposal_index=index, bbox=mask_bbox(mask),
                    class_scores={str(c): float(p) for c, p in zip(classifier.classes_, probabilities)})
        if label == 'autre' or score < threshold:
            rejected.append({**item, 'reason': 'non_target' if label == 'autre' else 'low_score'})
        else:
            detections.append(item)
    return detections, rejected


@threadpool_limits.wrap(limits=1)
def predict_arrays(rgb, bundle, probabilities=None):
    if max(rgb.shape[:2]) > MAX_SIDE:
        raise ValueError('Le grand côté doit être limité à 384 pixels avant inférence.')
    probability = foreground_probability(rgb, bundle['pixel_estimator']) if probabilities is None else probabilities
    config = bundle['config']
    masks = spatial_instances(rgb, probability, config['pixel_threshold'], config['split_instances'])
    detections, rejected = classify_instances(bundle, rgb, masks)
    return detections, masks, probability, rejected


def predict_learned_photo(path, bundle):
    if bundle.get('source_sha256') != source_hash():
        raise ValueError('Le modèle de segmentation apprise doit être recalculé après modification du moteur.')
    original, rgb = load_photo(path, max_side=MAX_SIDE)
    detections, masks, _, rejected = predict_arrays(rgb, bundle)
    union = np.zeros(rgb.shape[:2], bool)
    scale = np.array(original.size) / np.array([rgb.shape[1], rgb.shape[0]])
    for i, detection in enumerate(detections):
        mask = masks[detection['proposal_index']]
        union |= mask
        box = detection['bbox']
        detection.update(bbox=[*np.floor(np.array(box[:2])*scale).astype(int).tolist(),
                              *np.minimum(original.size, np.ceil(np.array(box[2:])*scale)).astype(int).tolist()],
                         contours=mask_contours(mask, original.size), region_id=i+1)
    labels = sorted({d['label'] for d in detections})
    result = dict(image=str(path), image_size=list(original.size), processing_size=[rgb.shape[1], rgb.shape[0]],
        detections=detections, classes_presentes=labels,
        regions_par_classe={c: sum(d['label'] == c for d in detections) for c in CLASSES},
        candidate_count=len(masks), rejected_regions=len(rejected),
        rejection_counts={key: sum(d['reason'] == key for d in rejected) for key in ('non_target', 'low_score')},
        localisation=METHOD, model_sha256=bundle.get('model_sha256'), implementation_sha256=bundle['source_sha256'],
        protocol_sha256=bundle['protocol_sha256'], training_scope='train_only_after_validation_selection',
        scope='Segmentation couleur/texture et classification locales ; extension expérimentale, scores non calibrés.')
    return result, original, union


def load_learned_classifier(path=MODEL):
    bundle = joblib.load(path)
    required = {'pixel_estimator', 'region_estimator', 'config', 'protocol_sha256', 'scene_splits'}
    if not required <= bundle.keys() or bundle.get('localisation') != METHOD or bundle.get('source_sha256') != source_hash():
        raise ValueError('Modèle de segmentation apprise incomplet ou incompatible.')
    splits = [set(bundle['scene_splits'][key]) for key in ('train', 'validation', 'test')]
    if any(splits[a] & splits[b] for a,b in ((0,1), (0,2), (1,2))):
        raise ValueError('Fuite de scènes dans le modèle de segmentation apprise.')
    bundle['model_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return bundle
