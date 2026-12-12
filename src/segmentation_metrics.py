"""Masques et mesures communes, sans exécution d'expériences à l'import."""

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab


BASELINE_METHOD = 'border_majority_2pct'
METHODS = (BASELINE_METHOD, 'border_connected', 'neutral_multibg_connected')
RULE_PARAMETERS = dict(border_fraction=0.02, min_border_share=0.10,
                       max_neutral_chroma=12.0, connectivity=8)


def border_band(shape, fraction=0.02):
    if len(shape) != 2 or min(shape) <= 0 or not 0 < fraction < 0.5:
        raise ValueError('Dimensions ou épaisseur du contour invalides.')
    width = max(1, round(fraction * min(shape)))
    border = np.zeros(shape, bool)
    border[:width] = border[-width:] = True
    border[:, :width] = border[:, -width:] = True
    return border


def _validate_labels(labels):
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.size == 0 or not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0:
        raise ValueError('Une carte 2D non vide de groupes entiers positifs ou nuls est nécessaire.')
    return labels


def _connected_to_edge(candidate):
    edge = np.zeros_like(candidate, bool)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    return ndi.binary_propagation(candidate & edge, mask=candidate,
                                  structure=np.ones((3, 3), bool))


def predict_foreground(labels, rgb=None, method=BASELINE_METHOD):
    """Comparer une règle historique et deux variantes spatiales explicites.

    La variante neutre ne change la règle que lorsque plusieurs groupes peu
    chromatiques sont présents au contour. Les seuils sont fixes et communs
    aux espaces couleur ; aucune référence manuelle n'est lue par cette fonction.
    """
    labels = _validate_labels(labels)
    if method not in METHODS:
        raise ValueError(f'Règle de fond inconnue : {method}')
    band = border_band(labels.shape)
    counts = np.bincount(labels[band])
    majority = int(counts.argmax())
    groups = [majority]
    actual = BASELINE_METHOD
    background = labels == majority
    if method == 'border_connected':
        propagated = _connected_to_edge(background)
        if propagated.any():
            background, actual = propagated, method
    elif method == 'neutral_multibg_connected':
        if rgb is None or rgb.shape != (*labels.shape, 3) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError('Une image RGB normalisée, finie et alignée est nécessaire.')
        chroma = np.linalg.norm(rgb2lab(rgb)[..., 1:], axis=-1)
        size = int(labels.max()) + 1
        area = np.bincount(labels.ravel(), minlength=size)
        sums = np.bincount(labels.ravel(), weights=chroma.ravel(), minlength=size)
        means = np.divide(sums, area, out=np.full(size, np.inf), where=area > 0)
        shares = np.bincount(labels[band], minlength=size) / band.sum()
        selected = np.flatnonzero((shares >= RULE_PARAMETERS['min_border_share'])
                                  & (means <= RULE_PARAMETERS['max_neutral_chroma'])).tolist()
        # Éviter la suppression de tous les groupes et conserver le comportement
        # historique lorsqu'un seul fond neutre est identifié.
        if majority in selected and 2 <= len(selected) < np.count_nonzero(area):
            propagated = _connected_to_edge(np.isin(labels, selected))
            if propagated.any():
                background, groups, actual = propagated, selected, method
    details = dict(background_cluster=majority, background_clusters=groups,
                   requested_method=method, applied_method=actual,
                   background_fraction=float(background.mean()))
    return ~background, details


def create_predicted_mask(label_map):
    predicted, details = predict_foreground(label_map)
    return predicted, details['background_cluster']


def compute_overlap_scores(reference_mask, predicted_mask):
    reference_mask, predicted_mask = np.asarray(reference_mask), np.asarray(predicted_mask)
    if reference_mask.ndim != 2 or reference_mask.shape != predicted_mask.shape:
        raise ValueError('Les masques doivent être 2D et avoir les mêmes dimensions.')
    if reference_mask.dtype != np.bool_ or predicted_mask.dtype != np.bool_:
        raise ValueError('Les masques doivent être booléens.')
    intersection = np.count_nonzero(reference_mask & predicted_mask)
    union = np.count_nonzero(reference_mask | predicted_mask)
    total = np.count_nonzero(reference_mask) + np.count_nonzero(predicted_mask)
    return (intersection / union if union else np.nan,
            2 * intersection / total if total else np.nan)


def pixel_diagnostics(reference, predicted):
    iou, dice = compute_overlap_scores(reference, predicted)
    tp = int(np.count_nonzero(reference & predicted))
    fp = int(np.count_nonzero(~reference & predicted))
    fn = int(np.count_nonzero(reference & ~predicted))
    negatives = int(np.count_nonzero(~reference))
    positives = int(np.count_nonzero(reference))
    return dict(iou=iou, dice=dice, true_positive_pixels=tp,
                false_positive_pixels=fp, false_negative_pixels=fn,
                fruit_recall=tp / positives if positives else np.nan,
                background_false_positive_rate=fp / negatives if negatives else np.nan)
