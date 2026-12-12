"""Contours et catégories prédits sur une photo importée, sans référence manuelle."""

import io
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
from threadpoolctl import threadpool_limits

from recognition import DEFAULT_MODEL, load_classifier, predict_photo, render_prediction
from web_inference import validate_upload
from recognition_support import guard_uploaded_prediction
from object_recognition import METHOD as OBJECT_METHOD, predict_object_photo
from learned_recognition import METHOD as LEARNED_METHOD, predict_learned_photo


@threadpool_limits.wrap(limits=1)
def predict_uploaded_photo(content, filename, bundle=None):
    validate_upload(content)
    if bundle is None:
        bundle = load_classifier(DEFAULT_MODEL)
    name = Path(filename.replace('\\', '/')).name or 'photo.jpg'
    with tempfile.TemporaryDirectory(prefix='fruit-web-recognition-') as temporary:
        source = Path(temporary) / 'photo'
        source.write_bytes(content)
        if isinstance(bundle, dict) and bundle.get('localisation') == LEARNED_METHOD:
            result, original, mask = predict_learned_photo(source, bundle)
        elif isinstance(bundle, dict) and bundle.get('localisation') == OBJECT_METHOD:
            result, original, mask = predict_object_photo(source, bundle)
            result['training_scope'] = bundle.get('training_scope', 'train_only_after_validation_selection')
            result['selection_model_sha256'] = bundle.get('selection_model_sha256', bundle.get('model_sha256'))
        else:
            result, original, mask = predict_photo(source, bundle)
            result = guard_uploaded_prediction(source, bundle, result)
    result['image'] = name
    if mask.shape != (result['processing_size'][1], result['processing_size'][0]):
        raise ValueError('Le masque de reconnaissance n’est pas aligné sur la photo préparée.')
    # La frontière du masque prédit est affichée à la résolution originale.
    # Le masque reste celui du moteur ; aucune annotation du jeu n’est consultée.
    outlined = original.copy()
    visible = [d for d in result['detections'] if d.get('recognition_status') != 'outside_training_support']
    if all('contours' in detection for detection in visible):
        draw = ImageDraw.Draw(outlined)
        for detection in visible:
            for contour in detection['contours']:
                if len(contour) >= 2:
                    draw.line([tuple(point) for point in contour], fill=(0, 225, 220),
                              width=max(2, min(original.size) // 400))
    else:
        # Compatibilité avec les sorties historiques qui ne contiennent que
        # le masque réuni ; les sorties actuelles gardent chaque contour.
        resized = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
            original.size, Image.Resampling.NEAREST)) > 0
        boundary = find_boundaries(resized, mode='inner')
        if boundary.any():
            boundary = ndi.binary_dilation(boundary, iterations=max(1, min(original.size) // 800))
        pixels = np.asarray(outlined).copy()
        pixels[boundary] = [0, 225, 220]
        outlined = Image.fromarray(pixels)
    font_size = max(14, min(original.size) // 45)
    annotated = render_prediction({**result, 'detections': visible}, outlined, draw_boxes=False, font_size=font_size)
    buffer = io.BytesIO()
    annotated.save(buffer, format='PNG')
    return dict(result=result, image=buffer.getvalue(),
                json=json.dumps(result, ensure_ascii=False, indent=2).encode('utf-8'))
