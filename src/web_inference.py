"""Comparer K-means en RGB, HSV circulaire et Lab sur les images importées."""

import io
import json
from pathlib import Path
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from color_spaces import prepare_color_features
from segmentation import segment_kmeans, reconstruct_rgb
from segmentation_io import load_srgb_photo


SPACES = ('RGB', 'HSV_circulaire', 'Lab')
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
PALETTE = np.array([[76, 120, 168], [245, 133, 24], [228, 87, 86],
                    [114, 183, 178], [84, 162, 75], [238, 202, 59]], dtype=np.uint8)


def validate_upload(content):
    if not content:
        raise ValueError('Le fichier est vide. Choisir une image JPG, PNG ou WebP.')
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError('L’image dépasse 20 Mo. Réduire sa taille avant de l’importer.')
    try:
        with Image.open(io.BytesIO(content)) as image:
            # Des photos .jpg avec métadonnées MPF sont reconnues comme MPO
            # par Pillow. load_srgb_photo lit leur vue principale (image 0).
            if image.format not in {'JPEG', 'MPO', 'PNG', 'WEBP'}:
                raise ValueError('Format non pris en charge. Choisir une image JPG, PNG ou WebP.')
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError('L’image dépasse 24 millions de pixels. Réduire sa résolution.')
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError('Impossible de lire cette image. Le fichier peut être endommagé.') from error


def png_bytes(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format='PNG')
    return stream.getvalue()


@threadpool_limits.wrap(limits=1)
def analyse_image(content, filename, ks=(3, 4, 5, 6)):
    """Calculer les mêmes mesures pour les trois espaces, sans classifieur."""
    validate_upload(content)
    ks = tuple(ks)
    if not ks or len(set(ks)) != len(ks) or any(type(k) is not int or k not in (3, 4, 5, 6) for k in ks):
        raise ValueError('Choisir des valeurs de K distinctes entre 3 et 6.')
    ks = tuple(sorted(ks))
    filename = Path(filename.replace('\\', '/')).name or 'image.png'
    original, rgb = load_srgb_photo(io.BytesIO(content))
    features = dict(zip(SPACES, prepare_color_features(rgb)))
    sample = np.random.default_rng(42).choice(rgb.shape[0] * rgb.shape[1],
                                            size=min(2000, rgb.shape[0] * rgb.shape[1]), replace=False)
    configurations, records = [], []
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('image_preparee.png', png_bytes(np.rint(rgb * 255).astype(np.uint8)))
        for k in ks:
            for space in SPACES:
                space_features = features[space]
                start = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    model, labels = segment_kmeans(space_features, k, seed=42)
                elapsed = time.perf_counter() - start
                reconstruction, _ = reconstruct_rgb(rgb, labels, k)
                label_map = labels.reshape(rgb.shape[:2]).astype(np.uint8)
                sample_labels = labels[sample]
                observed = len(np.unique(labels))
                sample_clusters = len(np.unique(sample_labels))
                silhouette = None
                if 2 <= sample_clusters < len(sample):
                    silhouette = float(silhouette_score(space_features[sample], sample_labels))
                record = dict(color_space=space, k=k, seed=42, observed_clusters=observed,
                              inertia_per_pixel=float(model.inertia_ / len(labels)),
                              mse_rgb=float(np.mean((rgb - reconstruction) ** 2)),
                              silhouette=silhouette, execution_time=elapsed, n_iter=int(model.n_iter_))
                reconstructed_png = png_bytes(np.rint(reconstruction * 255).clip(0, 255).astype(np.uint8))
                clusters_png = png_bytes(PALETTE[label_map])
                configurations.append(dict(color_space=space, k=k, reconstruction=reconstructed_png,
                                           clusters=clusters_png))
                records.append(record)
                stem = f'{space}_k{k}_seed42'
                archive.writestr(f'{stem}_couleurs.png', reconstructed_png)
                archive.writestr(f'{stem}_groupes.png', clusters_png)
                labels_buffer = io.BytesIO()
                np.save(labels_buffer, label_map, allow_pickle=False)
                archive.writestr(f'{stem}_labels.npy', labels_buffer.getvalue())
        result = dict(image=filename, original_size=list(original.size),
                      processing_size=[rgb.shape[1], rgb.shape[0]],
                      parameters=dict(ks=list(ks), spaces=list(SPACES), seed=42, n_init=10,
                                      max_iter=300, init='k-means++', algorithm='lloyd',
                                      silhouette_sample_size=len(sample)),
                      metrics=records)
        csv = pd.DataFrame(records).to_csv(index=False).encode('utf-8')
        archive.writestr('mesures.csv', csv)
        archive.writestr('parametres_et_mesures.json', json.dumps(result, ensure_ascii=False,
                                                                 indent=2, allow_nan=False))
    return dict(result=result, original=png_bytes(np.rint(rgb * 255).astype(np.uint8)),
                configurations=configurations, csv=csv, archive=archive_buffer.getvalue())
