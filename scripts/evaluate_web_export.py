"""Comparer les cartes exportées par Streamlit à une annotation acceptée."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mini-projet-matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from annotation_io import read_polygon_mask
from segmentation import reconstruct_rgb
from segmentation_io import load_srgb_photo
from segmentation_metrics import BASELINE_METHOD, pixel_diagnostics, predict_foreground


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_export(image_id, root=ROOT):
    root = Path(root)
    if not re.fullmatch(r'ext\d{3}', image_id):
        raise ValueError('Identifiant attendu : ext001, ext002, etc.')
    folder = root / 'data/evaluation_external'
    candidates = pd.read_csv(folder / 'candidates.csv').set_index('image_id')
    photo = folder / candidates.loc[image_id, 'filename']
    annotation = folder / 'annotations' / f'{image_id}.json'
    review = json.loads((folder / 'annotation_reviews.json').read_text()).get(image_id, {})
    if review.get('status') != 'user_accepted_proposal':
        raise ValueError('Faire vérifier et accepter visuellement cette annotation avant de calculer ses scores.')
    if review.get('annotation_sha256') != digest(annotation) or review.get('image_sha256') != digest(photo):
        raise ValueError('La photo ou les contours ont changé depuis la revue.')
    original, rgb = load_srgb_photo(photo)
    reference = read_polygon_mask(annotation, expected_size=original.size)
    reference = np.asarray(Image.fromarray(reference.astype(np.uint8) * 255).resize(
        (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 0
    if not reference.any():
        raise ValueError('La référence ne contient aucun pixel cible.')
    archive = root / 'results/labels' / f'{image_id}_segmentations.zip'
    saved_csv = pd.read_csv(root / 'results/tables' / f'{image_id}_comparaison.csv')
    rows, masks = [], {}
    spaces, ks = ('RGB', 'HSV_circulaire', 'Lab'), (3, 4, 5, 6)
    with zipfile.ZipFile(archive) as exported:
        meta = json.loads(exported.read('parametres_et_mesures.json'))
        if meta.get('image') != photo.name or meta.get('original_size') != list(original.size):
            raise ValueError('Cette archive ne décrit pas la photo attendue.')
        prepared = np.asarray(Image.open(io.BytesIO(exported.read('image_preparee.png'))).convert('RGB'))
        if not np.array_equal(prepared, np.rint(rgb * 255).astype(np.uint8)):
            raise ValueError('Les pixels de l’archive ne correspondent pas au prétraitement courant.')
        metrics = pd.DataFrame(meta['metrics'])
        expected = {(space, k, 42) for space in spaces for k in ks}
        for frame in (metrics, saved_csv):
            if len(frame) != 12 or set(zip(frame.color_space, frame.k, frame.seed)) != expected:
                raise ValueError('Les douze configurations RGB/HSV/Lab, K=3..6, graine 42 sont nécessaires.')
        for k in ks:
            for space in spaces:
                labels = np.load(io.BytesIO(exported.read(f'{space}_k{k}_seed42_labels.npy')), allow_pickle=False)
                if (labels.shape != reference.shape or not np.issubdtype(labels.dtype, np.integer)
                        or labels.min() < 0 or labels.max() >= k):
                    raise ValueError('Carte de groupes invalide ou non alignée.')
                row = metrics[(metrics.color_space == space) & (metrics.k == k)].iloc[0]
                previous = saved_csv[(saved_csv.color_space == space) & (saved_csv.k == k)].iloc[0]
                reconstruction, _ = reconstruct_rgb(rgb, labels.ravel(), k)
                mse = float(np.mean((rgb - reconstruction) ** 2))
                if not (np.isclose(mse, row.mse_rgb, rtol=1e-5, atol=1e-8)
                        and np.isclose(row.mse_rgb, previous.mse_rgb, rtol=1e-5, atol=1e-8)):
                    raise ValueError('Les cartes de groupes, les mesures et le CSV ne correspondent pas.')
                prediction, details = predict_foreground(labels, rgb, BASELINE_METHOD)
                masks[space, k] = prediction
                rows.append(dict(image_id=image_id, color_space=space, k=k, seed=42,
                                 selection_method=BASELINE_METHOD, background_cluster=details['background_cluster'],
                                 reference_quality='contours_manuels_approximatifs_acceptes_visuellement',
                                 evaluation_scope='diagnostic_exploratoire_non_certifie_independant',
                                 **pixel_diagnostics(reference, prediction)))
    scores = pd.DataFrame(rows)
    table_path = root / 'results/tables' / f'{image_id}_overlap_scores.csv'
    table_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(table_path, index=False)
    figure, axes = plt.subplots(4, 4, figsize=(12, 14), layout='constrained')
    for i, k in enumerate(ks):
        axes[i, 0].imshow(reference, cmap='gray', vmin=0, vmax=1)
        axes[i, 0].set_title(f'Référence identique — K = {k}')
        for j, space in enumerate(spaces, 1):
            row = scores[(scores.color_space == space) & (scores.k == k)].iloc[0]
            axes[i, j].imshow(masks[space, k], cmap='gray', vmin=0, vmax=1)
            axes[i, j].set_title(f'{space.replace("_", " ")} — K = {k}\nIoU = {row.iou:.4f} ; Dice = {row.dice:.4f}', fontsize=10)
        for axis in axes[i]:
            axis.axis('off')
    figure.suptitle(f'{image_id} — Comparaison des masques fruit/fond\n'
                     'Fond : groupe majoritaire sur le contour de 2 % — référence approximative', fontsize=14)
    figure_path = root / 'results/figures' / f'{image_id}_comparaison_masques.png'
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=140, bbox_inches='tight')
    plt.close(figure)
    audit = dict(image_id=image_id, image_sha256=digest(photo), annotation_sha256=digest(annotation),
                 archive_sha256=digest(archive), selection_method=BASELINE_METHOD,
                 mask_code_sha256=digest(ROOT / 'src/segmentation_metrics.py'),
                 n_configurations=12, status='exploratory_comparison',
                 note='Référence approximative acceptée visuellement. Aucune configuration choisie sur cette image ne constitue un test indépendant.')
    table_path.with_suffix('.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    return scores, table_path, figure_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image_id')
    args = parser.parse_args()
    try:
        scores, table, figure = evaluate_export(args.image_id)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f'Évaluation impossible : {error}\n')
    print(scores[['color_space', 'k', 'iou', 'dice']].to_string(index=False))
    print('Tableau :', table)
    print('Figure :', figure)


if __name__ == '__main__':
    main()
