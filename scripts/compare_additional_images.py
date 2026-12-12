"""Comparer les nouvelles photos par lot, sans modifier le protocole initial."""

import hashlib
import io
import json
import os
from pathlib import Path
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
from segmentation import reconstruct_rgb
from segmentation_io import load_srgb_photo
from web_inference import SPACES, analyse_image
from evaluate_web_export import evaluate_export


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_archive(path, photo):
    original, rgb = load_srgb_photo(photo)
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read('parametres_et_mesures.json'))
        if meta.get('image') != photo.name or meta.get('original_size') != list(original.size):
            raise ValueError(f'Archive non alignée sur la photo : {path}')
        prepared = np.asarray(Image.open(io.BytesIO(archive.read('image_preparee.png'))).convert('RGB'))
        if not np.array_equal(prepared, np.rint(rgb * 255).astype(np.uint8)):
            raise ValueError(f'Pixels de l’archive différents de la photo préparée : {path}')
        params = meta.get('parameters', {})
        if (params.get('seed'), params.get('n_init'), params.get('max_iter'),
                params.get('init'), params.get('algorithm')) != (42, 10, 300, 'k-means++', 'lloyd'):
            raise ValueError('Paramètres d’archive incompatibles avec la comparaison.')
        metrics = pd.DataFrame(meta['metrics'])
        expected = {(space, k, 42) for space in SPACES for k in (3, 4, 5, 6)}
        if len(metrics) != 12 or set(zip(metrics.color_space, metrics.k, metrics.seed)) != expected:
            raise ValueError('Douze configurations distinctes sont nécessaires.')
        for row in metrics.itertuples():
            labels = np.load(io.BytesIO(archive.read(f'{row.color_space}_k{row.k}_seed42_labels.npy')), allow_pickle=False)
            if (labels.shape != rgb.shape[:2] or not np.issubdtype(labels.dtype, np.integer)
                    or labels.min() < 0 or labels.max() >= row.k):
                raise ValueError('Carte de groupes invalide.')
            reconstruction, _ = reconstruct_rgb(rgb, labels.ravel(), row.k)
            if not np.isclose(np.mean((rgb - reconstruction) ** 2), row.mse_rgb, rtol=1e-5, atol=1e-8):
                raise ValueError('Les cartes et les mesures de reconstruction ne correspondent pas.')
    return metrics


def make_comparison(archive_path, figure_path, image_id):
    with zipfile.ZipFile(archive_path) as archive:
        fig, axes = plt.subplots(4, 3, figsize=(10, 12), layout='constrained')
        for i, k in enumerate((3, 4, 5, 6)):
            for j, space in enumerate(SPACES):
                rgb = np.asarray(Image.open(io.BytesIO(archive.read(f'{space}_k{k}_seed42_couleurs.png'))))
                axes[i, j].imshow(rgb, interpolation='nearest')
                axes[i, j].set_title(f'{space.replace("_", " ")} — K = {k}')
                axes[i, j].axis('off')
        fig.suptitle(f'{image_id} — Comparaison des espaces couleur et de K\nGraine 42 — couleurs RGB moyennes des groupes')
        fig.savefig(figure_path, dpi=120, bbox_inches='tight')
        plt.close(fig)


def make_summary_figure(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for space in SPACES:
        part = summary[summary.color_space == space].sort_values('k')
        axes[0].plot(part.k, part.mse_rgb_mean, marker='o', label=space.replace('_', ' '))
        axes[1].plot(part.k, part.silhouette_mean, marker='o', label=space.replace('_', ' '))
    axes[0].set_title('Fidélité des couleurs reconstruites')
    axes[0].set_ylabel('MSE RGB moyenne')
    axes[1].set_title('Séparation des groupes dans chaque espace')
    axes[1].set_ylabel('Silhouette moyenne')
    for axis in axes:
        axis.set_xticks([3, 4, 5, 6])
        axis.set_xlabel('Nombre de groupes K')
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle('24 nouvelles photos — comparaison descriptive à graine fixée')
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run(root=ROOT):
    root = Path(root)
    data = root / 'data/evaluation_external'
    output = root / 'results/additional_comparison'
    (output / 'figures').mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(data / 'candidates.csv')
    if candidates.image_id.duplicated().any():
        raise ValueError('Identifiants d’images dupliqués.')
    protected = [root / 'data/metadata.csv', root / 'results/robustness/frozen_protocol.json',
                 root / 'results/tables/final_overlap_scores.csv', data / 'manifest.csv']
    protected_hashes = {str(p.relative_to(root)): sha(p) for p in protected if p.exists()}
    reviews = json.loads((data / 'annotation_reviews.json').read_text())
    status = dict(status='running', n_images=len(candidates), n_completed=0,
                  purpose='comparaison_exploratoire', seed=42, ks=[3, 4, 5, 6], color_spaces=list(SPACES),
                  protected_sha256=protected_hashes, independent_evaluation=False,
                  code_sha256={name: sha(ROOT / 'src' / name) for name in
                               ('web_inference.py', 'segmentation.py', 'color_spaces.py', 'segmentation_io.py')},
                  images=[], approved_mask_ids=[], pending_mask_ids=[])
    write_json(output / 'protocol.json', status)
    all_metrics = []
    for number, candidate in enumerate(candidates.itertuples(), 1):
        image_id = candidate.image_id
        photo = data / candidate.filename
        if sha(photo) != candidate.sha256:
            raise ValueError(f'Image modifiée depuis son téléchargement : {image_id}')
        archive = root / 'results/labels' / f'{image_id}_segmentations.zip'
        table = root / 'results/tables' / f'{image_id}_comparaison.csv'
        cached = archive.exists()
        if not cached:
            payload = analyse_image(photo.read_bytes(), photo.name)
            archive.parent.mkdir(parents=True, exist_ok=True)
            temporary = archive.with_suffix('.zip.tmp')
            temporary.write_bytes(payload['archive'])
            temporary.replace(archive)
        metrics = validate_archive(archive, photo)
        if table.exists():
            old = pd.read_csv(table).sort_values(['color_space', 'k']).reset_index(drop=True)
            new = metrics.sort_values(['color_space', 'k']).reset_index(drop=True)
            if (len(old) != len(new) or not old[['color_space', 'k', 'seed']].equals(new[['color_space', 'k', 'seed']])
                    or not np.allclose(old.mse_rgb, new.mse_rgb, rtol=1e-5, atol=1e-8)):
                raise ValueError(f'Le CSV existant ne correspond pas à l’archive : {image_id}')
        else:
            metrics.to_csv(table, index=False)
        metrics.insert(0, 'image_id', image_id)
        metrics['target_group'] = candidate.fruit_types
        all_metrics.append(metrics)
        combined = pd.concat(all_metrics, ignore_index=True)
        combined.to_csv(output / 'all_metrics.csv', index=False)
        figure_path = output / 'figures' / f'{image_id}_comparaison.png'
        if not figure_path.exists():
            make_comparison(archive, figure_path, image_id)
        status['images'].append(dict(image_id=image_id, image_sha256=sha(photo), archive_sha256=sha(archive),
                                     archive_origin='existing_export' if cached else 'batch_computed'))
        status['n_completed'] = number
        write_json(output / 'protocol.json', status)
        print(f'[{number}/{len(candidates)}] {image_id} : 12 configurations vérifiées' +
              (' (archive réutilisée)' if cached else ''), flush=True)
    summary = combined.groupby(['color_space', 'k']).agg(
        n_images=('image_id', 'nunique'), mse_rgb_mean=('mse_rgb', 'mean'),
        mse_rgb_std=('mse_rgb', 'std'), silhouette_mean=('silhouette', 'mean'),
        inertia_per_pixel_mean=('inertia_per_pixel', 'mean')).reset_index()
    summary.to_csv(output / 'internal_summary.csv', index=False)
    make_summary_figure(summary, output / 'internal_comparison.png')
    overlaps = []
    for image_id in candidates.image_id:
        if reviews.get(image_id, {}).get('status') == 'user_accepted_proposal':
            scores, _, _ = evaluate_export(image_id, root)
            overlaps.append(scores)
            status['approved_mask_ids'].append(image_id)
        else:
            status['pending_mask_ids'].append(image_id)
    if overlaps:
        scores = pd.concat(overlaps, ignore_index=True)
        scores.to_csv(output / 'accepted_reference_scores.csv', index=False)
        scores.groupby(['color_space', 'k']).agg(n_images=('image_id', 'nunique'),
            iou_mean=('iou', 'mean'), dice_mean=('dice', 'mean')).reset_index().to_csv(
                output / 'accepted_reference_summary.csv', index=False)
    for name, fingerprint in protected_hashes.items():
        if sha(root / name) != fingerprint:
            raise RuntimeError(f'Un fichier protégé a changé : {name}')
    status.update(status='completed_exploratory_comparison', n_configurations=len(combined),
                  n_accepted_reference_images=len(overlaps),
                  note='Mesures internes sur toutes les photos ; IoU/Dice seulement sur les références acceptées. '
                       'Références approximatives, sous-ensemble non représentatif, indépendance non certifiée. '
                       'Aucun nouveau choix ne remplace la configuration figée.')
    write_json(output / 'protocol.json', status)
    print('Terminé :', len(combined), 'configurations ;', len(overlaps), 'références acceptées.', flush=True)
    return output


if __name__ == '__main__':
    print(run())
