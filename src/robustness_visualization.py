"""Figures de stabilité et de sélection du fond pour l'étude K-means."""

import os
from pathlib import Path
import tempfile
import json

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mini-projet-matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from robustness_study import ROOT, SPACES, reference_for
from segmentation_metrics import BASELINE_METHOD, predict_foreground, compute_overlap_scores


def create_stability_figure(root=ROOT):
    root = Path(root)
    folder = root / 'results/robustness'
    protocol = json.loads((folder / 'frozen_protocol.json').read_text())
    clusters = pd.read_csv(folder / 'cluster_stability.csv')
    masks = pd.read_csv(folder / 'tuning_summary.csv')
    masks = masks[masks.method == protocol['method']]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout='constrained')
    for axis, data, column, title, cmap in (
        (axes[0], clusters, 'ari_mean', 'Stabilité des groupes : ARI moyen', 'viridis'),
        (axes[1], masks, 'iou_seed_std_mean', 'Variation du masque : écart-type IoU', 'magma')):
        table = data.pivot(index='color_space', columns='k', values=column).reindex(SPACES)
        values = table.to_numpy()
        vmax = 1.0 if column == 'ari_mean' else max(0.01, float(values.max()))
        chart = axis.imshow(values, vmin=0, vmax=vmax, cmap=cmap, aspect='auto')
        for i in range(len(table)):
            for j in range(len(table.columns)):
                ink = 'white' if values[i, j] < vmax * 0.55 else 'black'
                axis.text(j, i, f'{values[i,j]:.4f}', ha='center', va='center', color=ink, fontsize=10)
        axis.set_xticks(range(len(table.columns)), table.columns)
        axis.set_yticks(range(len(table.index)), [s.replace('_', ' ') for s in table.index])
        axis.set_xlabel('Nombre de groupes K')
        axis.set_title(title, fontsize=11)
        fig.colorbar(chart, ax=axis, shrink=0.8)
    fig.suptitle('Stabilité K-means sur plusieurs graines — images de mise au point', fontsize=13)
    path = folder / 'stability.png'
    fig.savefig(path, dpi=190, bbox_inches='tight')
    plt.close(fig)
    return path


def create_background_figure(image_id='img055', root=ROOT):
    root = Path(root)
    with Image.open(root / 'data/processed' / f'{image_id}.png') as image:
        rgb = np.asarray(image.convert('RGB'), np.float32) / 255
    reference, _ = reference_for(root, image_id, (rgb.shape[1], rgb.shape[0]))
    labels = np.load(root / 'results/labels' / f'{image_id}_Lab_k3_seed42_labels.npy', allow_pickle=False)
    baseline, _ = predict_foreground(labels, rgb, BASELINE_METHOD)
    variant, _ = predict_foreground(labels, rgb, 'neutral_multibg_connected')
    before, _ = compute_overlap_scores(reference, baseline)
    after, _ = compute_overlap_scores(reference, variant)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for axis, image, title in zip(axes, (rgb, reference, baseline, variant),
                                  ('Photo originale', 'Référence', f'Un groupe de fond\nIoU = {before:.4f}',
                                   f'Fonds neutres connectés\nIoU = {after:.4f}')):
        axis.imshow(image, cmap='gray' if image.ndim == 2 else None, vmin=0, vmax=1, interpolation='nearest')
        axis.set_title(title, fontsize=11)
        axis.axis('off')
    fig.suptitle(f'{image_id} — mêmes groupes Lab, K = 3, graine 42 — comparaison des règles de fond', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = root / 'results/robustness' / f'{image_id}_background_comparison.png'
    fig.savefig(path, dpi=190, bbox_inches='tight')
    plt.close(fig)
    return path


if __name__ == '__main__':
    print(create_stability_figure())
    print(create_background_figure('img055'))
    print(create_background_figure('img056'))
