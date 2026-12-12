"""Segmenter une photo avec la configuration K-means figée sur la mise au point."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from color_spaces import prepare_color_features
from evaluate_external_segmentation import validate_protocol
from robustness_study import ROOT, SPACES, digest
from segmentation import segment_kmeans, reconstruct_rgb
from segmentation_io import load_srgb_photo
from segmentation_metrics import predict_foreground


@threadpool_limits.wrap(limits=1)
def segment_photo(image_path, protocol_path=None, output_dir=None):
    protocol_path = Path(protocol_path) if protocol_path else ROOT / 'results/robustness/frozen_protocol.json'
    protocol = validate_protocol(protocol_path)
    original, rgb = load_srgb_photo(image_path)
    features = dict(zip(SPACES, prepare_color_features(rgb)))[protocol['color_space']]
    _, flat = segment_kmeans(features, protocol['k'], seed=protocol['seed'])
    labels = flat.reshape(rgb.shape[:2])
    reconstructed, means = reconstruct_rgb(rgb, flat, protocol['k'])
    foreground, details = predict_foreground(labels, rgb, protocol['method'])
    output_dir = Path(output_dir) if output_dir else ROOT / 'results/segmentation_predictions'
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    Image.fromarray(foreground.astype(np.uint8) * 255).save(output_dir / f'{stem}_mask.png')
    Image.fromarray(np.rint(reconstructed * 255).astype(np.uint8)).save(output_dir / f'{stem}_quantized.png')
    np.savez_compressed(output_dir / f'{stem}_labels.npz', labels=labels.astype(np.uint8))
    counts = np.bincount(flat, minlength=protocol['k'])
    result = dict(image=str(Path(image_path)), original_size=list(original.size),
                  processing_size=[rgb.shape[1], rgb.shape[0]], mask_space='prepared_image',
                  color_space=protocol['color_space'], k=protocol['k'], seed=protocol['seed'],
                  method=protocol['method'], protocol_sha256=digest(protocol_path),
                  groups=[dict(group_id=i, n_pixels=int(counts[i]), rgb_mean=means[i].tolist(),
                               background_candidate=i in details['background_clusters'],
                               foreground_pixels=int(np.count_nonzero((labels == i) & foreground)),
                               background_pixels=int(np.count_nonzero((labels == i) & ~foreground))) for i in range(protocol['k'])],
                  **details)
    json_path = output_dir / f'{stem}_segmentation.json'
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'mini-projet-matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for axis, image, title in zip(axes, (rgb, reconstructed, foreground),
                                  ('Photo sRGB préparée', 'Couleurs regroupées', 'Masque des produits')):
        axis.imshow(image, cmap='gray' if image.ndim == 2 else None, vmin=0, vmax=1, interpolation='nearest')
        axis.set_title(title)
        axis.axis('off')
    fig.suptitle(f"K-means — {protocol['color_space']} — K = {protocol['k']} — graine {protocol['seed']}")
    fig.tight_layout()
    figure_path = output_dir / f'{stem}_segmentation.png'
    fig.savefig(figure_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return result, figure_path, json_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    try:
        result, figure, data = segment_photo(args.image, args.protocol, args.output_dir)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Segmentation impossible : {error}\n')
    print(f"Configuration : {result['color_space']}, K = {result['k']}, règle = {result['method']}")
    print('Figure :', figure)
    print('Données :', data)


if __name__ == '__main__':
    main()
