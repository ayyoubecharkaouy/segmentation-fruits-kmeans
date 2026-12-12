"""Étudier les graines K-means et les règles de fond sur les références locales."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from annotation_io import read_polygon_mask
from color_spaces import prepare_color_features
from segmentation import segment_kmeans, reconstruct_rgb
from segmentation_metrics import METHODS, RULE_PARAMETERS, pixel_diagnostics, predict_foreground
from segmentation_io import load_srgb_photo, pixel_fingerprint


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 7, 21, 42)
SPACES = ('RGB', 'HSV_circulaire', 'Lab')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def reference_for(root, image_id, image_size):
    root = Path(root)
    original = root / 'data/masks' / f'{image_id}.json'
    review_path = root / 'data/segmentation_annotations/review.json'
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    entry = reviews.get(image_id, {})
    path, eligible, scope = original, True, 'reference_disponible'
    if image_id == 'img051':
        eligible, scope = False, 'reference_initiale_partielle_pommes'
    if entry.get('status') == 'approved_complete':
        path = root / 'data/segmentation_annotations' / f'{image_id}.json'
        if digest(path) != entry.get('annotation_sha256'):
            raise ValueError(f'Annotation modifiée depuis son approbation : {image_id}')
        eligible, scope = True, 'reference_complete_approuvee'
    mask = read_polygon_mask(path, expected_size=image_size)
    return mask, dict(annotation_path=path.relative_to(root).as_posix(),
                      annotation_sha256=digest(path), eligible_for_selection=eligible,
                      reference_scope=scope)


def _context(root, image_path, space, k, seed):
    return dict(image_sha256=digest(image_path), color_space=space, k=k, seed=seed,
                feature_code_sha256=digest(Path(__file__).with_name('color_spaces.py')),
                kmeans_code_sha256=digest(Path(__file__).with_name('segmentation.py')),
                sklearn_version=version('scikit-learn'), n_init=10, max_iter=300,
                init='k-means++', algorithm='lloyd')


def partition(root, image_id, rgb, features, space, k, seed, baseline):
    """Réutiliser les cartes compatibles ; conserver les résultats initiaux intacts."""
    root = Path(root)
    image_path = root / 'data/processed' / f'{image_id}.png'
    context = _context(root, image_path, space, k, seed)
    cache = root / 'results/labels/robustness' / f'{image_id}_{space}_k{k}_seed{seed}.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(str(saved['context'])) == context:
                labels = saved['labels']
                stats = json.loads(str(saved['stats']))
                if labels.shape != rgb.shape[:2] or labels.min() < 0 or labels.max() >= k:
                    raise ValueError(f'Carte mise en cache invalide : {cache}')
                return labels, stats, 'cache'
    legacy = root / 'results/labels' / f'{image_id}_{space}_k{k}_seed{seed}_labels.npy'
    key = (image_id, space, k, seed)
    if seed == 42 and legacy.exists() and key in baseline:
        labels = np.load(legacy, allow_pickle=False)
        if labels.shape == rgb.shape[:2] and labels.min() >= 0 and labels.max() < k:
            reconstruction, _ = reconstruct_rgb(rgb, labels.ravel(), k)
            mse = float(np.mean((rgb - reconstruction)**2))
            row = baseline[key]
            if np.isclose(mse, row['mse_rgb'], rtol=2e-5, atol=1e-8):
                stats = dict(mse_rgb=mse, inertia_per_pixel=float(row['inertia_per_pixel']),
                             n_iter=int(row['n_iter']), fit_seconds=None)
                return labels, stats, 'legacy_seed42'
    start = time.perf_counter()
    model, flat = segment_kmeans(features, k, seed=seed)
    elapsed = time.perf_counter() - start
    labels = flat.reshape(rgb.shape[:2]).astype(np.uint8)
    reconstruction, _ = reconstruct_rgb(rgb, flat, k)
    stats = dict(mse_rgb=float(np.mean((rgb - reconstruction)**2)),
                 inertia_per_pixel=float(model.inertia_ / len(flat)),
                 n_iter=int(model.n_iter_), fit_seconds=elapsed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, labels=labels, context=np.array(json.dumps(context, sort_keys=True)),
                        stats=np.array(json.dumps(stats, allow_nan=False)))
    return labels, stats, 'computed'


def summarize_runs(scores):
    eligible = scores[(scores['split'] == 'mise_au_point') & scores['eligible_for_selection']]
    if eligible.empty:
        raise ValueError('Aucune référence de mise au point utilisable pour la sélection.')
    keys = ['image_id', 'color_space', 'k', 'method']
    by_image = eligible.groupby(keys).agg(
        iou_mean=('iou', 'mean'), iou_seed_std=('iou', 'std'),
        iou_worst_seed=('iou', 'min'), dice_mean=('dice', 'mean'),
        fruit_recall=('fruit_recall', 'mean'),
        background_false_positive_rate=('background_false_positive_rate', 'mean'),
        n_seeds=('seed', 'nunique')).reset_index()
    summary = by_image.groupby(['color_space', 'k', 'method']).agg(
        iou_mean=('iou_mean', 'mean'), iou_seed_std_mean=('iou_seed_std', 'mean'),
        iou_worst_seed_mean=('iou_worst_seed', 'mean'), dice_mean=('dice_mean', 'mean'),
        fruit_recall=('fruit_recall', 'mean'),
        background_false_positive_rate=('background_false_positive_rate', 'mean'),
        n_images=('image_id', 'nunique'), n_seeds=('n_seeds', 'min')).reset_index()
    summary['method_priority'] = summary['method'].map({name: i for i, name in enumerate(METHODS)})
    summary = summary.sort_values(['iou_mean', 'method_priority', 'k', 'color_space'],
                                  ascending=[False, True, True, True], kind='stable').reset_index(drop=True)
    return by_image, summary.drop(columns='method_priority')


def known_images(root, metadata):
    """Figer les photos exposées au développement ; ne pas scanner le futur jeu externe."""
    paths = set()
    for folder in ('data/raw', 'data/processed', 'data/test', 'data/history'):
        paths.update(p for p in (root / folder).rglob('*')
                     if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'))
    pixels = set()
    for folder in ('data/processed', 'data/test'):
        for path in sorted((root / folder).glob('*')):
            if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'):
                _, rgb = load_srgb_photo(path)
                pixels.add(pixel_fingerprint(rgb))
    return dict(file_sha256=sorted({digest(p) for p in paths}), pixel_sha256=sorted(pixels),
                image_ids=sorted(set(metadata.index) | {f'external_{p.stem}' for p in (root / 'data/test').glob('*.png')}),
                scene_ids=sorted(set(metadata.scene_id) | {f'external_{p.stem}' for p in (root / 'data/test').glob('*.png')}))


@threadpool_limits.wrap(limits=1)
def run_study(root=ROOT, seeds=SEEDS, spaces=SPACES, ks=(3, 4, 5, 6)):
    root = Path(root).resolve()
    seeds, spaces, ks = tuple(seeds), tuple(spaces), tuple(ks)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or 42 not in seeds or any(not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Au moins deux graines distinctes, incluant 42, sont nécessaires.')
    if not spaces or not set(spaces) <= set(SPACES) or not ks or not set(ks) <= {3, 4, 5, 6}:
        raise ValueError('Espaces ou valeurs de K invalides.')
    metadata = pd.read_csv(root / 'data/metadata.csv').set_index('image_id')
    ids = [line.strip() for line in (root / 'data/annotation_selection.txt').read_text().splitlines() if line.strip()]
    if len(set(ids)) != len(ids) or not set(ids) <= set(metadata.index):
        raise ValueError('Identifiants annotés dupliqués ou inconnus.')
    if (metadata.groupby('scene_id')['split'].nunique() > 1).any():
        raise ValueError('Une scène traverse les partitions de segmentation.')
    baseline_path = root / 'results/tables/global_results.csv'
    old = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    baseline = {(r['image_id'], r['color_space'], r['k'], r['seed']): r for r in old.to_dict('records')}
    out = root / 'results/robustness'
    out.mkdir(parents=True, exist_ok=True)
    fingerprints = {str(p.relative_to(root)): digest(p) for p in
                    (root / 'data/metadata.csv', root / 'results/tables/final_overlap_scores.csv') if p.exists()}
    protocol = dict(status='running', seeds=list(seeds), color_spaces=list(spaces), ks=list(ks),
                    methods=list(METHODS), rule_parameters=RULE_PARAMETERS,
                    annotation_ids=ids, tuning_only_selection=True,
                    stability_status='retrospective_analysis',
                    independent_evaluation_status='awaiting_new_annotated_images',
                    protected_file_sha256=fingerprints,
                    versions={name: version(name) for name in ('numpy', 'scikit-learn', 'scikit-image', 'Pillow')})
    write_json(out / 'study_protocol.json', protocol)
    cluster_rows, mask_rows, references = [], [], {}
    tuning_ids = [i for i in ids if metadata.loc[i, 'split'] == 'mise_au_point']
    if not tuning_ids:
        raise ValueError('Aucune image annotée de mise au point.')
    for number, image_id in enumerate(tuning_ids, 1):
        row = metadata.loc[image_id]
        with Image.open(root / 'data/processed' / f'{image_id}.png') as image:
            rgb = np.asarray(image.convert('RGB'), np.float32) / 255.0
        reference, audit = reference_for(root, image_id, (rgb.shape[1], rgb.shape[0]))
        references[image_id] = audit
        features = dict(zip(SPACES, prepare_color_features(rgb)))
        for space in spaces:
            for k in ks:
                anchor, anchor_stats, anchor_source = partition(root, image_id, rgb, features[space], space, k, 42, baseline)
                for seed in seeds:
                    labels, stats, source = (anchor, anchor_stats, anchor_source) if seed == 42 else partition(
                        root, image_id, rgb, features[space], space, k, seed, baseline)
                    ari = float(adjusted_rand_score(anchor.ravel(), labels.ravel()))
                    common = dict(image_id=image_id, split='mise_au_point', background=row.get('background', 'non_renseigne'),
                                  scene_id=row.scene_id, color_space=space, k=k, seed=seed,
                                  eligible_for_selection=audit['eligible_for_selection'], reference_scope=audit['reference_scope'])
                    cluster_rows.append({**common, **stats, 'ari_vs_seed42': ari, 'partition_source': source})
                    for method in METHODS:
                        predicted, details = predict_foreground(labels, rgb, method)
                        mask_rows.append({**common, **pixel_diagnostics(reference, predicted),
                                          'method': method, 'applied_method': details['applied_method'],
                                          'background_clusters': '|'.join(map(str, details['background_clusters']))})
        pd.DataFrame(cluster_rows).to_csv(out / 'cluster_runs.csv', index=False)
        pd.DataFrame(mask_rows).to_csv(out / 'mask_scores.csv', index=False)
        print(f'[{number}/{len(tuning_ids)}] {image_id} : {len(spaces) * len(ks) * len(seeds)} partitions analysées', flush=True)
    scores = pd.DataFrame(mask_rows)
    by_image, summary = summarize_runs(scores)
    by_image.to_csv(out / 'tuning_by_image.csv', index=False)
    summary.to_csv(out / 'tuning_summary.csv', index=False)
    clusters = pd.DataFrame(cluster_rows)
    stability = clusters[clusters.seed != 42].groupby(['color_space', 'k']).agg(
        ari_mean=('ari_vs_seed42', 'mean'), ari_min=('ari_vs_seed42', 'min'),
        n_images=('image_id', 'nunique'), n_comparisons=('ari_vs_seed42', 'count')).reset_index()
    stability.to_csv(out / 'cluster_stability.csv', index=False)
    winner = summary.iloc[0]
    frozen = dict(status='frozen_from_tuning_only', color_space=winner.color_space, k=int(winner.k),
                  method=winner.method, seed=42, n_init=10, max_iter=300,
                  init='k-means++', algorithm='lloyd', rule_parameters=RULE_PARAMETERS,
                  tuning_seeds=list(seeds), tuning_iou_mean=float(winner.iou_mean),
                  n_tuning_images=int(winner.n_images), tuning_reference_audit=references,
                  independent_evaluation_status='awaiting_new_annotated_images',
                  image_metadata_sha256=digest(root / 'data/metadata.csv'))
    frozen.update(seen_images=known_images(root, metadata),
                  feature_code_sha256=digest(Path(__file__).with_name('color_spaces.py')),
                  kmeans_code_sha256=digest(Path(__file__).with_name('segmentation.py')),
                  mask_code_sha256=digest(Path(__file__).with_name('segmentation_metrics.py')))
    # Le choix est écrit avant l'ouverture des références d'évaluation.
    write_json(out / 'frozen_protocol.json', frozen)
    print('Configuration figée :', frozen['color_space'], 'K =', frozen['k'], frozen['method'], flush=True)
    final_rows = []
    for image_id in ids:
        if metadata.loc[image_id, 'split'] != 'evaluation':
            continue
        with Image.open(root / 'data/processed' / f'{image_id}.png') as image:
            rgb = np.asarray(image.convert('RGB'), np.float32) / 255.0
        reference, audit = reference_for(root, image_id, (rgb.shape[1], rgb.shape[0]))
        feat = dict(zip(SPACES, prepare_color_features(rgb)))[frozen['color_space']]
        for seed in seeds:
            labels, _, _ = partition(root, image_id, rgb, feat, frozen['color_space'], frozen['k'], seed, baseline)
            prediction, _ = predict_foreground(labels, rgb, frozen['method'])
            final_rows.append(dict(image_id=image_id, split='evaluation', seed=seed,
                                   color_space=frozen['color_space'], k=frozen['k'], method=frozen['method'],
                                   **pixel_diagnostics(reference, prediction)))
    final = pd.DataFrame(final_rows)
    final.to_csv(out / 'retrospective_evaluation.csv', index=False)
    if len(final):
        final_by_image = final.groupby('image_id').agg(iou_mean=('iou', 'mean'), iou_seed_std=('iou', 'std'),
                                                     dice_mean=('dice', 'mean'), n_seeds=('seed', 'nunique')).reset_index()
        final_by_image.to_csv(out / 'retrospective_by_image.csv', index=False)
    for rel, fingerprint in fingerprints.items():
        if digest(root / rel) != fingerprint:
            raise RuntimeError(f'Un fichier de l’étude initiale a été modifié : {rel}')
    protocol.update(status='completed', n_cluster_runs=len(clusters), n_mask_assessments=len(scores),
                    n_selection_images=int(winner.n_images), reference_audit=references,
                    retrospective_reference_images=len(final.image_id.unique()) if len(final) else 0,
                    selected_configuration={name: frozen[name] for name in ('color_space', 'k', 'method', 'seed')})
    write_json(out / 'study_protocol.json', protocol)
    return frozen, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    frozen, summary = run_study(args.root, seeds=args.seeds)
    print(summary.head(6).to_string(index=False))
    print('Résultats :', args.root / 'results/robustness')


if __name__ == '__main__':
    main()
