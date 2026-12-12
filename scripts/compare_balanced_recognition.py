"""Sélection d'un classifieur équilibré sur la validation, avec régions figées."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from balanced_recognition import make_balanced_classifier, MODEL, SOURCE_SHA256
from recognition import load_classifier
from region_recognition import extract_features, _fit_classifier
from recognition_protocol import load_protocol, collect_partition_examples, digest, save_json
from recognition_benchmark import partition_scenes, evaluate_config, export_evaluation, source_hash


@threadpool_limits.wrap(limits=1)
def main():
    parent_folder = ROOT / 'results/recognition/generalization'
    output = ROOT / 'results/recognition/balanced_cues'
    output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((parent_folder / 'selection.json').read_text())
    parent_path = ROOT / 'models/fruit_generalization.joblib'
    if source_hash() != selected['source_sha256'] or digest(parent_path) != selected['model_sha256']:
        raise ValueError('Les régions ou le modèle parent ont changé depuis leur évaluation.')
    protocol = load_protocol()
    if digest(ROOT / 'data/recognition_benchmark/protocol.json') != selected['protocol_sha256']:
        raise ValueError('Les partitions du parent ont changé.')
    parent = load_classifier(parent_path)
    examples = collect_partition_examples(ROOT, protocol)
    training = partition_scenes(ROOT, protocol, examples, 'train')
    validation = partition_scenes(ROOT, protocol, examples, 'validation')
    vectors, rows = [], []
    for rgb, mask, record in examples['train']:
        vectors.append(extract_features(rgb, mask))
        rows.append(record)
    for scene in training:
        for reference in scene['references']:
            if reference['mask'].sum() >= max(30, reference.get('rendered_area', 30) * 0.65):
                vectors.append(extract_features(scene['rgb'], reference['mask']))
                rows.append(dict(image_id=scene['image_id'], scene_id='|'.join(scene['parent_scenes']),
                                 split='train', class_name=reference['label']))
    x, records = np.stack(vectors), pd.DataFrame(rows)
    if not (records.split == 'train').all():
        raise ValueError('Un exemple extérieur à train a été sélectionné.')
    records.to_csv(output / 'classification_training_ledger.csv', index=False)
    config = {**selected['config'], 'name': 'parent_reference'}
    baseline = evaluate_config(parent, validation, config, parent_folder)
    comparisons = [dict(name='parent_reference', score=baseline['selection_score'], fp=baseline['false_positives'],
                        **baseline['domain_macro_f1'])]
    winner = None
    for c in (0.3, 1.0):
        for name, weights in (('balanced', (1/3, 1/3, 1/3)), ('shape', (0.5, 0.3, 0.2)), ('shape_colour', (0.7, 0.3, 0.0))):
            label = f'{name}_c{c}'
            estimator = _fit_classifier(make_balanced_classifier(c, weights), x, records.class_name.to_numpy(), records)
            bundle = {**parent, 'estimator': estimator, 'classifier': label, 'cue_weights': weights,
                      'balanced_source_sha256': SOURCE_SHA256, 'parent_model_sha256': selected['model_sha256'],
                      'classification_training_regions': len(records)}
            case = {**selected['config'], 'name': label, 'classifier': label,
                    'c': c, 'cue_weights': list(weights)}
            evaluation = evaluate_config(bundle, validation, case, parent_folder)
            export_evaluation(evaluation, output / 'validation' / label)
            comparisons.append(dict(name=label, c=c, weights=str(weights), score=evaluation['selection_score'],
                                    fp=evaluation['false_positives'], **evaluation['domain_macro_f1']))
            print(label, evaluation['selection_score'], evaluation['false_positives'], flush=True)
            key = (evaluation['selection_score'], -evaluation['false_positives'])
            if winner is None or key > winner[0]:
                winner = key, bundle, evaluation
    pd.DataFrame(comparisons).to_csv(output / 'validation_comparison.csv', index=False)
    _, bundle, evaluation = winner
    joblib.dump(bundle, MODEL, compress=3)
    save_json(output / 'selection.json', dict(selection_split='validation', config=evaluation['config'],
        model_sha256=digest(MODEL), parent_model_sha256=selected['model_sha256'],
        protocol_sha256=selected['protocol_sha256'], parent_source_sha256=source_hash(),
        balanced_source_sha256=SOURCE_SHA256, validation_score=evaluation['selection_score'],
        parent_validation_score=baseline['selection_score'],
        improves_validation=evaluation['selection_score'] > baseline['selection_score'],
        real_world_generalization_proven=False))
    print('Candidat figé :', MODEL)


if __name__ == '__main__':
    main()
