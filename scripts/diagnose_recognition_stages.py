"""Diagnostiquer les modèles sur les vrais masques, sans ajustement ni modification des poids."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recognition import load_classifier
from object_recognition import load_object_classifier
from recognition_protocol import load_protocol, collect_partition_examples, digest, save_json
from recognition_benchmark import partition_scenes
from region_recognition import extract_features
from recognition_support import support_evidence


@threadpool_limits.wrap(limits=1)
def main():
    protocol = load_protocol()
    examples = collect_partition_examples(ROOT, protocol)
    models = [('historique', ROOT / 'models/fruit_classifier.joblib', load_classifier),
              ('equilibre', ROOT / 'models/fruit_balanced.joblib', load_classifier),
              ('objets_selection', ROOT / 'models/fruit_objects.joblib', load_object_classifier),
              ('objets_refit', ROOT / 'models/fruit_objects_refit.joblib', load_object_classifier)]
    rows, hashes = [], {}
    for name, path, loader in models:
        if not path.exists():
            continue
        bundle = loader(path)
        hashes[name] = digest(path)
        for split in ('validation', 'test'):
            scenes = partition_scenes(ROOT, protocol, examples, split)
            for scene in scenes:
                for index, ref in enumerate(scene['references']):
                    vector = extract_features(scene['rgb'], ref['mask'])[None, :]
                    estimator = bundle['estimator']
                    probabilities = estimator.predict_proba(vector)[0]
                    label = str(estimator.classes_[probabilities.argmax()])
                    direct = str(estimator.predict(vector)[0])
                    if 'objectness_estimator' in bundle:
                        rejector = bundle['objectness_estimator']
                        quality = float(rejector.predict_proba(vector[:, bundle['objectness_columns']])[0,
                                        list(rejector.classes_).index(1)])
                        retained = quality >= bundle['object_threshold']
                    else:
                        rejector = bundle['background_estimator']
                        quality = float(rejector.predict_proba(vector[:, :615])[0, list(rejector.classes_).index(1)])
                        retained = quality >= bundle['background_threshold']
                    evidence = support_evidence(estimator, vector, [label])[0] if name == 'equilibre' else None
                    rows.append(dict(model=name, split=split, domain=scene['domain'], image_id=scene['image_id'],
                        object_id=index + 1, expected=ref['label'], probability_label=label, direct_label=direct,
                        class_correct=label == ref['label'], direct_correct=direct == ref['label'],
                        probability_disagreement=label != direct, class_score=float(probabilities.max()),
                        reference_objectness=quality, region_retained=bool(retained),
                        supported=None if evidence is None else evidence['supported'],
                        correct_and_retained=label == ref['label'] and retained and (evidence is None or evidence['supported'])))
    output = ROOT / 'results/recognition/recommendations'
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'oracle_objects.csv', index=False)
    summary = frame.groupby(['model', 'split', 'domain', 'expected']).agg(
        n_objects=('object_id', 'size'), classification_accuracy=('class_correct', 'mean'),
        direct_accuracy=('direct_correct', 'mean'), region_retention=('region_retained', 'mean'),
        correct_and_retained=('correct_and_retained', 'mean'), disagreement=('probability_disagreement', 'mean')).reset_index()
    summary.to_csv(output / 'oracle_summary.csv', index=False)
    save_json(output / 'oracle_audit.json', dict(model_sha256=hashes,
        protocol_sha256=digest(ROOT / 'data/recognition_benchmark/protocol.json'),
        used_for_fitting=False, evaluation_scope='Diagnostic avec les références, pas une performance de localisation.',
        test_is_development_diagnostic=True))
    print(summary[summary.domain == 'real_complete'].to_string(index=False))


if __name__ == '__main__':
    main()
