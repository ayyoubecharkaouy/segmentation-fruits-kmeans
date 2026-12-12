"""Séparer les erreurs de classe et de rejet à partir des références du test.

Cette analyse utilise la vérité terrain uniquement pour le diagnostic, jamais
pour produire les prédictions affichées sur une photo importée.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recognition import load_classifier
from recognition_protocol import load_protocol, collect_partition_examples, digest
from recognition_benchmark import partition_scenes, source_hash
from region_recognition import extract_features


@threadpool_limits.wrap(limits=1)
def main():
    folder = ROOT / 'results/recognition/generalization'
    selected = json.loads((folder / 'selection.json').read_text())
    model = ROOT / 'models/fruit_generalization.joblib'
    if digest(model) != selected['model_sha256'] or source_hash() != selected['source_sha256']:
        raise ValueError('Le modèle ou le code a changé depuis le gel.')
    protocol = load_protocol()
    if digest(ROOT / 'data/recognition_benchmark/protocol.json') != selected['protocol_sha256']:
        raise ValueError('Les partitions ont changé.')
    bundle = load_classifier(model)
    examples = collect_partition_examples(ROOT, protocol)
    rows = []
    for scene in partition_scenes(ROOT, protocol, examples, 'test'):
        for index, ref in enumerate(scene['references']):
            vector = extract_features(scene['rgb'], ref['mask'])[None, :]
            scores = bundle['estimator'].predict_proba(vector)[0]
            best = int(scores.argmax())
            label = str(bundle['estimator'].classes_[best])
            rejector = bundle['objectness_estimator']
            score = float(rejector.predict_proba(vector[:, bundle['objectness_columns']])[0, list(rejector.classes_).index(1)])
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], object_id=index,
                             expected_class=ref['label'], oracle_class_prediction=label,
                             oracle_class_correct=label == ref['label'], class_score=float(scores[best]),
                             full_reference_objectness=score, full_reference_retained=score >= bundle['object_threshold'],
                             below_proposal_minimum=ref['mask'].sum() < max(30, int(0.003 * ref['mask'].size))))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / 'test/oracle_object_diagnostics.csv', index=False)
    summary = frame.groupby(['domain', 'expected_class']).agg(
        reference_objects=('object_id', 'count'),
        class_accuracy_with_reference_mask=('oracle_class_correct', 'mean'),
        full_reference_retention=('full_reference_retained', 'mean'),
        below_proposal_minimum=('below_proposal_minimum', 'sum')).reset_index()
    summary.to_csv(folder / 'test/error_cause_summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
