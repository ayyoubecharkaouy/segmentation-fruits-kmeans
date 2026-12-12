"""Mesurer le candidat figé et l'abstention, sans ajustement sur le test."""
import json
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from balanced_recognition import MODEL, SOURCE_SHA256
from recognition_support import guard_detections, SOURCE_SHA256 as GUARD_SHA256
from recognition import load_classifier, CLASSES
from recognition_protocol import load_protocol, collect_partition_examples, digest, save_json
from recognition_benchmark import (partition_scenes, cached_description, evaluate_config,
    export_evaluation, summarize_detection_rows, source_hash)
from general_recognition import detections_from_features, mask_bbox
from evaluate_recognition import match_detections


def guarded_evaluation(bundle, scenes, config, cache):
    rows, images = [], []
    for scene in scenes:
        masks, vectors = cached_description(scene, config['proposal_mode'], cache)
        raw = detections_from_features(bundle, masks, vectors, score_threshold=0.45,
                                       object_threshold=config['object_threshold'])
        indices = [d['proposal_index'] for d in raw]
        guarded = guard_detections(bundle['estimator'], vectors[indices], raw)
        accepted = [d for d in guarded if d['label'] in CLASSES]
        boxes = [mask_bbox(r['mask']) for r in scene['references']]
        labels = [r['label'] for r in scene['references']]
        for category in CLASSES:
            predictions = [d for d in accepted if d['label'] == category]
            references = [b for b, c in zip(boxes, labels) if c == category]
            tp, fp, fn = match_detections(predictions, references, category, threshold=0.5)
            rows.append(dict(image_id=scene['image_id'], domain=scene['domain'], class_name=category,
                             tp=tp, fp=fp, fn=fn, n_reference=len(references), n_predictions=len(predictions)))
        images.append(dict(image_id=scene['image_id'], domain=scene['domain'],
                           n_reference=len(boxes), raw_regions=len(raw),
                           accepted_regions=len(accepted), unrecognized_regions=len(raw) - len(accepted)))
    per_class, macro = summarize_detection_rows(rows)
    return dict(rows=rows, per_image=images, per_class=per_class, domain_macro_f1=macro,
                false_positives=sum(r['fp'] for r in rows),
                unrecognized_regions=sum(r['unrecognized_regions'] for r in images))


@threadpool_limits.wrap(limits=1)
def main():
    output = ROOT / 'results/recognition/balanced_cues'
    selection_path = output / 'selection.json'
    selection = json.loads(selection_path.read_text())
    checks = [(digest(MODEL), selection['model_sha256']),
              (digest(ROOT / 'data/recognition_benchmark/protocol.json'), selection['protocol_sha256']),
              (source_hash(), selection['parent_source_sha256']),
              (SOURCE_SHA256, selection['balanced_source_sha256'])]
    if any(actual != expected for actual, expected in checks):
        raise ValueError('Le modèle, le protocole ou son implémentation a changé depuis la sélection.')
    bundle = load_classifier(MODEL)
    protocol = load_protocol()
    examples = collect_partition_examples(ROOT, protocol)
    audit = dict(model_sha256=digest(MODEL), selection_sha256=digest(selection_path),
                 protocol_sha256=selection['protocol_sha256'], guard_source_sha256=GUARD_SHA256,
                 guard_rule='classwise_support_loo_quantile99',
                 calibration='Supports d’apprentissage seulement ; aucun seuil ajusté sur le test.',
                 real_world_generalization_proven=False, domains={})
    for split in ('validation', 'test'):
        scenes = partition_scenes(ROOT, protocol, examples, split)
        folder = output / split
        raw = evaluate_config(bundle, scenes, selection['config'], ROOT / 'results/recognition/generalization')
        export_evaluation(raw, folder / 'raw')
        guarded = guarded_evaluation(bundle, scenes, selection['config'], ROOT / 'results/recognition/generalization')
        target = folder / 'guarded'
        target.mkdir(parents=True, exist_ok=True)
        for key, filename in (('rows', 'objects_by_image_and_class.csv'), ('per_image', 'images.csv'),
                              ('per_class', 'precision_recall_f1.csv')):
            pd.DataFrame(guarded[key]).to_csv(target / filename, index=False)
        summary = {k: v for k, v in guarded.items() if k not in ('rows', 'per_image', 'per_class')}
        save_json(target / 'summary.json', summary)
        audit['domains'][split] = dict(
            images={domain: sum(s['domain'] == domain for s in scenes) for domain in sorted({s['domain'] for s in scenes})},
            raw_macro_f1=raw['domain_macro_f1'], guarded_macro_f1=guarded['domain_macro_f1'],
            raw_false_positives=raw['false_positives'], **summary)
        print(split, json.dumps(audit['domains'][split], ensure_ascii=False), flush=True)
    save_json(output / 'evaluation_audit.json', audit)


if __name__ == '__main__':
    main()
