"""Illustrer les références et décisions du modèle figé, sans réentraînement."""
import json
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recognition import load_classifier, render_prediction, mask_contours
from recognition_protocol import load_protocol, collect_partition_examples, digest
from recognition_benchmark import partition_scenes, cached_description, source_hash
from general_recognition import detections_from_features, mask_bbox


def outline_photo(rgb, masks, detections, colour, reference=False):
    image = Image.fromarray(np.rint(rgb * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for mask in masks:
        for contour in mask_contours(mask, image.size):
            if len(contour) > 1:
                draw.line([tuple(p) for p in contour], fill=colour, width=2)
    if reference:
        font = ImageFont.truetype('DejaVuSans.ttf', 11)
        for item in detections:
            x, y = item['bbox'][:2]
            draw.text((x, max(0, y - 13)), item['label'], fill='black', font=font,
                      stroke_width=1, stroke_fill='white')
        rendered = image
    else:
        rendered = render_prediction(dict(detections=detections), image, draw_boxes=False, font_size=11)
    if max(rendered.size) < 256:
        factor = 256 / max(rendered.size)
        rendered = rendered.resize(tuple(round(d * factor) for d in rendered.size), Image.Resampling.LANCZOS)
    return rendered


@threadpool_limits.wrap(limits=1)
def main():
    output = ROOT / 'results/recognition/generalization'
    selection = json.loads((output / 'selection.json').read_text())
    if digest(ROOT / 'models/fruit_generalization.joblib') != selection['model_sha256'] or source_hash() != selection['source_sha256']:
        raise ValueError('Le modèle ou le code a changé depuis le gel.')
    protocol = load_protocol()
    if digest(ROOT / 'data/recognition_benchmark/protocol.json') != selection['protocol_sha256']:
        raise ValueError('Les partitions ont changé depuis le gel.')
    examples = collect_partition_examples(ROOT, protocol)
    bundle = load_classifier(ROOT / 'models/fruit_generalization.joblib')
    folder = output / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for split in ('validation', 'test'):
        for scene in partition_scenes(ROOT, protocol, examples, split):
            masks, vectors = cached_description(scene, 'universal', output)
            detections = detections_from_features(bundle, masks, vectors)
            references = [dict(label=r['label'], bbox=mask_bbox(r['mask']), score=1.0) for r in scene['references']]
            left = outline_photo(scene['rgb'], [r['mask'] for r in scene['references']], references, '#00b354', reference=True)
            right = outline_photo(scene['rgb'], [masks[d['proposal_index']] for d in detections], detections, '#00d9d0')
            canvas = Image.new('RGB', (left.width * 2 + 30, left.height + 62), 'white')
            draw = ImageDraw.Draw(canvas)
            heading_font = ImageFont.truetype('DejaVuSans.ttf', 12)
            draw.text((10, 7), f'{split} | {scene["image_id"]}', fill='black', font=heading_font)
            draw.text((10, 28), 'Références des objets', fill='black', font=heading_font)
            draw.text((left.width + 20, 28), 'Prédictions du modèle figé', fill='black', font=heading_font)
            canvas.paste(left, (10, 50))
            canvas.paste(right, (left.width + 20, 50))
            canvas.save(folder / f'{split}_{scene["image_id"]}.png')
    validation = pd.read_csv(output / 'validation_comparison.csv')
    test = pd.read_csv(output / 'test/precision_recall_f1.csv')
    audit = json.loads((output / 'test/protocol_audit.json').read_text())
    rows = ['# Évaluation de la reconnaissance par scènes', '',
            'Le modèle est entraîné de zéro sur la partition train. Ses seuils et son classifieur sont choisis sur la validation, puis figés avant le calcul du test.', '',
            f"Configuration retenue : `{selection['config']['name']}`. La sélection maximise le plus faible F1 macro des domaines de validation.", '',
            f"Le test contient {audit['real_complete_images']} photos réelles avec références complètes, {audit['controlled_composites']} compositions contrôlées et {audit['real_complex_images']} scène réelle complexe entièrement annotée.", '',
            '**Portée :** les scènes sont distinctes entre partitions, mais le corpus et les méthodes ont déjà été examinés pendant le développement. Les compositions ne sont pas des photos naturelles indépendantes. Ces résultats ne démontrent pas une reconnaissance fiable sur toute image.', '',
            '| Domaine | Catégorie | Précision | Rappel | F1 | TP | FP | FN |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in test.itertuples(index=False):
        rows.append(f'| {row.domain} | {row.class_name} | {row.precision:.3f} | {row.recall:.3f} | {row.f1:.3f} | {row.tp} | {row.fp} | {row.fn} |')
    rows += ['', 'Les références réelles non exhaustives sont exclues des mesures de faux positifs. Les brouillons typés des 24 photos supplémentaires et la file de revue sont dans `data/recognition_benchmark/`.', '',
             'Les compositions avec zéro cible évaluent aussi les fausses détections. Les colonnes `proposal_recall`, `fp` et `fn` de `test/images.csv` permettent de distinguer un défaut de proposition de régions et un défaut de classification.', '',
             'Le modèle historique reste disponible ; le candidat est proposé séparément dans Streamlit. Aucune solution de détection préentraînée n’est utilisée.', '',
             'Reproduction : `python scripts/run_recognition_benchmark.py all`, puis `python scripts/render_recognition_benchmark.py`.', '']
    (output / 'README.md').write_text('\n'.join(rows), encoding='utf-8')
    packages = {name: version(name) for name in ('numpy', 'Pillow', 'scipy', 'scikit-learn', 'scikit-image', 'joblib')}
    (output / 'environment.json').write_text(json.dumps(dict(python=platform.python_version(), packages=packages), indent=2) + '\n')
    print('Figures et bilan :', output)


if __name__ == '__main__':
    main()
