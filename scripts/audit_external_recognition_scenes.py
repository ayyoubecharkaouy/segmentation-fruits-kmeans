"""Suggérer des groupes de prises de vue à partir des métadonnées existantes."""
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for row in pd.read_csv(ROOT / 'data/evaluation_external/candidates.csv').to_dict('records'):
        path = ROOT / 'data/evaluation_external' / row['filename']
        with Image.open(path) as image:
            exif = image.getexif()
            nested = exif.get_ifd(34665) if 34665 in exif else {}
            timestamp = str(nested.get(36867, exif.get(306, '')))
        date = timestamp.split(' ')[0].replace(':', '')
        suggestion = f'fruits360_multi_session_{date}' if len(date) == 8 and date.isdigit() else 'scene_a_verifier'
        rows.append(dict(image_id=row['image_id'], capture_datetime=timestamp,
                         suggested_scene_id=suggestion, requires_visual_confirmation=True,
                         rule='Regroupement conservateur par jour ; vérifier le contexte et les quasi-doublons.'))
    output = ROOT / 'data/recognition_benchmark/scene_review_suggestions.csv'
    pd.DataFrame(rows).to_csv(output, index=False)
    print('Suggestions de scènes :', output)


if __name__ == '__main__':
    main()
