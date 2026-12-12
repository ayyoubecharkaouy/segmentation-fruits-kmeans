"""Exporter des tracés visuels manuels en propositions Labelme et en aperçus."""

import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from annotation_io import read_polygon_mask


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def points_for(outline):
    if 'points' in outline:
        return outline['points']
    x0, y0, x1, y1 = outline['ellipse']
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    angle = math.radians(outline.get('angle', 0))
    return [[cx + rx * math.cos(t) * math.cos(angle) - ry * math.sin(t) * math.sin(angle),
             cy + rx * math.cos(t) * math.sin(angle) + ry * math.sin(t) * math.cos(angle)]
            for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)]


def render_review(image, annotation, image_id, reviews):
    original_size = image.size
    image.thumbnail((900, 1000), Image.Resampling.LANCZOS)
    width, height = image.size
    canvas = Image.new('RGB', (max(750, width), height + 70), '#182c24')
    canvas.paste(image, (0, 70))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    small = ImageFont.truetype('DejaVuSans.ttf', 13)
    draw.text((12, 8), f'{image_id} — Proposition de contours', fill='white', font=font)
    draw.text((12, 37), 'Cyan : tracé proposé ; orange : contour approximatif à contrôler', fill='white', font=small)
    placed = set()
    for index, shape in enumerate(annotation['shapes'], 1):
        group = shape.get('group_id') or index
        points = [(x * width / original_size[0], y * height / original_size[1] + 70)
                  for x, y in shape['points']]
        approximate = shape.get('flags', {}).get('contour_approximatif', False)
        ink = '#ffc04d' if approximate else '#00ffff'
        draw.line(points + [points[0]], fill=ink, width=2)
        if group not in placed:
            x, y = np.mean(points, axis=0)
            draw.rectangle((x - 9, y - 9, x + 16, y + 11), fill='#182c24')
            draw.text((x - 6, y - 8), str(group), fill=ink, font=small)
            placed.add(group)
    path = reviews / f'{image_id}_contours_proposes.jpg'
    canvas.save(path, quality=94)
    return path


def main():
    folder = ROOT / 'data/evaluation_external'
    data_path = folder / 'manual_outline_proposals.json'
    proposals = json.loads(data_path.read_text())['images']
    with (folder / 'candidates.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    review_path = folder / 'annotation_reviews.json'
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    review_folder = folder / 'reviews'
    review_folder.mkdir(exist_ok=True)
    created, preserved, rendered = [], [], []
    for row in rows:
        image_id = row['image_id']
        image_path = folder / row['filename']
        annotation_path = folder / 'annotations' / f'{image_id}.json'
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        width, height = image.size
        if not annotation_path.exists():
            if image_id not in proposals:
                continue
            spec = proposals[image_id]
            pw, ph = spec['preview_size']
            if abs(pw / ph - width / height) > 0.002:
                raise ValueError(f'Aperçu non aligné sur la photo : {image_id}')
            shapes = []
            for index, outline in enumerate(spec['outlines'], 1):
                points = [[round(min(width - 1, max(0, x * width / pw)), 3),
                           round(min(height - 1, max(0, y * height / ph)), 3)]
                          for x, y in points_for(outline)]
                shapes.append(dict(label='fruit', points=points, group_id=index, shape_type='polygon',
                                   flags={'contour_approximatif': outline['approximate']},
                                   description=outline['trace_type']))
            annotation = dict(version=version('labelme'), flags={'validation_requise': True},
                              shapes=shapes, imagePath=f'../images/{image_path.name}', imageData=None,
                              imageWidth=width, imageHeight=height,
                              annotation_provenance=dict(method='manual_visual_outline_proposals',
                                status='draft_pending_user_review', note=spec['note'],
                                geometry_source='manual_outline_proposals.json',
                                geometry_source_sha256=sha(data_path)))
            annotation_path.write_text(json.dumps(annotation, ensure_ascii=False, indent=2) + '\n')
            row['annotation_status'] = 'proposition_a_verifier'
            reviews[image_id] = dict(status='draft_pending_user_review',
                annotation_path=f'annotations/{image_id}.json', annotation_sha256=sha(annotation_path),
                image_sha256=sha(image_path), method='manual_visual_outline_proposals',
                polygon_count=len(shapes), note=spec['note'],
                independent_evaluation_ready=False)
            created.append(image_id)
        else:
            annotation = json.loads(annotation_path.read_text())
            preserved.append(image_id)
        mask = read_polygon_mask(annotation_path, expected_size=image.size)
        if not mask.any():
            raise ValueError(f'Annotation vide : {image_id}')
        if any(shape['label'] != 'fruit' for shape in annotation['shapes']):
            raise ValueError(f'Label inattendu : {image_id}')
        Image.fromarray(mask.astype(np.uint8) * 255).save(review_folder / f'{image_id}_masque_propose.png')
        # Conserver l'aperçu déjà accepté de ext002, ainsi que sa proposition JSON.
        preview = review_folder / f'{image_id}_contours_proposes.jpg'
        if image_id != 'ext002' or not preview.exists():
            render_review(image, annotation, image_id, review_folder)
        rendered.append((image_id, preview))
    for page, offset in enumerate(range(0, len(rendered), 4), 1):
        sheet = Image.new('RGB', (1200, 1420), 'white')
        for index, (image_id, path) in enumerate(rendered[offset:offset + 4]):
            with Image.open(path) as source:
                image = source.copy()
            image.thumbnail((590, 700), Image.Resampling.LANCZOS)
            x, y = index % 2 * 600, index // 2 * 710
            sheet.paste(image, (x + (600 - image.width) // 2, y))
        sheet.save(review_folder / f'apercu_annotations_{page:02d}.jpg', quality=95)
    temporary = (folder / 'candidates.csv').with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(folder / 'candidates.csv')
    review_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2) + '\n')
    summary = dict(status='drafts_pending_user_review', n_annotations=len(rendered),
                   created=created, preserved=preserved, n_review_sheets=(len(rendered) + 3) // 4,
                   method='manual visual polygons and polygonized manual ellipses; no predictive model',
                   note='Propositions destinées à la revue ; aucune nouvelle mesure IoU/Dice publiée.')
    (review_folder / 'preparation_status.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
