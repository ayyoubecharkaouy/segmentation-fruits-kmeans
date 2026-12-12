#!/usr/bin/env python3
"""Télécharger un complément Fruits-360 Multi sans modifier le jeu initial."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from prepare_data import api, directory_files, fetch, image_info, raw_url, write_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from segmentation_io import load_srgb_photo, pixel_fingerprint

REPOSITORY = 'fruits-360/fruits-360-multi'
DIRECTORY = 'test-multiple_fruits'
TARGETS = ('pomme', 'banane', 'poivron')
FIELDS = ('image_id', 'filename', 'fruit_types', 'source_file', 'source_url', 'commit',
          'license', 'width', 'height', 'sha256', 'pixel_sha256', 'background', 'lighting',
          'review_status', 'annotation_status', 'independence_confirmed')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inferred_category(name):
    """Hypothèse tirée du nom source ; sa confirmation reste visuelle."""
    patterns = {'pomme': r'\bapples?\b', 'banane': r'\bbananas?\b',
                'poivron': r'\b(?:peppers?|capsicum|chill?i)\b'}
    name = re.sub(r'[_\d]+', ' ', Path(name).stem.lower())
    categories = [label for label, pattern in patterns.items() if re.search(pattern, name)]
    return categories[0] if len(categories) == 1 else None


def known_data(root):
    source_files, hashes, pixels = set(), set(), set()
    # Inclure les images retirées lors du rééquilibrage et les anciennes photos de test.
    for path in (root / 'data').rglob('*'):
        if 'evaluation_external' in path.parts or not path.is_file():
            continue
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            hashes.add(digest(path.read_bytes()))
            if 'processed' in path.parts or 'test' in path.parts:
                _, rgb = load_srgb_photo(path)
                pixels.add(pixel_fingerprint(rgb))
    for filename in ('download_manifest.json', 'rebalance_manifest.json'):
        path = root / 'data' / filename
        if path.exists():
            for item in json.loads(path.read_text()).get('items', []):
                if item.get('source') == 'fruits360_multi':
                    source_files.add(item['source_file'])
    return source_files, hashes, pixels


def candidate_plan(entries, known_sources, commit, per_category):
    pools = defaultdict(list)
    for entry in entries:
        category = inferred_category(entry['name'])
        if (category and entry['path'] not in known_sources and
                Path(entry['name']).suffix.lower() in ('.jpg', '.jpeg', '.png')):
            pools[category].append(entry)
    items = []
    for category in TARGETS:
        candidates = sorted(pools[category], key=lambda e: e['name'].lower())
        random.Random('fruit-extra-42-' + category).shuffle(candidates)
        for entry in candidates:
            items.append(dict(category=category, source_file=entry['path'],
                              git_blob_sha=entry['sha'], source_url=raw_url(REPOSITORY, commit, entry['path'])))
    if not items:
        raise ValueError('Aucune nouvelle image cible disponible dans cette version de Fruits-360 Multi.')
    return dict(repository=REPOSITORY, commit=commit, per_category=per_category,
                target_count=per_category * len(TARGETS), candidates=items,
                category_status='hypothese_par_nom_source_a_confirmer_visuellement')


def write_inventory(folder, records):
    path = folder / 'candidates.csv'
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def create_preview(folder, records):
    if not records:
        return
    columns, size = 4, (220, 195)
    canvas = Image.new('RGB', (columns * size[0], ((len(records) + columns - 1) // columns) * size[1]), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(records):
        with Image.open(folder / row['filename']) as photo:
            thumbnail = ImageOps.exif_transpose(photo).convert('RGB')
            thumbnail.thumbnail((210, 158))
        x, y = index % columns * size[0], index // columns * size[1]
        canvas.paste(thumbnail, (x + (size[0] - thumbnail.width) // 2, y))
        draw.text((x + 5, y + 160), f"{row['image_id']} | Cible : {row['fruit_types']}", fill='black')
        draw.text((x + 5, y + 176), 'Autres produits possibles', fill='#555555')
    canvas.save(folder / 'apercu_nouvelles_images.jpg', quality=92)


def prepare(root=ROOT, per_category=8):
    root = Path(root).resolve()
    if not 1 <= per_category <= 20:
        raise ValueError('Choisir entre 1 et 20 images par produit.')
    folder = root / 'data/evaluation_external'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'images').mkdir(exist_ok=True)
    state_path = folder / 'download_status.json'
    plan_path = folder / 'candidate_plan.json'
    records_path = folder / 'candidates.csv'
    records = []
    if records_path.exists():
        with records_path.open(encoding='utf-8') as stream:
            records = list(csv.DictReader(stream))
    status = dict(status='in_progress', target_count=per_category * 3, n_images=len(records),
                  source=REPOSITORY, independent_evaluation_ready=False)
    try:
        known_sources, old_hashes, old_pixels = known_data(root)
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan['per_category'] != per_category:
                raise ValueError('Le lot est déjà figé avec un autre effectif par produit.')
        else:
            commit = api(REPOSITORY, 'git/ref/heads/main')['object']['sha']
            if not re.fullmatch('[0-9a-f]{40}', commit):
                raise ValueError('Révision Git invalide.')
            tree = api(REPOSITORY, 'git/commits/' + commit)['tree']['sha']
            entries = directory_files(REPOSITORY, tree, DIRECTORY, {})
            plan = candidate_plan(entries, known_sources, commit, per_category)
            write_json(plan_path, plan)
        license_path = folder / 'LICENSE_fruits360_multi.txt'
        if not license_path.exists():
            license_path.write_bytes(fetch(raw_url(REPOSITORY, plan['commit'], 'LICENSE')))
        byte_hashes, pixel_hashes, existing = set(old_hashes), set(old_pixels), set()
        for row in records:
            path = folder / row['filename']
            if not path.is_file() or digest(path.read_bytes()) != row['sha256']:
                raise ValueError(f"Image déjà inventoriée absente ou modifiée : {row['image_id']}")
            _, rgb = load_srgb_photo(path)
            if row['sha256'] in byte_hashes or pixel_fingerprint(rgb) in pixel_hashes:
                raise ValueError(f"Doublon détecté dans les images déjà ajoutées : {row['image_id']}")
            byte_hashes.add(row['sha256'])
            pixel_hashes.add(pixel_fingerprint(rgb))
            existing.add(row['source_file'])
        counts = Counter(row['fruit_types'] for row in records)
        if records:
            print(f'Reprise : {len(records)}/{per_category * 3} images déjà présentes et vérifiées.', flush=True)
        skipped = []
        failures, consecutive_failures = [], 0
        for item in plan['candidates']:
            category = item['category']
            if counts[category] >= per_category or item['source_file'] in existing:
                continue
            try:
                payload = fetch(item['source_url'])
            except (RuntimeError, OSError) as error:
                failures.append(dict(source_file=item['source_file'], source_url=item['source_url'], error=str(error)))
                consecutive_failures += 1
                print(f"Fichier indisponible, passage au suivant : {item['source_file']} ({error})", file=sys.stderr, flush=True)
                if consecutive_failures >= 3:
                    print('Trois téléchargements consécutifs ont échoué ; reprise possible avec la même commande.',
                          file=sys.stderr, flush=True)
                    break
                continue
            consecutive_failures = 0
            blob = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
            if blob != item['git_blob_sha']:
                raise ValueError('Le contenu téléchargé ne correspond pas à l’empreinte Git source.')
            width, height = image_info(payload)
            _, rgb = load_srgb_photo(io.BytesIO(payload))
            sha, pixel_sha = digest(payload), pixel_fingerprint(rgb)
            if sha in byte_hashes or pixel_sha in pixel_hashes:
                skipped.append(item['source_file'])
                continue
            image_id = f'ext{len(records) + 1:03d}'
            filename = f"images/{image_id}{Path(item['source_file']).suffix.lower()}"
            destination = folder / filename
            if destination.exists():
                raise ValueError(f'Fichier non inventorié déjà présent : {filename}')
            destination.write_bytes(payload)
            records.append(dict(image_id=image_id, filename=filename, fruit_types=category,
                                source_file=item['source_file'], source_url=item['source_url'], commit=plan['commit'],
                                license='CC-BY-SA-4.0', width=width, height=height, sha256=sha,
                                pixel_sha256=pixel_sha, background='a_verifier', lighting='a_verifier',
                                review_status='a_verifier', annotation_status='non_annote', independence_confirmed='non'))
            byte_hashes.add(sha)
            pixel_hashes.add(pixel_sha)
            counts[category] += 1
            write_inventory(folder, records)
            print(f"[{len(records)}/{per_category * 3}] {image_id} : {category} — {item['source_file']}", flush=True)
        outcome = ('downloaded_pending_review' if len(records) == per_category * 3 else
                   'partial_download_errors' if failures else 'partial_source_exhausted')
        status.update(status=outcome,
                      n_images=len(records), counts=dict(counts), exact_duplicates_skipped=skipped,
                      failed_files=failures,
                      note='Photos candidates : vérifier le contenu et les scènes, puis annoter avant toute évaluation indépendante.')
    except (RuntimeError, ValueError, OSError) as error:
        status.update(status='download_incomplete', n_images=len(records), error=str(error))
        raise
    finally:
        write_json(state_path, status)
        create_preview(folder, records)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-category', type=int, default=8)
    args = parser.parse_args()
    try:
        result = prepare(per_category=args.per_category)
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f'Téléchargement incomplet : {error}\nRelancer la même commande lorsque le réseau est disponible.\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['n_images'] < result['target_count']:
        if result['status'] == 'partial_download_errors':
            parser.exit(1, 'Lot partiel à cause des téléchargements en échec. Les images présentes sont conservées ; relancer la même commande.\n')
        parser.exit(2, 'Lot partiel : pas assez de nouvelles photos admissibles dans cette version de la source.\n')


if __name__ == '__main__':
    main()
