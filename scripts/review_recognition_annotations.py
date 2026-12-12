"""Enregistrer une revue complète, ou archiver le protocole avant reconstruction."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recognition_protocol import accept_instance_review, prepare_protocol, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image_id', nargs='?')
    parser.add_argument('--scene-id')
    parser.add_argument('--reviewer')
    parser.add_argument('--complete', action='store_true', help='Déclarer la vérification exhaustive des objets cibles')
    parser.add_argument('--rebuild-protocol', action='store_true')
    args = parser.parse_args()
    if args.rebuild_protocol:
        current = ROOT / 'data/recognition_benchmark/protocol.json'
        if current.exists():
            archive = current.parent / 'history' / f'protocol_{digest(current)[:16]}.json'
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(current.read_bytes())
            current.unlink()
        result = prepare_protocol()
        print('Nouveau protocole préparé :', len(result['images']), 'images. Réentraîner avant toute nouvelle évaluation.')
    elif args.image_id and args.scene_id and args.reviewer and args.complete:
        result = accept_instance_review(ROOT, args.image_id, args.scene_id, args.reviewer)
        print('Revue enregistrée :', result['scene_id'], result['classes'])
        print('Reconstruction du protocole requise pour intégrer cette référence aux nouvelles expériences.')
    else:
        parser.error('Indiquer image_id, --scene-id, --reviewer et --complete, ou --rebuild-protocol.')


if __name__ == '__main__':
    main()
