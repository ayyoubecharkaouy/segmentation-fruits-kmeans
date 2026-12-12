"""Protocole par scènes, indépendant du modèle exploratoire déjà entraîné."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recognition_protocol import prepare_protocol
from recognition_benchmark import train_benchmark, evaluate_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'test', 'all'), default='all', nargs='?')
    args = parser.parse_args()
    if args.stage in ('prepare', 'all'):
        result = prepare_protocol()
        print('Partitions :', {s: sum(r['split'] == s for r in result['images']) for s in ('train', 'validation', 'test')})
    if args.stage in ('train', 'all'):
        selected = train_benchmark()
        print('Sélection sur validation :', selected['config'], selected['validation_score'])
    if args.stage in ('test', 'all'):
        test = evaluate_frozen()
        print('F1 par domaine du test :', test['domain_macro_f1'])


if __name__ == '__main__':
    main()
