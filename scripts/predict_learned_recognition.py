"""Exporter les contours du candidat à fond appris sur une photo externe."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from learned_recognition import MODEL, load_learned_classifier
from web_recognition import predict_uploaded_photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/recognition/recommendations/predictions')
    args = parser.parse_args()
    payload = predict_uploaded_photo(args.image.read_bytes(), args.image.name, load_learned_classifier(args.model))
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    (args.output / f'{stem}_recognition.png').write_bytes(payload['image'])
    (args.output / f'{stem}_recognition.json').write_bytes(payload['json'])
    print(args.output / f'{stem}_recognition.png')
    print(payload['result']['regions_par_classe'])


if __name__ == '__main__':
    main()
