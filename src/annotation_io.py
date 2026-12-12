"""Lecture contrôlée de polygones LabelMe, sans modifier les annotations."""

from pathlib import Path
import json
import math

import numpy as np
from PIL import Image, ImageDraw


def read_polygon_mask(path, expected_size=None):
    annotation = json.loads(Path(path).read_text(encoding='utf-8'))
    width, height = annotation['imageWidth'], annotation['imageHeight']
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) < 1:
        raise ValueError(f'Dimensions d’annotation invalides : {path}')
    if expected_size is not None and (width, height) != tuple(expected_size):
        raise ValueError(f'Annotation non alignée sur la photo : {path}')
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    shapes = annotation.get('shapes', [])
    for shape in shapes:
        if shape.get('shape_type', 'polygon') != 'polygon':
            raise ValueError(f'Seuls les polygones sont acceptés : {path}')
        points = shape.get('points', [])
        if len(points) < 3:
            raise ValueError(f'Polygone incomplet : {path}')
        normalized = []
        for point in points:
            if len(point) != 2 or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in point):
                raise ValueError(f'Coordonnées invalides : {path}')
            x, y = point
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError(f'Polygone hors de l’image : {path}')
            normalized.append((x, y))
        draw.polygon(normalized, outline=255, fill=255)
    return np.asarray(mask) > 0
