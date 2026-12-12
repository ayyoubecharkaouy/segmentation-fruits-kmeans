"""Équilibrer les familles d'indices au lieu de compter chaque mesure à poids égal."""
import hashlib
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

MODEL = Path(__file__).resolve().parents[1] / 'models/fruit_balanced.joblib'
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
COLUMNS = list(range(61)) + list(range(605, 733))
GEOMETRY = set(range(13)) | set(range(685, 697))
COLOUR = set(range(13, 61)) | set(range(697, 733))


def balance_feature_families(values, weights=(0.5, 0.3, 0.2)):
    """Distance moyenne par famille : sa dimension ne décide plus de son poids."""
    weights = np.asarray(weights, float)
    if values.shape[1] != len(COLUMNS) or weights.shape != (3,) or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Familles de caractéristiques ou poids incompatibles.')
    groups = np.array([0 if col in GEOMETRY else 1 if col in COLOUR else 2 for col in COLUMNS])
    sizes = np.bincount(groups, minlength=3)
    scales = np.sqrt(weights[groups] / sizes[groups])
    return values * scales


def make_balanced_classifier(c=1.0, weights=(0.5, 0.3, 0.2)):
    return Pipeline([
        ('select', ColumnTransformer([('features', 'passthrough', COLUMNS)])),
        ('scale', StandardScaler()),
        ('families', FunctionTransformer(balance_feature_families, kw_args={'weights': tuple(weights)})),
        ('classifier', SVC(C=c, gamma=1.0, kernel='rbf', probability=True, random_state=42)),
    ])
