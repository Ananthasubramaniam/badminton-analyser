"""BST stroke-classification integration for Good-Badminton.

The model definitions are adapted from the official BST repository:
https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer

Only the components required by the archived ``BST_0`` checkpoint are kept.
"""

from .classifier import StrokeClassifier, StrokePrediction
from .features import SHOT_CATEGORIES, StrokeFeatureBuilder

__all__ = [
    "StrokeClassifier",
    "StrokePrediction",
    "StrokeFeatureBuilder",
    "SHOT_CATEGORIES",
]
