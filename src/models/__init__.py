"""
Modèles de deep learning pour l'analyse des soft skills.
"""
from .emotion_classifier import (
    EmotionClassifier,
    LightweightEmotionClassifier,
    create_model
)

__all__ = [
    'EmotionClassifier',
    'LightweightEmotionClassifier',
    'create_model',
]
