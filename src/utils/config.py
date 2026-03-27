"""
Configuration centralisée pour le projet d'analyse des soft skills.
"""
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple

# Chemins de base
BASE_DIR = Path(__file__).parent.parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Créer les dossiers nécessaires
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


@dataclass
class VideoDatasetConfig:
    """Configuration pour les datasets vidéo."""
    
    # Chemins des datasets
    FER2013_DIR = DATASETS_DIR / "video" / "fer2013"
    AFFECTNET_DIR = DATASETS_DIR / "video" / "affectnet" / "YOLO_format"
    CKPLUS_DIR = DATASETS_DIR / "video" / "ckplus" / "CK+48"
    
    # Classes d'émotions (FER-2013 standard)
    EMOTION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    NUM_CLASSES = 7
    
    # Paramètres d'images
    IMAGE_SIZE: Tuple[int, int] = (48, 48)  # FER-2013 standard
    AFFECTNET_SIZE: Tuple[int, int] = (224, 224)  # Pour models pré-entraînés
    
    # Normalisation ImageNet (pour transfer learning)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    # Paramètres d'entraînement
    BATCH_SIZE = 64
    NUM_WORKERS = 4
    
    # Splits
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1


@dataclass
class AudioDatasetConfig:
    """Configuration pour les datasets audio."""
    
    # Chemins des datasets
    RAVDESS_DIR = DATASETS_DIR / "audio" / "ravdess"
    
    # Paramètres audio
    SAMPLE_RATE = 16000  # Hz
    DURATION = 3.0  # secondes (durée max)
    N_MFCC = 40  # Nombre de coefficients MFCC
    N_FFT = 2048
    HOP_LENGTH = 512
    N_MELS = 128
    
    # Classes d'émotions RAVDESS
    # Format filename: 03-01-06-01-02-01-12.wav
    # Positions: modality-channel-emotion-intensity-statement-repetition-actor
    RAVDESS_EMOTIONS = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised"
    }
    
    # Paramètres d'entraînement
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Splits
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15


@dataclass
class CleaningConfig:
    """Configuration pour le nettoyage des datasets."""
    
    # Extensions de fichiers valides
    VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
    VALID_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}
    
    # Tailles minimales
    MIN_IMAGE_SIZE = (10, 10)  # pixels
    MIN_AUDIO_DURATION = 0.1  # secondes
    
    # Paramètres de vérification
    CHECK_CORRUPTION = True
    REMOVE_CORRUPTED = False  # Par défaut, juste logger
    CREATE_BACKUP = True


# Configuration globale
class Config:
    """Classe principale de configuration."""
    
    VIDEO = VideoDatasetConfig()
    AUDIO = AudioDatasetConfig()
    CLEANING = CleaningConfig()
    
    # Paramètres généraux
    RANDOM_SEED = 42
    DEVICE = "cuda"  # Sera automatiquement détecté
    VERBOSE = True
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
