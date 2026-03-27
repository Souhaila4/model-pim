"""
Préprocesseur audio pour le dataset RAVDESS.

Extraction de features (MFCC, Mel-spectrogrammes, etc.) et création
de DataLoaders PyTorch pour l'analyse des émotions vocales.
"""
import os
import sys
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Union
import pickle

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt

# Ajouter le dossier parent au path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import Config, setup_logger, ProgressLogger


class AudioFeatureExtractor:
    """Extracteur de features audio."""
    
    def __init__(self, config: Config = None):
        """
        Initialise l'extracteur.
        
        Args:
            config: Configuration à utiliser
        """
        self.config = config or Config()
        self.logger = setup_logger("AudioFeatureExtractor")
    
    def extract_mfcc(
        self,
        audio_path: Path,
        sr: Optional[int] = None,
        n_mfcc: Optional[int] = None,
        duration: Optional[float] = None
    ) -> np.ndarray:
        """
        Extrait les coefficients MFCC d'un fichier audio.
        
        Args:
            audio_path: Chemin vers le fichier audio
            sr: Taux d'échantillonnage (None = auto)
            n_mfcc: Nombre de coefficients MFCC
            duration: Durée maximale à charger (secondes)
        
        Returns:
            Array numpy de shape (n_mfcc, time_steps)
        """
        sr = sr or Config.AUDIO.SAMPLE_RATE
        n_mfcc = n_mfcc or Config.AUDIO.N_MFCC
        duration = duration or Config.AUDIO.DURATION
        
        try:
            # Charger l'audio
            y, _ = librosa.load(audio_path, sr=sr, duration=duration)
            
            # Padding si trop court
            target_length = int(sr * duration)
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)), mode='constant')
            else:
                y = y[:target_length]
            
            # Extraire les MFCC
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=n_mfcc,
                n_fft=Config.AUDIO.N_FFT,
                hop_length=Config.AUDIO.HOP_LENGTH
            )
            
            return mfcc
        
        except Exception as e:
            self.logger.error(f"Erreur extraction MFCC {audio_path}: {e}")
            # Retourner un array de zéros en cas d'erreur
            time_steps = int(duration * sr / Config.AUDIO.HOP_LENGTH) + 1
            return np.zeros((n_mfcc, time_steps))
    
    def extract_mel_spectrogram(
        self,
        audio_path: Path,
        sr: Optional[int] = None,
        n_mels: Optional[int] = None,
        duration: Optional[float] = None
    ) -> np.ndarray:
        """
        Extrait le spectrogramme Mel d'un fichier audio.
        
        Args:
            audio_path: Chemin vers le fichier audio
            sr: Taux d'échantillonnage
            n_mels: Nombre de bandes Mel
            duration: Durée maximale
        
        Returns:
            Array numpy de shape (n_mels, time_steps)
        """
        sr = sr or Config.AUDIO.SAMPLE_RATE
        n_mels = n_mels or Config.AUDIO.N_MELS
        duration = duration or Config.AUDIO.DURATION
        
        try:
            # Charger l'audio
            y, _ = librosa.load(audio_path, sr=sr, duration=duration)
            
            # Padding si nécessaire
            target_length = int(sr * duration)
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)), mode='constant')
            else:
                y = y[:target_length]
            
            # Extraire le spectrogramme Mel
            mel_spec = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_fft=Config.AUDIO.N_FFT,
                hop_length=Config.AUDIO.HOP_LENGTH,
                n_mels=n_mels
            )
            
            # Convertir en échelle log (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            return mel_spec_db
        
        except Exception as e:
            self.logger.error(f"Erreur extraction Mel {audio_path}: {e}")
            time_steps = int(duration * sr / Config.AUDIO.HOP_LENGTH) + 1
            return np.zeros((n_mels, time_steps))
    
    def extract_all_features(
        self,
        audio_path: Path
    ) -> Dict[str, np.ndarray]:
        """
        Extrait toutes les features d'un fichier audio.
        
        Args:
            audio_path: Chemin vers le fichier audio
        
        Returns:
            Dictionnaire de features
        """
        features = {
            'mfcc': self.extract_mfcc(audio_path),
            'mel_spectrogram': self.extract_mel_spectrogram(audio_path)
        }
        
        return features


class RAVDESSDataset(Dataset):
    """Dataset PyTorch pour RAVDESS."""
    
    def __init__(
        self,
        audio_paths: List[Path],
        labels: List[int],
        feature_extractor: AudioFeatureExtractor,
        feature_type: str = 'mfcc',
        precomputed_features: Optional[Dict] = None
    ):
        """
        Initialise le dataset.
        
        Args:
            audio_paths: Liste des chemins audio
            labels: Liste des labels
            feature_extractor: Extracteur de features
            feature_type: Type de features ('mfcc' ou 'mel_spectrogram')
            precomputed_features: Features déjà calculées (optionnel)
        """
        self.audio_paths = audio_paths
        self.labels = labels
        self.feature_extractor = feature_extractor
        self.feature_type = feature_type
        self.precomputed_features = precomputed_features or {}
        
        # Mapping des émotions
        self.emotion_names = list(Config.AUDIO.RAVDESS_EMOTIONS.values())
    
    def __len__(self) -> int:
        return len(self.audio_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Récupère un item du dataset.
        
        Args:
            idx: Index de l'item
        
        Returns:
            (features_tensor, label)
        """
        audio_path = self.audio_paths[idx]
        
        # Utiliser les features précalculées si disponibles
        if str(audio_path) in self.precomputed_features:
            features = self.precomputed_features[str(audio_path)]
        else:
            # Extraire les features à la volée
            if self.feature_type == 'mfcc':
                features = self.feature_extractor.extract_mfcc(audio_path)
            elif self.feature_type == 'mel_spectrogram':
                features = self.feature_extractor.extract_mel_spectrogram(audio_path)
            else:
                raise ValueError(f"Type de feature inconnu: {self.feature_type}")
        
        # Convertir en tensor
        features_tensor = torch.FloatTensor(features)
        
        # Ajouter une dimension channel (1, n_features, time_steps)
        features_tensor = features_tensor.unsqueeze(0)
        
        label = self.labels[idx]
        
        return features_tensor, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Retourne la distribution des classes."""
        counter = Counter(self.labels)
        return {
            self.emotion_names[label]: count
            for label, count in sorted(counter.items())
        }


class AudioDataLoaderFactory:
    """Factory pour créer des DataLoaders audio."""
    
    def __init__(self):
        """Initialise la factory."""
        self.logger = setup_logger("AudioDataLoader", "audio_dataloader")
        self.config = Config()
        self.feature_extractor = AudioFeatureExtractor()
    
    def _parse_ravdess_filename(self, filename: str) -> Dict[str, str]:
        """
        Parse le nom de fichier RAVDESS.
        
        Format: 03-01-06-01-02-01-12.wav
        Positions: modality-channel-emotion-intensity-statement-repetition-actor
        
        Args:
            filename: Nom du fichier
        
        Returns:
            Dictionnaire avec les informations
        """
        parts = filename.stem.split('-')
        
        if len(parts) != 7:
            raise ValueError(f"Format de fichier RAVDESS invalide: {filename}")
        
        return {
            'modality': parts[0],
            'channel': parts[1],
            'emotion': parts[2],
            'intensity': parts[3],
            'statement': parts[4],
            'repetition': parts[5],
            'actor': parts[6]
        }
    
    def load_ravdess_data(self) -> Tuple[List[Path], List[int], List[Dict]]:
        """
        Charge les données RAVDESS.
        
        Returns:
            (audio_paths, labels, metadata)
        """
        self.logger.info("Chargement de RAVDESS...")
        
        audio_paths = []
        labels = []
        metadata = []
        
        base_path = Config.AUDIO.RAVDESS_DIR
        
        if not base_path.exists():
            raise ValueError(f"RAVDESS non trouvé: {base_path}")
        
        # Parcourir tous les dossiers Actor_XX
        for actor_dir in sorted(base_path.glob('Actor_*')):
            if not actor_dir.is_dir():
                continue
            
            # Parcourir tous les fichiers .wav
            for audio_file in actor_dir.glob('*.wav'):
                try:
                    # Parser le nom de fichier
                    info = self._parse_ravdess_filename(audio_file)
                    
                    # Récupérer l'émotion
                    emotion_code = info['emotion']
                    if emotion_code not in Config.AUDIO.RAVDESS_EMOTIONS:
                        continue
                    
                    emotion_name = Config.AUDIO.RAVDESS_EMOTIONS[emotion_code]
                    emotion_idx = list(Config.AUDIO.RAVDESS_EMOTIONS.values()).index(emotion_name)
                    
                    audio_paths.append(audio_file)
                    labels.append(emotion_idx)
                    metadata.append(info)
                
                except Exception as e:
                    self.logger.warning(f"Erreur parsing {audio_file}: {e}")
        
        self.logger.info(f"RAVDESS: {len(audio_paths)} fichiers chargés")
        return audio_paths, labels, metadata
    
    def precompute_features(
        self,
        audio_paths: List[Path],
        feature_type: str = 'mfcc',
        cache_path: Optional[Path] = None
    ) -> Dict[str, np.ndarray]:
        """
        Précalcule toutes les features pour accélérer l'entraînement.
        
        Args:
            audio_paths: Liste des chemins audio
            feature_type: Type de features à extraire
            cache_path: Chemin pour sauvegarder le cache
        
        Returns:
            Dictionnaire {audio_path: features}
        """
        self.logger.info(f"Précalcul des features {feature_type}...")
        
        features_dict = {}
        progress = ProgressLogger(self.logger, len(audio_paths), "Extraction features")
        
        for audio_path in audio_paths:
            if feature_type == 'mfcc':
                features = self.feature_extractor.extract_mfcc(audio_path)
            elif feature_type == 'mel_spectrogram':
                features = self.feature_extractor.extract_mel_spectrogram(audio_path)
            else:
                raise ValueError(f"Type de feature inconnu: {feature_type}")
            
            features_dict[str(audio_path)] = features
            progress.update()
        
        progress.complete()
        
        # Sauvegarder le cache si demandé
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(features_dict, f)
            self.logger.info(f"Cache sauvegardé: {cache_path}")
        
        return features_dict
    
    @classmethod
    def create_dataloaders(
        cls,
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        feature_type: str = 'mfcc',
        precompute_features: bool = True,
        cache_dir: Optional[Path] = None
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Crée les DataLoaders pour RAVDESS.
        
        Args:
            batch_size: Taille des batchs
            num_workers: Nombre de workers
            feature_type: Type de features ('mfcc' ou 'mel_spectrogram')
            precompute_features: Si True, précalcule toutes les features
            cache_dir: Dossier pour le cache de features
        
        Returns:
            Tuple (train_loader, val_loader, test_loader)
        """
        # Créer une instance du factory
        factory = cls()
        
        batch_size = batch_size or Config.AUDIO.BATCH_SIZE
        num_workers = num_workers or Config.AUDIO.NUM_WORKERS
        
        # Charger les données
        audio_paths, labels, metadata = factory.load_ravdess_data()
        
        if len(audio_paths) == 0:
            raise ValueError("Aucun fichier audio chargé")
        
        # Créer les splits
        factory.logger.info("Création des splits...")
        
        # D'abord train+val / test
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            audio_paths,
            labels,
            test_size=Config.AUDIO.TEST_RATIO,
            random_state=Config.RANDOM_SEED,
            stratify=labels
        )
        
        # Ensuite train / val
        val_ratio_adjusted = Config.AUDIO.VAL_RATIO / (1 - Config.AUDIO.TEST_RATIO)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths,
            train_val_labels,
            test_size=val_ratio_adjusted,
            random_state=Config.RANDOM_SEED,
            stratify=train_val_labels
        )
        
        factory.logger.info(f"Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
        
        # Précalculer les features si demandé
        precomputed = None
        if precompute_features:
            cache_path = None
            if cache_dir:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = cache_dir / f"ravdess_{feature_type}_features.pkl"
                
                # Charger le cache s'il existe
                if cache_path.exists():
                    factory.logger.info(f"Chargement du cache: {cache_path}")
                    with open(cache_path, 'rb') as f:
                        precomputed = pickle.load(f)
            
            if precomputed is None:
                precomputed = factory.precompute_features(
                    audio_paths,
                    feature_type=feature_type,
                    cache_path=cache_path
                )
        
        # Créer les datasets
        train_dataset = RAVDESSDataset(
            train_paths,
            train_labels,
            factory.feature_extractor,
            feature_type=feature_type,
            precomputed_features=precomputed
        )
        
        val_dataset = RAVDESSDataset(
            val_paths,
            val_labels,
            factory.feature_extractor,
            feature_type=feature_type,
            precomputed_features=precomputed
        )
        
        test_dataset = RAVDESSDataset(
            test_paths,
            test_labels,
            factory.feature_extractor,
            feature_type=feature_type,
            precomputed_features=precomputed
        )
        
        # Afficher la distribution
        factory.logger.info("\nDistribution des émotions (train):")
        for emotion, count in train_dataset.get_class_distribution().items():
            factory.logger.info(f"  {emotion}: {count}")
        
        # Créer les DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        factory.logger.info(f"\n✅ DataLoaders audio créés avec succès!")
        factory.logger.info(f"   Feature type: {feature_type}")
        factory.logger.info(f"   Batch size: {batch_size}")
        factory.logger.info(f"   Precomputed: {precompute_features}")
        
        return train_loader, val_loader, test_loader


def visualize_audio_features(
    audio_path: Path,
    output_path: Optional[Path] = None
):
    """
    Visualise les features audio d'un fichier.
    
    Args:
        audio_path: Chemin vers le fichier audio
        output_path: Chemin pour sauvegarder la visualisation
    """
    extractor = AudioFeatureExtractor()
    
    # Extraire les features
    mfcc = extractor.extract_mfcc(audio_path)
    mel_spec = extractor.extract_mel_spectrogram(audio_path)
    
    # Créer la figure
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # MFCC
    img1 = librosa.display.specshow(
        mfcc,
        x_axis='time',
        ax=axes[0],
        cmap='viridis'
    )
    axes[0].set_title(f'MFCC - {audio_path.name}')
    axes[0].set_ylabel('MFCC Coefficients')
    fig.colorbar(img1, ax=axes[0])
    
    # Mel Spectrogram
    img2 = librosa.display.specshow(
        mel_spec,
        x_axis='time',
        y_axis='mel',
        ax=axes[1],
        cmap='viridis'
    )
    axes[1].set_title('Mel Spectrogram')
    axes[1].set_ylabel('Mel Frequency')
    fig.colorbar(img2, ax=axes[1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Visualisation sauvegardée: {output_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """Fonction de test."""
    from src.utils.config import OUTPUTS_DIR
    
    factory = AudioDataLoaderFactory()
    
    # Créer les dataloaders
    dataloaders = factory.create_dataloaders(
        batch_size=16,
        feature_type='mfcc',
        precompute_features=True,
        cache_dir=OUTPUTS_DIR / "cache"
    )
    
    # Tester le chargement
    train_loader = dataloaders['train']
    features, labels = next(iter(train_loader))
    
    print(f"\nTest du DataLoader audio:")
    print(f"  Forme du batch de features: {features.shape}")
    print(f"  Forme du batch de labels: {labels.shape}")
    print(f"  Min feature: {features.min():.3f}, Max feature: {features.max():.3f}")


if __name__ == "__main__":
    main()
