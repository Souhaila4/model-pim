"""
DataLoaders PyTorch pour les datasets vidéo (FER-2013, AffectNet, CK+).

Fournit des DataLoaders optimisés avec data augmentation, normalisation,
et gestion des splits train/validation/test.
"""
import os
import sys
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import random

import torch
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

# Ajouter le dossier parent au path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import Config, setup_logger


class EmotionDataset(Dataset):
    """Dataset PyTorch pour les images d'émotions."""
    
    def __init__(
        self,
        image_paths: List[Path],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialise le dataset.
        
        Args:
            image_paths: Liste des chemins d'images
            labels: Liste des labels correspondants
            transform: Transformations à appliquer
            class_names: Noms des classes
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_names = class_names or Config.VIDEO.EMOTION_CLASSES
        
        assert len(image_paths) == len(labels), "Nombre d'images ≠ nombre de labels"
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Récupère un item du dataset.
        
        Args:
            idx: Index de l'item
        
        Returns:
            (image_tensor, label)
        """
        # Charger l'image
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # En cas d'erreur, retourner une image noire
            print(f"Erreur lors du chargement de {img_path}: {e}")
            image = Image.new('RGB', Config.VIDEO.IMAGE_SIZE, color='black')
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Retourne la distribution des classes."""
        counter = Counter(self.labels)
        return {
            self.class_names[label]: count
            for label, count in sorted(counter.items())
        }


class VideoDataLoaderFactory:
    """Factory pour créer des DataLoaders pour les datasets vidéo."""
    
    def __init__(self, use_gpu: bool = True):
        """
        Initialise la factory.
        
        Args:
            use_gpu: Si True, utilise le GPU si disponible
        """
        self.logger = setup_logger("VideoDataLoader", "dataloader")
        self.config = Config()
        self.device = torch.device(
            'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        )
        self.logger.info(f"Device utilisé: {self.device}")
    
    def _get_transforms(
        self,
        mode: str = 'train',
        image_size: Tuple[int, int] = None,
        use_augmentation: bool = True
    ) -> transforms.Compose:
        """
        Crée les transformations pour les images.
        
        Args:
            mode: 'train', 'val' ou 'test'
            image_size: Taille de sortie des images
            use_augmentation: Si True, applique la data augmentation
        
        Returns:
            Transformations composées
        """
        image_size = image_size or Config.VIDEO.AFFECTNET_SIZE
        
        if mode == 'train' and use_augmentation:
            # Augmentation pour l'entraînement
            transform_list = [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1)
                ),
                # Ajout de bruit aléatoire (via RandomErasing)
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
                transforms.Normalize(
                    mean=Config.VIDEO.IMAGENET_MEAN,
                    std=Config.VIDEO.IMAGENET_STD
                )
            ]
        else:
            # Pas d'augmentation pour validation/test
            transform_list = [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=Config.VIDEO.IMAGENET_MEAN,
                    std=Config.VIDEO.IMAGENET_STD
                )
            ]
        
        return transforms.Compose(transform_list)
    
    def _load_fer2013_data(self) -> Tuple[List[Path], List[int]]:
        """
        Charge les données FER-2013.
        
        Returns:
            (image_paths, labels)
        """
        self.logger.info("Chargement de FER-2013...")
        
        image_paths = []
        labels = []
        
        base_path = Config.VIDEO.FER2013_DIR
        
        # Parcourir train et test
        for split in ['train', 'test']:
            split_path = base_path / split
            if not split_path.exists():
                continue
            
            # Parcourir chaque classe
            for class_idx, class_name in enumerate(Config.VIDEO.EMOTION_CLASSES):
                class_path = split_path / class_name
                if not class_path.exists():
                    continue
                
                # Ajouter toutes les images de cette classe (jpg et png)
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    for img_path in class_path.glob(ext):
                        image_paths.append(img_path)
                        labels.append(class_idx)
        
        self.logger.info(f"FER-2013: {len(image_paths)} images chargées")
        return image_paths, labels
    
    def _load_affectnet_data(self) -> Tuple[List[Path], List[int]]:
        """
        Charge les données AffectNet.
        
        Returns:
            (image_paths, labels)
        """
        self.logger.info("Chargement de AffectNet...")
        
        image_paths = []
        labels = []
        
        base_path = Config.VIDEO.AFFECTNET_DIR
        
        # Utiliser uniquement train pour accélérer (déjà 20k+ images)
        for split in ['train']:
            images_path = base_path / split / 'images'
            labels_path = base_path / split / 'labels'
            
            if not images_path.exists():
                continue
            
            # Pour AffectNet YOLO format, les labels sont dans des fichiers .txt
            for img_file in images_path.glob('*.jpg'):
                # Le fichier label correspondant
                label_file = labels_path / f"{img_file.stem}.txt"
                
                if label_file.exists():
                    try:
                        # Format YOLO: class_id x_center y_center width height
                        with open(label_file, 'r') as f:
                            line = f.readline().strip()
                            if line:
                                class_id = int(line.split()[0])
                                # AffectNet a 8 classes (0-7), mapper à 7 classes standard si nécessaire
                                # On garde toutes les classes valides d'AffectNet
                                if 0 <= class_id <= 7:
                                    image_paths.append(img_file)
                                    # Mapper contempt (1) vers disgust (1) pour compatibilité 7 classes
                                    if class_id == 1:  # Contempt -> Disgust
                                        labels.append(1)  
                                    elif class_id > 1:
                                        labels.append(class_id - 1)  # Décaler les autres
                                    else:
                                        labels.append(class_id)
                    except Exception as e:
                        self.logger.warning(f"Erreur lecture label {label_file}: {e}")
        
        self.logger.info(f"AffectNet: {len(image_paths)} images chargées")
        return image_paths, labels
    
    def _load_ckplus_data(self) -> Tuple[List[Path], List[int]]:
        """
        Charge les données CK+.
        
        Returns:
            (image_paths, labels)
        """
        self.logger.info("Chargement de CK+...")
        
        image_paths = []
        labels = []
        
        base_path = Config.VIDEO.CKPLUS_DIR
        
        if not base_path.exists():
            self.logger.warning(f"CK+ non trouvé: {base_path}")
            return [], []
        
        # Parcourir chaque classe
        for class_idx, class_name in enumerate(Config.VIDEO.EMOTION_CLASSES):
            class_path = base_path / class_name
            if not class_path.exists():
                continue
            
            # Ajouter toutes les images de cette classe (jpg et png)
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                for img_path in class_path.glob(ext):
                    image_paths.append(img_path)
                    labels.append(class_idx)
        
        self.logger.info(f"CK+: {len(image_paths)} images chargées")
        return image_paths, labels
    
    @classmethod
    def create_dataloaders(
        cls,
        dataset_name: str = 'fer2013',
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        use_augmentation: bool = True,
        balanced_sampling: bool = False,
        combine_datasets: bool = False,
        use_gpu: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Crée les DataLoaders pour un ou plusieurs datasets.
        
        Args:
            dataset_name: 'fer2013', 'affectnet', 'ckplus' ou 'all'
            batch_size: Taille des batchs
            num_workers: Nombre de workers pour le chargement
            use_augmentation: Si True, applique la data augmentation
            balanced_sampling: Si True, utilise un échantillonnage équilibré
            combine_datasets: Si True, combine tous les datasets
            use_gpu: Si True, utilise le GPU si disponible
        
        Returns:
            Tuple (train_loader, val_loader, test_loader)
        """
        # Créer une instance du factory
        factory = cls(use_gpu=use_gpu)
        
        batch_size = batch_size or Config.VIDEO.BATCH_SIZE
        num_workers = num_workers or Config.VIDEO.NUM_WORKERS
        
        # Charger les données
        if combine_datasets or dataset_name == 'all':
            factory.logger.info("Chargement de tous les datasets combinés...")
            fer_imgs, fer_labels = factory._load_fer2013_data()
            aff_imgs, aff_labels = factory._load_affectnet_data()
            ck_imgs, ck_labels = factory._load_ckplus_data()
            
            all_images = fer_imgs + aff_imgs + ck_imgs
            all_labels = fer_labels + aff_labels + ck_labels
        else:
            # Charger un seul dataset
            if dataset_name == 'fer2013':
                all_images, all_labels = factory._load_fer2013_data()
            elif dataset_name == 'affectnet':
                all_images, all_labels = factory._load_affectnet_data()
            elif dataset_name == 'ckplus':
                all_images, all_labels = factory._load_ckplus_data()
            else:
                raise ValueError(f"Dataset inconnu: {dataset_name}")
        
        if len(all_images) == 0:
            raise ValueError(f"Aucune image chargée pour {dataset_name}")
        
        # Créer les splits train/val/test
        factory.logger.info(f"Création des splits (train/val/test)...")
        
        # D'abord séparer test
        train_val_imgs, test_imgs, train_val_labels, test_labels = train_test_split(
            all_images,
            all_labels,
            test_size=Config.VIDEO.TEST_RATIO,
            random_state=Config.RANDOM_SEED,
            stratify=all_labels
        )
        
        # Ensuite séparer train/val
        val_ratio_adjusted = Config.VIDEO.VAL_RATIO / (1 - Config.VIDEO.TEST_RATIO)
        train_imgs, val_imgs, train_labels, val_labels = train_test_split(
            train_val_imgs,
            train_val_labels,
            test_size=val_ratio_adjusted,
            random_state=Config.RANDOM_SEED,
            stratify=train_val_labels
        )
        
        factory.logger.info(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
        
        # Créer les datasets
        train_dataset = EmotionDataset(
            train_imgs,
            train_labels,
            transform=factory._get_transforms('train', use_augmentation=use_augmentation)
        )
        
        val_dataset = EmotionDataset(
            val_imgs,
            val_labels,
            transform=factory._get_transforms('val')
        )
        
        test_dataset = EmotionDataset(
            test_imgs,
            test_labels,
            transform=factory._get_transforms('test')
        )
        
        # Afficher la distribution des classes
        factory.logger.info("\nDistribution des classes (train):")
        for class_name, count in train_dataset.get_class_distribution().items():
            factory.logger.info(f"  {class_name}: {count}")
        
        # Créer le sampler équilibré si demandé
        train_sampler = None
        if balanced_sampling:
            factory.logger.info("Utilisation d'un échantillonnage équilibré")
            class_counts = Counter(train_labels)
            class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
            sample_weights = [class_weights[label] for label in train_labels]
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
        
        # Créer les DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=(factory.device.type == 'cuda'),
            persistent_workers=(num_workers > 0)
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(factory.device.type == 'cuda'),
            persistent_workers=(num_workers > 0)
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(factory.device.type == 'cuda'),
            persistent_workers=(num_workers > 0)
        )
        
        factory.logger.info(f"\n✅ DataLoaders créés avec succès!")
        factory.logger.info(f"   Batch size: {batch_size}")
        factory.logger.info(f"   Num workers: {num_workers}")
        factory.logger.info(f"   Augmentation: {use_augmentation}")
        factory.logger.info(f"   Balanced sampling: {balanced_sampling}")
        
        return train_loader, val_loader, test_loader


def main():
    """Fonction de test."""
    factory = VideoDataLoaderFactory()
    
    # Créer les dataloaders pour FER-2013
    dataloaders = factory.create_dataloaders(
        dataset_name='fer2013',
        batch_size=32,
        use_augmentation=True,
        balanced_sampling=False
    )
    
    # Tester le chargement d'un batch
    train_loader = dataloaders['train']
    images, labels = next(iter(train_loader))
    
    print(f"\nTest du DataLoader:")
    print(f"  Forme du batch d'images: {images.shape}")
    print(f"  Forme du batch de labels: {labels.shape}")
    print(f"  Device: {images.device}")
    print(f"  Min pixel: {images.min():.3f}, Max pixel: {images.max():.3f}")


if __name__ == "__main__":
    main()
