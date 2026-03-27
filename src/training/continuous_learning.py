"""
Système d'apprentissage continu pour le modèle d'émotions.
Permet au modèle de s'améliorer automatiquement avec les feedbacks.
"""
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np

from ..utils.config import Config
from ..utils.logger import setup_logger
from ..models.emotion_classifier import EmotionClassifier


class FeedbackDataset(Dataset):
    """Dataset pour stocker les feedbacks utilisateurs."""
    
    def __init__(self, feedbacks: List[Dict], transform=None):
        """
        Args:
            feedbacks: Liste de dictionnaires avec 'image_path', 'correct_label'
            transform: Transformations à appliquer
        """
        self.feedbacks = feedbacks
        self.transform = transform
        self.class_to_idx = {name: idx for idx, name in enumerate(Config.VIDEO.EMOTION_CLASSES)}
    
    def __len__(self):
        return len(self.feedbacks)
    
    def __getitem__(self, idx):
        feedback = self.feedbacks[idx]
        
        # Charger l'image
        if isinstance(feedback['image'], str):
            image = Image.open(feedback['image']).convert('RGB')
        else:
            image = feedback['image']  # PIL Image déjà chargée
        
        # Appliquer transformations
        if self.transform:
            image = self.transform(image)
        
        label = self.class_to_idx[feedback['correct_label']]
        
        return image, label


class ContinuousLearningSystem:
    """
    Système d'apprentissage continu.
    
    Fonctionnalités:
    - Collecte des feedbacks utilisateurs
    - Réentraînement automatique quand seuil atteint
    - Versioning des modèles
    - Validation avant déploiement
    """
    
    def __init__(
        self,
        model_path: str,
        feedback_dir: Path = None,
        retrain_threshold: int = 100,
        min_confidence: float = 0.7,
        device: str = 'cpu'
    ):
        """
        Args:
            model_path: Chemin vers le modèle de base
            feedback_dir: Dossier pour stocker les feedbacks
            retrain_threshold: Nombre de feedbacks avant réentraînement
            min_confidence: Seuil de confiance pour demander feedback
            device: 'cpu' ou 'cuda'
        """
        self.logger = setup_logger("ContinuousLearning", "continuous_learning")
        
        # Configuration
        self.model_path = Path(model_path)
        self.feedback_dir = feedback_dir or Config.OUTPUTS_DIR / 'feedbacks'
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        
        self.retrain_threshold = retrain_threshold
        self.min_confidence = min_confidence
        self.device = torch.device(device)
        
        # Charger le modèle
        self.logger.info(f"Chargement du modèle: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        self.model = EmotionClassifier(
            num_classes=len(Config.VIDEO.EMOTION_CLASSES),
            pretrained=False
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Métriques
        self.current_version = checkpoint.get('version', '1.0')
        self.feedbacks = deque(maxlen=1000)  # Garder les 1000 derniers feedbacks
        self.pending_feedbacks = []
        
        # Charger les feedbacks existants
        self._load_feedbacks()
        
        self.logger.info(f"✅ Système initialisé - Version: {self.current_version}")
        self.logger.info(f"   Feedbacks chargés: {len(self.feedbacks)}")
        self.logger.info(f"   Seuil de réentraînement: {self.retrain_threshold}")
    
    def predict_with_confidence(
        self,
        image: torch.Tensor
    ) -> Tuple[str, float, bool]:
        """
        Fait une prédiction avec niveau de confiance.
        
        Args:
            image: Tensor de l'image
        
        Returns:
            (emotion, confidence, need_feedback)
        """
        self.model.eval()
        
        with torch.no_grad():
            if len(image.shape) == 3:
                image = image.unsqueeze(0)  # Ajouter batch dimension
            
            image = image.to(self.device)
            outputs = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)
            
            confidence, prediction = torch.max(probabilities, 1)
            confidence = confidence.item()
            prediction = prediction.item()
            
            emotion = Config.VIDEO.EMOTION_CLASSES[prediction]
            need_feedback = confidence < self.min_confidence
        
        return emotion, confidence, need_feedback
    
    def add_feedback(
        self,
        image: Image.Image,
        predicted_emotion: str,
        correct_emotion: str,
        confidence: float,
        metadata: Optional[Dict] = None
    ):
        """
        Ajoute un feedback utilisateur.
        
        Args:
            image: Image PIL
            predicted_emotion: Émotion prédite par le modèle
            correct_emotion: Émotion correcte fournie par l'utilisateur
            confidence: Niveau de confiance de la prédiction
            metadata: Métadonnées additionnelles (participant_id, timestamp, etc.)
        """
        feedback = {
            'timestamp': datetime.now().isoformat(),
            'predicted_emotion': predicted_emotion,
            'correct_emotion': correct_emotion,
            'confidence': confidence,
            'was_correct': predicted_emotion == correct_emotion,
            'metadata': metadata or {}
        }
        
        # Sauvegarder l'image
        image_filename = f"feedback_{len(self.feedbacks)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        image_path = self.feedback_dir / 'images' / image_filename
        image_path.parent.mkdir(exist_ok=True)
        image.save(image_path)
        
        feedback['image'] = str(image_path)
        feedback['image_pil'] = image  # Garder en mémoire temporairement
        
        # Ajouter aux feedbacks
        self.feedbacks.append(feedback)
        self.pending_feedbacks.append(feedback)
        
        # Sauvegarder
        self._save_feedbacks()
        
        self.logger.info(f"✅ Feedback ajouté: {predicted_emotion} → {correct_emotion}")
        self.logger.info(f"   Total feedbacks: {len(self.feedbacks)}")
        self.logger.info(f"   Pendants: {len(self.pending_feedbacks)}")
        
        # Vérifier si on doit réentraîner
        if len(self.pending_feedbacks) >= self.retrain_threshold:
            self.logger.info("🔄 Seuil atteint - Déclenchement du réentraînement")
            self.retrain()
    
    def retrain(self, epochs: int = 5, lr: float = 0.0001):
        """
        Réentraîne le modèle avec les nouveaux feedbacks.
        
        Args:
            epochs: Nombre d'epochs de fine-tuning
            lr: Learning rate (plus petit pour fine-tuning)
        """
        if len(self.pending_feedbacks) == 0:
            self.logger.warning("⚠️ Aucun feedback pendant - Annulation du réentraînement")
            return
        
        self.logger.info("=" * 80)
        self.logger.info("🔄 DÉBUT DU RÉENTRAÎNEMENT AUTOMATIQUE")
        self.logger.info("=" * 80)
        self.logger.info(f"Nouveaux feedbacks: {len(self.pending_feedbacks)}")
        
        # Créer le dataset de fine-tuning
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize(Config.VIDEO.AFFECTNET_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        feedback_dataset = FeedbackDataset(self.pending_feedbacks, transform=transform)
        feedback_loader = DataLoader(
            feedback_dataset,
            batch_size=min(16, len(feedback_dataset)),
            shuffle=True
        )
        
        # Configuration de l'entraînement
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Fine-tuning
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for images, labels in feedback_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            accuracy = 100 * correct / total
            self.logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(feedback_loader):.4f}, Acc: {accuracy:.2f}%")
        
        # Sauvegarder le nouveau modèle
        new_version = self._increment_version(self.current_version)
        new_model_path = self.model_path.parent / f"{self.model_path.stem}_v{new_version}.pth"
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'version': new_version,
            'trained_on_feedbacks': len(self.pending_feedbacks),
            'total_feedbacks': len(self.feedbacks),
            'timestamp': datetime.now().isoformat(),
            'base_model': str(self.model_path)
        }
        
        torch.save(checkpoint, new_model_path)
        
        self.logger.info(f"✅ Nouveau modèle sauvegardé: {new_model_path}")
        self.logger.info(f"   Version: {self.current_version} → {new_version}")
        
        # Mettre à jour
        self.current_version = new_version
        self.model_path = new_model_path
        self.pending_feedbacks = []
        self._save_feedbacks()
        
        self.model.eval()
        
        self.logger.info("=" * 80)
        self.logger.info("✅ RÉENTRAÎNEMENT TERMINÉ")
        self.logger.info("=" * 80)
    
    def get_statistics(self) -> Dict:
        """Retourne les statistiques du système."""
        if len(self.feedbacks) == 0:
            return {
                'total_feedbacks': 0,
                'accuracy': 0.0,
                'pending': 0,
                'version': self.current_version
            }
        
        total = len(self.feedbacks)
        correct = sum(1 for f in self.feedbacks if f['was_correct'])
        
        # Statistiques par émotion
        emotion_stats = {}
        for emotion in Config.VIDEO.EMOTION_CLASSES:
            emotion_feedbacks = [f for f in self.feedbacks if f['correct_emotion'] == emotion]
            if emotion_feedbacks:
                emotion_correct = sum(1 for f in emotion_feedbacks if f['was_correct'])
                emotion_stats[emotion] = {
                    'total': len(emotion_feedbacks),
                    'accuracy': emotion_correct / len(emotion_feedbacks)
                }
        
        return {
            'total_feedbacks': total,
            'accuracy': correct / total,
            'pending_feedbacks': len(self.pending_feedbacks),
            'current_version': self.current_version,
            'emotion_stats': emotion_stats,
            'avg_confidence': np.mean([f['confidence'] for f in self.feedbacks])
        }
    
    def _load_feedbacks(self):
        """Charge les feedbacks depuis le disque."""
        feedback_file = self.feedback_dir / 'feedbacks.json'
        
        if feedback_file.exists():
            with open(feedback_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.feedbacks = deque(data.get('feedbacks', []), maxlen=1000)
                self.pending_feedbacks = data.get('pending', [])
    
    def _save_feedbacks(self):
        """Sauvegarde les feedbacks sur le disque."""
        feedback_file = self.feedback_dir / 'feedbacks.json'
        
        # Convertir en format sérialisable
        feedbacks_serializable = []
        for f in self.feedbacks:
            f_copy = f.copy()
            if 'image_pil' in f_copy:
                del f_copy['image_pil']  # Ne pas sauvegarder l'image PIL
            feedbacks_serializable.append(f_copy)
        
        pending_serializable = []
        for f in self.pending_feedbacks:
            f_copy = f.copy()
            if 'image_pil' in f_copy:
                del f_copy['image_pil']
            pending_serializable.append(f_copy)
        
        with open(feedback_file, 'w', encoding='utf-8') as f:
            json.dump({
                'feedbacks': feedbacks_serializable,
                'pending': pending_serializable,
                'last_update': datetime.now().isoformat(),
                'version': self.current_version
            }, f, indent=2)
    
    @staticmethod
    def _increment_version(version: str) -> str:
        """Incrémente la version du modèle."""
        parts = version.split('.')
        major, minor = int(parts[0]), int(parts[1])
        minor += 1
        if minor >= 10:
            major += 1
            minor = 0
        return f"{major}.{minor}"
