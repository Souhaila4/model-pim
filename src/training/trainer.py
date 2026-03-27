"""
Classe Trainer pour l'entraînement des modèles.
"""
import sys
from pathlib import Path
from typing import Dict, Optional
import time

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import setup_logger
from src.utils.config import MODELS_DIR, LOGS_DIR


class Trainer:
    """Classe pour gérer l'entraînement des modèles."""
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        model_name: str = "emotion_model",
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    ):
        """
        Initialise le trainer.
        
        Args:
            model: Modèle PyTorch
            criterion: Fonction de perte
            optimizer: Optimiseur
            device: Device (cpu ou cuda)
            model_name: Nom du modèle pour sauvegarde
            scheduler: Scheduler de learning rate (optionnel)
        """
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.model_name = model_name
        self.scheduler = scheduler
        
        self.logger = setup_logger("Trainer", f"training_{model_name}")
        
        # Historique
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_path = None
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Entraîne le modèle sur une epoch.
        
        Args:
            train_loader: DataLoader d'entraînement
        
        Returns:
            Dictionnaire de métriques
        """
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Statistiques
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Mise à jour de la barre de progression
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100 * correct / total
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        
        return {'loss': epoch_loss, 'acc': epoch_acc}
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Valide le modèle.
        
        Args:
            val_loader: DataLoader de validation
        
        Returns:
            Dictionnaire de métriques
        """
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        
        return {'loss': epoch_loss, 'acc': epoch_acc}
    
    def save_checkpoint(self, epoch: int, val_acc: float, is_best: bool = False):
        """
        Sauvegarde un checkpoint.
        
        Args:
            epoch: Numéro de l'epoch
            val_acc: Précision de validation
            is_best: Si c'est le meilleur modèle
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Sauvegarder le checkpoint courant
        checkpoint_path = MODELS_DIR / f"{self.model_name}_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Sauvegarder le meilleur modèle
        if is_best:
            best_path = MODELS_DIR / f"{self.model_name}_best.pth"
            torch.save(checkpoint, best_path)
            self.best_model_path = best_path
            self.logger.info(f"✅ Nouveau meilleur modèle sauvegardé: {best_path}")
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_every: int = 5
    ):
        """
        Boucle d'entraînement complète.
        
        Args:
            train_loader: DataLoader d'entraînement
            val_loader: DataLoader de validation
            num_epochs: Nombre d'epochs
            save_every: Sauvegarder tous les N epochs
        """
        self.logger.info("="*80)
        self.logger.info(f"DÉBUT DE L'ENTRAÎNEMENT - {self.model_name}")
        self.logger.info("="*80)
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Nombre d'epochs: {num_epochs}")
        self.logger.info(f"Batch size train: {train_loader.batch_size}")
        self.logger.info(f"Batch size val: {val_loader.batch_size}")
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"Epoch {epoch}/{num_epochs}")
            self.logger.info(f"{'='*80}")
            
            # Entraînement
            train_metrics = self.train_epoch(train_loader)
            
            # Validation
            val_metrics = self.validate(val_loader)
            
            # Scheduler
            if self.scheduler:
                self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']
                self.history['learning_rates'].append(current_lr)
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            # Sauvegarder l'historique
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['acc'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['acc'])
            
            # Logger les résultats
            self.logger.info(
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Acc: {train_metrics['acc']:.2f}%"
            )
            self.logger.info(
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.2f}%"
            )
            self.logger.info(f"Learning Rate: {current_lr:.6f}")
            
            # Sauvegarder le modèle
            is_best = val_metrics['acc'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['acc']
            
            if epoch % save_every == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics['acc'], is_best)
        
        # Fin de l'entraînement
        total_time = time.time() - start_time
        self.logger.info("\n" + "="*80)
        self.logger.info("ENTRAÎNEMENT TERMINÉ")
        self.logger.info("="*80)
        self.logger.info(f"Temps total: {total_time/60:.1f} minutes")
        self.logger.info(f"Meilleure précision validation: {self.best_val_acc:.2f}%")
        self.logger.info(f"Meilleur modèle: {self.best_model_path}")
    
    def load_checkpoint(self, checkpoint_path: Path):
        """
        Charge un checkpoint.
        
        Args:
            checkpoint_path: Chemin vers le checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.history = checkpoint.get('history', self.history)
        
        self.logger.info(f"Checkpoint chargé: {checkpoint_path}")
        self.logger.info(f"Epoch: {checkpoint['epoch']}")
        self.logger.info(f"Val Acc: {checkpoint['val_acc']:.2f}%")
