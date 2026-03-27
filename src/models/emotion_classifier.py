"""
Modèle de classification d'émotions faciales avec Transfer Learning.
Utilise ResNet18 pré-entraîné sur ImageNet.
"""
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights
from typing import Optional


class EmotionClassifier(nn.Module):
    """Classificateur d'émotions basé sur ResNet18."""
    
    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        """
        Initialise le modèle.
        
        Args:
            num_classes: Nombre de classes d'émotions
            pretrained: Utiliser les poids pré-entraînés
            dropout: Taux de dropout
        """
        super(EmotionClassifier, self).__init__()
        
        # Charger ResNet18 (weights au lieu de pretrained, dépréciation torchvision 0.13+)
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        
        # Récupérer le nombre de features
        num_features = self.backbone.fc.in_features
        
        # Remplacer la dernière couche
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        """Forward pass."""
        return self.backbone(x)
    
    def freeze_backbone(self):
        """Gèle les couches du backbone pour fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Dégeler seulement la dernière couche
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
    
    def unfreeze_backbone(self):
        """Dégèle tout le modèle."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class LightweightEmotionClassifier(nn.Module):
    """Modèle CNN léger pour émotions (si ResNet trop lourd)."""
    
    def __init__(self, num_classes: int = 7, dropout: float = 0.5):
        """
        Initialise le modèle CNN léger.
        
        Args:
            num_classes: Nombre de classes
            dropout: Taux de dropout
        """
        super(LightweightEmotionClassifier, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 512),  # Pour images 224x224
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        """Forward pass."""
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_model(
    model_type: str = 'resnet18',
    num_classes: int = 7,
    pretrained: bool = True,
    dropout: float = 0.5
) -> nn.Module:
    """
    Factory pour créer un modèle.
    
    Args:
        model_type: Type de modèle ('resnet18', 'lightweight')
        num_classes: Nombre de classes
        pretrained: Utiliser poids pré-entraînés
        dropout: Taux de dropout
    
    Returns:
        Modèle PyTorch
    """
    if model_type == 'resnet18':
        return EmotionClassifier(num_classes, pretrained, dropout)
    elif model_type == 'lightweight':
        return LightweightEmotionClassifier(num_classes, dropout)
    else:
        raise ValueError(f"Type de modèle inconnu: {model_type}")


if __name__ == "__main__":
    # Test du modèle
    model = create_model('resnet18', num_classes=7)
    
    # Test forward pass
    x = torch.randn(4, 3, 224, 224)
    y = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Nombre de paramètres: {sum(p.numel() for p in model.parameters()):,}")
