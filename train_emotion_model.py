"""
Script d'entraînement pour le modèle de détection d'émotions faciales.

Usage:
    python train_emotion_model.py --epochs 30 --batch-size 64
"""
import sys
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

sys.path.append(str(Path(__file__).parent))

from src.data_preparation import VideoDataLoaderFactory
from src.models import create_model
from src.training import Trainer
from src.utils import Config, setup_logger


def parse_args():
    """Parse les arguments de ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraîner un modèle d'émotions faciales")
    
    parser.add_argument('--dataset', type=str, default='fer2013',
                      choices=['fer2013', 'affectnet', 'ckplus', 'all'],
                      help='Dataset à utiliser')
    
    parser.add_argument('--model', type=str, default='resnet18',
                      choices=['resnet18', 'lightweight'],
                      help='Type de modèle')
    
    parser.add_argument('--epochs', type=int, default=30,
                      help='Nombre d\'epochs')
    
    parser.add_argument('--batch-size', type=int, default=64,
                      help='Taille des batchs')
    
    parser.add_argument('--lr', type=float, default=0.001,
                      help='Learning rate')
    
    parser.add_argument('--num-workers', type=int, default=0,
                      help='Nombre de workers (0 pour Windows)')
    
    parser.add_argument('--balanced', action='store_true',
                      help='Utiliser échantillonnage équilibré')
    
    parser.add_argument('--no-augmentation', action='store_true',
                      help='Désactiver la data augmentation')
    
    parser.add_argument('--freeze-backbone', action='store_true',
                      help='Geler le backbone (fine-tuning)')
    
    parser.add_argument('--resume', type=str, default=None,
                      help='Chemin vers un checkpoint pour reprendre')
    
    return parser.parse_args()


def main():
    """Fonction principale."""
    args = parse_args()
    
    logger = setup_logger("TrainScript", "train_emotion")
    
    logger.info("="*80)
    logger.info("CONFIGURATION DE L'ENTRAÎNEMENT")
    logger.info("="*80)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Modèle: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Balanced sampling: {args.balanced}")
    logger.info(f"Augmentation: {not args.no_augmentation}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Créer les DataLoaders
    logger.info("\n📊 Création des DataLoaders...")
    factory = VideoDataLoaderFactory(use_gpu=torch.cuda.is_available())
    
    dataloaders = factory.create_dataloaders(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_augmentation=not args.no_augmentation,
        balanced_sampling=args.balanced
    )
    
    train_loader, val_loader, test_loader = dataloaders
    
    # Créer le modèle
    logger.info("\n🧠 Création du modèle...")
    model = create_model(
        model_type=args.model,
        num_classes=Config.VIDEO.NUM_CLASSES,
        pretrained=True,
        dropout=0.5
    )
    
    # Geler le backbone si demandé
    if args.freeze_backbone and hasattr(model, 'freeze_backbone'):
        logger.info("❄️  Backbone gelé (fine-tuning mode)")
        model.freeze_backbone()
    
    # Afficher le nombre de paramètres
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Paramètres totaux: {total_params:,}")
    logger.info(f"Paramètres entraînables: {trainable_params:,}")
    
    # Loss et optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Scheduler
    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Créer le Trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        model_name=f"{args.dataset}_{args.model}",
        scheduler=scheduler
    )
    
    # Reprendre depuis un checkpoint si spécifié
    if args.resume:
        logger.info(f"📂 Reprise depuis: {args.resume}")
        trainer.load_checkpoint(Path(args.resume))
    
    # Lancer l'entraînement
    logger.info("\n🚀 Début de l'entraînement...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        save_every=5
    )
    
    logger.info("\n✅ Entraînement terminé!")
    logger.info(f"Meilleur modèle: {trainer.best_model_path}")
    logger.info(f"Meilleure précision: {trainer.best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
