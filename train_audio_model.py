"""
Script d'entraînement pour le modèle de reconnaissance d'émotions audio (RAVDESS).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from tqdm import tqdm

from src.utils.config import Config, MODELS_DIR
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class RAVDESSDataset(Dataset):
    """Dataset pour RAVDESS audio."""
    
    def __init__(self, audio_files, labels, sr=22050, duration=3):
        self.audio_files = audio_files
        self.labels = labels
        self.sr = sr
        self.duration = duration
        self.max_len = sr * duration
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        # Charger l'audio
        audio_path = self.audio_files[idx]
        y, sr = librosa.load(audio_path, sr=self.sr, duration=self.duration)
        
        # Padding/Truncation
        if len(y) < self.max_len:
            y = np.pad(y, (0, self.max_len - len(y)))
        else:
            y = y[:self.max_len]
        
        # Extraire les MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs = np.mean(mfccs.T, axis=0)
        
        return torch.FloatTensor(mfccs), self.labels[idx]


class AudioEmotionModel(nn.Module):
    """Modèle simple pour classification audio."""
    
    def __init__(self, input_size=40, num_classes=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.fc(x)


def load_ravdess_data():
    """Charge les données RAVDESS."""
    ravdess_path = Config.AUDIO.RAVDESS_DIR
    
    audio_files = []
    labels = []
    
    # RAVDESS format: 03-01-{emotion}-01-01-01-01.wav
    # Emotions: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
    emotion_map = {
        '01': 4,  # neutral -> neutral (4)
        '02': 4,  # calm -> neutral (4)
        '03': 3,  # happy -> happy (3)
        '04': 5,  # sad -> sad (5)
        '05': 0,  # angry -> angry (0)
        '06': 2,  # fearful -> fear (2)
        '07': 1,  # disgust -> disgust (1)
        '08': 6   # surprised -> surprise (6)
    }
    
    for actor_dir in sorted(ravdess_path.glob('Actor_*')):
        for audio_file in actor_dir.glob('*.wav'):
            # Extraire l'émotion du nom du fichier
            parts = audio_file.stem.split('-')
            if len(parts) >= 3:
                emotion_code = parts[2]
                if emotion_code in emotion_map:
                    audio_files.append(audio_file)
                    labels.append(emotion_map[emotion_code])
    
    logger.info(f"RAVDESS: {len(audio_files)} fichiers audio chargés")
    return audio_files, labels


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Entraîne le modèle pour une epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        pbar.set_postfix({'loss': f"{loss.item():.3f}", 'acc': f"{100.*correct/total:.1f}"})
    
    return running_loss / len(dataloader), 100. * correct / total


def validate(model, dataloader, criterion, device):
    """Valide le modèle."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Validation"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return running_loss / len(dataloader), 100. * correct / total


def main():
    parser = argparse.ArgumentParser(description='Train audio emotion model')
    parser.add_argument('--epochs', type=int, default=50, help='Nombre d\'epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Taille du batch')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--resume', type=str, default=None, help='Chemin du checkpoint pour reprendre')
    parser.add_argument('--start-epoch', type=int, default=1, help='Epoch de départ')
    args = parser.parse_args()
    
    logger.info("="*80)
    logger.info("ENTRAÎNEMENT MODÈLE AUDIO - RAVDESS")
    logger.info("="*80)
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Charger les données
    logger.info("\n📊 Chargement des données RAVDESS...")
    audio_files, labels = load_ravdess_data()
    
    # Split train/val
    from sklearn.model_selection import train_test_split
    train_files, val_files, train_labels, val_labels = train_test_split(
        audio_files, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    logger.info(f"Train: {len(train_files)} fichiers")
    logger.info(f"Val: {len(val_files)} fichiers")
    
    # Datasets
    train_dataset = RAVDESSDataset(train_files, train_labels)
    val_dataset = RAVDESSDataset(val_files, val_labels)
    
    # DataLoaders (num_workers=0 pour Windows)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Modèle
    logger.info("\n🧠 Création du modèle...")
    model = AudioEmotionModel(input_size=40, num_classes=7).to(device)
    logger.info(f"Paramètres: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss et optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Reprendre depuis un checkpoint si spécifié
    start_epoch = args.start_epoch
    best_acc = 0.0
    
    if args.resume:
        logger.info(f"\n📂 Chargement du checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'val_acc' in checkpoint:
                best_acc = checkpoint['val_acc']
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
            logger.info(f"✅ Checkpoint chargé - Reprise depuis epoch {start_epoch}, best_acc: {best_acc:.2f}%")
        else:
            model.load_state_dict(checkpoint)
            logger.info("✅ Modèle chargé")
    
    # Entraînement
    logger.info(f"\n🚀 Début de l'entraînement (epochs {start_epoch} → {args.epochs})...")
    
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f"\n{'='*80}")
        logger.info(f"Epoch {epoch}/{args.epochs}")
        logger.info(f"{'='*80}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Sauvegarder le meilleur modèle
        if val_acc > best_acc:
            best_acc = val_acc
            model_path = MODELS_DIR / 'ravdess_audio_best.pth'
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'train_loss': train_loss
            }
            torch.save(checkpoint, model_path)
            logger.info(f"✅ Nouveau meilleur modèle sauvegardé: {model_path}")
        
        # Sauvegarder un checkpoint tous les 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = MODELS_DIR / f'ravdess_audio_epoch_{epoch}.pth'
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'train_loss': train_loss
            }
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"💾 Checkpoint sauvegardé: {checkpoint_path}")
    
    logger.info("\n" + "="*80)
    logger.info("ENTRAÎNEMENT TERMINÉ")
    logger.info("="*80)
    logger.info(f"Meilleure précision validation: {best_acc:.2f}%")
    logger.info(f"Modèle sauvegardé: {MODELS_DIR / 'ravdess_audio_best.pth'}")


if __name__ == "__main__":
    main()
