# Guide de démarrage rapide

## 🚀 Quick Start

### 1. Installation (2 minutes)

```powershell
# Créer l'environnement virtuel
python -m venv venv
.\venv\Scripts\Activate.ps1

# Installer les dépendances
pip install -r requirements.txt
```

### 2. Validation rapide (30 secondes)

```powershell
# Vérifier que tout fonctionne
python src/data_preparation/validate_data.py --quick
```

### 3. Premier test (1 minute)

```python
# test_dataloader.py
from src.data_preparation import VideoDataLoaderFactory

factory = VideoDataLoaderFactory()
dataloaders = factory.create_dataloaders('fer2013', batch_size=32)

# Charger un batch
images, labels = next(iter(dataloaders['train']))
print(f"Images: {images.shape}")
print(f"Labels: {labels.shape}")
```

---

## 📊 Scripts principaux

### Nettoyage des données
```powershell
python src/data_preparation/clean_datasets.py
```

### Validation complète
```powershell
python src/data_preparation/validate_data.py
```

---

## 🎓 Exemples d'utilisation

### Vidéo - Entraînement simple

```python
from src.data_preparation import VideoDataLoaderFactory
import torch.nn as nn
import torch.optim as optim

# DataLoaders
factory = VideoDataLoaderFactory()
dataloaders = factory.create_dataloaders(
    dataset_name='fer2013',
    batch_size=64,
    use_augmentation=True
)

# Modèle simple (à remplacer par votre modèle)
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3*224*224, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 7)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

# Boucle d'entraînement
for epoch in range(10):
    for images, labels in dataloaders['train']:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

### Audio - Extraction de features

```python
from src.data_preparation import AudioDataLoaderFactory
from pathlib import Path

factory = AudioDataLoaderFactory()

# Avec précalcul des features (recommandé)
dataloaders = factory.create_dataloaders(
    batch_size=32,
    feature_type='mfcc',
    precompute_features=True,
    cache_dir=Path('outputs/cache')
)

# Utilisation
for features, labels in dataloaders['train']:
    print(f"Features shape: {features.shape}")  # (batch, 1, 40, time_steps)
    print(f"Labels shape: {labels.shape}")      # (batch,)
    break
```

---

## ⚡ Conseils de performance

1. **Utilisez le précalcul** pour les features audio (gain de temps énorme)
2. **num_workers=0** sur Windows pour éviter les problèmes
3. **pin_memory=True** si vous avez un GPU
4. **Utilisez le cache** pour les features (voir audio_preprocessor.py)

---

## 🐛 Problèmes courants

**Problème**: "RuntimeError: DataLoader worker exited unexpectedly"
**Solution**: Utiliser `num_workers=0`

**Problème**: "Out of memory"
**Solution**: Réduire le `batch_size`

**Problème**: Chargement audio lent
**Solution**: Utiliser `precompute_features=True`

---

Bon coding! 🎯
