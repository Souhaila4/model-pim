# Soft Skills Evaluation System
## Plateforme "Tunisian Arena of Coders"

Système d'évaluation IA pour analyser les soft skills de développeurs durant des hackathons en ligne.

---

## 📋 Vue d'ensemble du projet

- **Objectif**: Évaluer automatiquement les soft skills (esprit d'équipe, communication, leadership, gestion du stress) durant des hackathons
- **Timeline**: 10 semaines pour MVP complet (IA + Blockchain)
- **Stack**: Python (IA), NestJS (backend), Next.js + Flutter (frontend), Ethereum/Polygon (blockchain)

---

## 📊 Datasets disponibles

### Vidéo - Émotions Faciales
- **FER-2013**: 35,887 images (7 émotions)
- **AffectNet**: 50,525 images (format YOLO)
- **CK+**: 1,962 images

### Audio - Émotions Vocales
- **RAVDESS**: 1,440 fichiers audio (24 acteurs, 8 émotions)

**Total**: 89,814 fichiers, ~872 MB

---

## 🚀 Installation

### 1. Prérequis
- Python 3.11+
- pip
- (Optionnel) GPU CUDA pour accélération

### 2. Installer les dépendances

```powershell
# Créer un environnement virtuel (recommandé)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Installer les packages
pip install -r requirements.txt
```

### 3. Vérifier l'installation

```powershell
python src/data_preparation/validate_data.py --quick
```

---

## 📁 Structure du projet

```
model-pim/
├── datasets/                   # Datasets (89,814 fichiers)
│   ├── video/
│   │   ├── fer2013/           # 35,887 images
│   │   ├── affectnet/         # 50,525 images
│   │   └── ckplus/            # 1,962 images
│   └── audio/
│       └── ravdess/           # 1,440 fichiers audio
│
├── src/
│   ├── data_preparation/      # Scripts de préparation des données
│   │   ├── clean_datasets.py          # Nettoyage et validation
│   │   ├── video_dataloader.py        # DataLoader vidéo PyTorch
│   │   ├── audio_preprocessor.py      # Préprocesseur audio
│   │   └── validate_data.py           # Script de validation
│   │
│   └── utils/                 # Utilitaires communs
│       ├── config.py                  # Configuration centralisée
│       └── logger.py                  # Logging
│
├── models/                    # Modèles entraînés (à créer)
├── logs/                      # Logs d'exécution
├── outputs/                   # Sorties (rapports, cache, etc.)
│
├── requirements.txt           # Dépendances Python
└── README.md                  # Ce fichier
```

---

## 🔧 Utilisation

### 1. Nettoyer les datasets

Vérifie l'intégrité de tous les fichiers et génère un rapport détaillé:

```powershell
python src/data_preparation/clean_datasets.py
```

**Sortie**: Rapport JSON dans `outputs/cleaning_reports/`

### 2. Créer des DataLoaders vidéo

```python
from src.data_preparation import VideoDataLoaderFactory

# Créer la factory
factory = VideoDataLoaderFactory()

# Créer les dataloaders pour FER-2013
dataloaders = factory.create_dataloaders(
    dataset_name='fer2013',
    batch_size=64,
    use_augmentation=True,
    balanced_sampling=False
)

# Utiliser les dataloaders
for images, labels in dataloaders['train']:
    # Votre code d'entraînement
    pass
```

**Options disponibles**:
- `dataset_name`: `'fer2013'`, `'affectnet'`, `'ckplus'`, ou `'all'`
- `batch_size`: Taille des batchs (défaut: 64)
- `use_augmentation`: Data augmentation (rotation, flip, etc.)
- `balanced_sampling`: Échantillonnage équilibré des classes

### 3. Créer des DataLoaders audio

```python
from src.data_preparation import AudioDataLoaderFactory

# Créer la factory
factory = AudioDataLoaderFactory()

# Créer les dataloaders RAVDESS
dataloaders = factory.create_dataloaders(
    batch_size=32,
    feature_type='mfcc',
    precompute_features=True,
    cache_dir=Path('outputs/cache')
)

# Utiliser les dataloaders
for features, labels in dataloaders['train']:
    # Votre code d'entraînement
    pass
```

**Options disponibles**:
- `feature_type`: `'mfcc'` ou `'mel_spectrogram'`
- `precompute_features`: Précalculer toutes les features (plus rapide)
- `cache_dir`: Dossier pour le cache des features

### 4. Valider le pipeline complet

```powershell
# Validation complète (intégrité + dataloaders + performance)
python src/data_preparation/validate_data.py

# Validation rapide
python src/data_preparation/validate_data.py --quick

# Vérifier uniquement l'intégrité des datasets
python src/data_preparation/validate_data.py --integrity-only
```

---

## ⚙️ Configuration

Toute la configuration est centralisée dans [`src/utils/config.py`](src/utils/config.py):

```python
from src.utils import Config

# Accéder à la configuration
print(Config.VIDEO.IMAGE_SIZE)          # (48, 48)
print(Config.AUDIO.SAMPLE_RATE)         # 16000
print(Config.VIDEO.EMOTION_CLASSES)     # ['angry', 'disgust', ...]
```

**Paramètres modifiables**:
- Taille des images
- Normalisation (ImageNet ou custom)
- Taux d'échantillonnage audio
- Nombre de coefficients MFCC
- Splits train/val/test
- Batch size, num workers, etc.

---

## 📝 Features principales

### 1. Nettoyage des datasets ([clean_datasets.py](src/data_preparation/clean_datasets.py))
- ✅ Vérification de l'intégrité des fichiers
- ✅ Détection des images/audios corrompus
- ✅ Rapports détaillés en JSON
- ✅ Logging avec progression
- ✅ Distribution par classe

### 2. DataLoader vidéo ([video_dataloader.py](src/data_preparation/video_dataloader.py))
- ✅ Support FER-2013, AffectNet, CK+
- ✅ Data augmentation (rotation, flip, color jitter, etc.)
- ✅ Normalisation ImageNet
- ✅ Splits stratifiés train/val/test
- ✅ Échantillonnage équilibré optionnel
- ✅ Compatible GPU (pin_memory)
- ✅ Combinaison de plusieurs datasets

### 3. Préprocesseur audio ([audio_preprocessor.py](src/data_preparation/audio_preprocessor.py))
- ✅ Extraction MFCC
- ✅ Extraction Mel-spectrogramme
- ✅ Parsing automatique des fichiers RAVDESS
- ✅ Précalcul des features avec cache
- ✅ Normalisation et padding
- ✅ Visualisation des features

### 4. Validation ([validate_data.py](src/data_preparation/validate_data.py))
- ✅ Vérification de l'intégrité
- ✅ Test des dataloaders
- ✅ Benchmark de performance
- ✅ Rapports détaillés

---

## 🎯 Prochaines étapes (Semaines 2-10)

### Semaine 2-3: Entraînement des modèles vidéo
- [ ] Fine-tuning ResNet/EfficientNet pour FER-2013
- [ ] Modèle de détection d'engagement
- [ ] Calcul du temps de parole

### Semaine 4-5: Entraînement des modèles audio
- [ ] Transcription avec Whisper
- [ ] Modèle d'analyse émotionnelle vocale
- [ ] Extraction de features NLP

### Semaine 6-7: Module de scoring
- [ ] Agrégation des métriques
- [ ] Calcul des scores par soft skill
- [ ] Génération de rapports

### API Émotions (FastAPI - port 8001)
- **Modèle vidéo** : DeepFace (détection d'émotions faciales, ~70%+ de précision)
- **Modèle audio** : RAVDESS (conservé)
- Endpoints : `/predict/image`, `/predict/audio`, `/predict/webcam`, `/predict/video`
- Interface de test : http://localhost:8001/test

```powershell
python api_emotion.py
# Puis ouvrir http://localhost:8001/docs ou http://localhost:8001/test
```

### RÉSULTATS DÉTAILLÉS (format API image/webcam)

Réponse JSON pour `/predict/image` et `/predict/webcam` :

```json
{
  "emotion": "happy",
  "confidence": 0.85,
  "all_emotions": {
    "angry": 0.02,
    "disgust": 0.01,
    "fear": 0.03,
    "happy": 0.85,
    "sad": 0.04,
    "surprise": 0.02,
    "neutral": 0.03
  },
  "model": "deepface"
}
```

**7 émotions détectées** : angry, disgust, fear, happy, sad, surprise, neutral.

### Analyse Webcam en Temps Réel

Script standalone pour lancer la webcam avec DeepFace :

```powershell
python webcam_emotion.py
```

- **Raccourcis** : Q (quitter), S (sauvegarder une capture), E (afficher/masquer les barres d'émotions)
- **Captures** : enregistrées dans `./captures/`
- **Log** : `./logs/emotion_log.csv` (timestamp, emotion, confidence)
- **Configuration** : détecteur OpenCV, analyse 1 frame sur 3 pour la fluidité

### Semaine 8-9: Intégration
- [x] API REST avec FastAPI
- [x] Pipeline temps réel (webcam)
- [ ] Tests end-to-end

### Semaine 10: Déploiement
- [ ] Containerisation Docker
- [ ] Déploiement cloud
- [ ] Documentation finale

---

## 🐛 Troubleshooting

### Erreur: "No module named 'src'"
```powershell
# Ajouter le dossier au PYTHONPATH
$env:PYTHONPATH = "C:\Users\User\Desktop\model-pim"
```

### Erreur: "num_workers > 0" sur Windows
```python
# Utiliser num_workers=0 sur Windows
dataloaders = factory.create_dataloaders(num_workers=0)
```

### Librosa lent
```powershell
# Installer numba pour accélération
pip install numba
```

### GPU non détecté
```python
import torch
print(torch.cuda.is_available())  # Doit retourner True
print(torch.cuda.get_device_name(0))  # Nom du GPU
```

---

## 📚 Ressources

### Datasets
- [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013)
- [AffectNet](http://mohammadmahoor.com/affectnet/)
- [CK+](https://www.kaggle.com/datasets/shawon10/ckplus)
- [RAVDESS](https://zenodo.org/record/1188976)

### Documentation
- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [librosa](https://librosa.org/doc/latest/index.html)
- [scikit-learn](https://scikit-learn.org/stable/)

---

## 📧 Contact

Pour toute question sur ce projet, consultez la documentation ou les logs dans `logs/`.

---

## 📄 Licence

Ce projet est développé dans le cadre de la plateforme "Tunisian Arena of Coders".
