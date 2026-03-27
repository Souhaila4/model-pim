# Guide de Test — Model PIM (Reconnaissance d'Émotions)

Ce document explique comment tester l'ensemble du projet : tests unitaires, tests d'API, validation des données, test en temps réel (webcam/micro) et test manuel via HTTP.

---

## Table des matières

1. [Prérequis](#1-prérequis)
2. [Installation de l'environnement de test](#2-installation-de-lenvironnement-de-test)
3. [Tests unitaires (pytest)](#3-tests-unitaires-pytest)
4. [Tests de l'API FastAPI — `/predict/image`, `/predict/audio`, `/predict/webcam`](#4-tests-de-lapi-fastapi)
5. [Tests de l'API Flask — Soft Skills](#5-tests-de-lapi-flask--soft-skills)
6. [Tests manuels via HTTP (curl / Postman)](#6-tests-manuels-via-http-curl--postman)
7. [Test en temps réel — Webcam + Micro](#7-test-en-temps-réel--webcam--micro)
8. [Validation des données](#8-validation-des-données)
9. [Test du pipeline d'entraînement](#9-test-du-pipeline-dentraînement)
10. [Résolution des problèmes courants](#10-résolution-des-problèmes-courants)

---

## 1. Prérequis

| Outil | Version minimale | Vérification |
|-------|-----------------|--------------|
| Python | 3.11+ | `python --version` |
| pip | dernière version | `pip --version` |
| Webcam (optionnel) | — | pour les tests temps réel |
| Micro (optionnel) | — | pour les tests audio temps réel |

Les modèles entraînés (`.pth`) doivent être présents dans `models/` pour les fonctionnalités PyTorch :

```
models/
├── fer2013_resnet18_best.pth   # Modèle facial (Flask / soft skills)
└── ravdess_audio_best.pth      # Modèle audio RAVDESS
```

> Si ces fichiers sont absents, entraînez d'abord les modèles (voir [section 9](#9-test-du-pipeline-dentraînement)).

---

## 2. Installation de l'environnement de test

```powershell
# Créer et activer un environnement virtuel
python -m venv venv
.\venv\Scripts\Activate.ps1

# Installer toutes les dépendances (incluant pytest, httpx, deepface…)
pip install -r requirements.txt

# Vérifier l'installation
python -c "import torch; import deepface; import fastapi; print('OK')"
```

Définir le `PYTHONPATH` pour que les imports `src.*` fonctionnent :

```powershell
$env:PYTHONPATH = "c:\Users\User\Desktop\model-pim"
```

---

## 3. Tests unitaires (pytest)

### Lancer tous les tests du dossier `tests/`

```powershell
pytest
```

La configuration dans `pytest.ini` pointe automatiquement vers `tests/` avec l'option `-v` (verbose).

### Lancer un fichier de test spécifique

```powershell
pytest tests/test_emotion_classifier.py
pytest tests/test_audio_preprocessor.py
pytest tests/test_video_dataloader.py
```

### Résultat attendu

```
tests/test_emotion_classifier.py::test_hello_world PASSED
tests/test_audio_preprocessor.py::test_hello_world PASSED
tests/test_video_dataloader.py::test_hello_world   PASSED
3 passed in X.XXs
```

> Ces tests sont actuellement des placeholders. Ils valident que l'environnement Python fonctionne correctement.

---

## 4. Tests de l'API FastAPI

Le fichier `test_api.py` (à la racine) contient les tests complets de l'API FastAPI (`api_emotion.py`, port **8001**). Il utilise `TestClient` de FastAPI — l'API **n'a pas besoin d'être démarrée** séparément.

### Lancer les tests API

```powershell
pytest test_api.py -v
```

### Tests couverts

| Test | Endpoint | Description |
|------|----------|-------------|
| `test_root` | `GET /` | Vérifie la liste des endpoints et la version |
| `test_health` | `GET /health` | Vérifie que le statut est `ok` et que DeepFace est chargé |
| `test_predict_image_structure` | `POST /predict/image` | Vérifie la structure de la réponse (emotion, confidence, all_emotions, model) |
| `test_predict_webcam_structure` | `POST /predict/webcam` | Même format que `/predict/image` pour les frames webcam |
| `test_predict_image_no_file` | `POST /predict/image` | Retourne `422` si aucun fichier n'est envoyé |
| `test_predict_audio` | `POST /predict/audio` | Retourne l'émotion audio (ou `503` si le modèle RAVDESS n'est pas chargé) |
| `test_test_page` | `GET /test` | Vérifie que la page HTML de test est disponible |

### Résultat attendu

```
test_api.py::test_root                      PASSED
test_api.py::test_health                    PASSED
test_api.py::test_predict_image_structure   PASSED
test_api.py::test_predict_webcam_structure  PASSED
test_api.py::test_predict_image_no_file     PASSED
test_api.py::test_predict_audio             PASSED  (ou PASSED avec 503 si pas de .pth)
test_api.py::test_test_page                 PASSED
7 passed in X.XXs
```

### Lancer tous les tests (unitaires + API) en une seule commande

```powershell
pytest tests/ test_api.py -v
```

---

## 5. Tests de l'API Flask — Soft Skills

### Démarrer l'API Flask

```powershell
python api_soft_skills.py
# Démarre sur http://localhost:5001
```

### Tester via le navigateur

Ouvrir : [http://localhost:5001](http://localhost:5001)

Vous devriez voir l'interface d'upload de vidéo pour l'analyse des soft skills.

### Tester avec curl (PowerShell)

```powershell
# Upload d'une vidéo pour analyse
curl -X POST http://localhost:5001/analyze `
     -F "video=@chemin\vers\votre\video.mp4"
```

### Réponse attendue (JSON)

```json
{
  "emotions": {
    "happy": 0.65,
    "neutral": 0.20,
    "sad": 0.10,
    "angry": 0.05
  },
  "soft_skills": {
    "communication": 75,
    "confiance": 80,
    "empathie": 60
  }
}
```

---

## 6. Tests manuels via HTTP (curl / Postman)

### Démarrer l'API FastAPI

```powershell
uvicorn api_emotion:app --host 0.0.0.0 --port 8001 --reload
# ou
python api_emotion.py
```

### Vérifier l'état de l'API

```powershell
curl http://localhost:8001/
curl http://localhost:8001/health
```

### Prédiction à partir d'une image

```powershell
# Avec curl (PowerShell)
curl -X POST http://localhost:8001/predict/image `
     -F "file=@chemin\vers\image.jpg"
```

### Réponse attendue

```json
{
  "emotion": "happy",
  "confidence": 0.92,
  "all_emotions": {
    "angry": 0.01,
    "disgust": 0.00,
    "fear": 0.02,
    "happy": 0.92,
    "neutral": 0.03,
    "sad": 0.01,
    "surprise": 0.01
  },
  "model": "deepface"
}
```

### Prédiction à partir d'un fichier audio (.wav)

```powershell
curl -X POST http://localhost:8001/predict/audio `
     -F "file=@chemin\vers\audio.wav"
```

### Page de test intégrée

Ouvrir dans un navigateur : [http://localhost:8001/test](http://localhost:8001/test)

Cette page HTML permet de tester l'upload d'image directement depuis le navigateur.

### Avec Postman

1. Créer une requête `POST` vers `http://localhost:8001/predict/image`
2. Onglet **Body** → sélectionner **form-data**
3. Ajouter une clé `file` de type **File** et charger votre image
4. Cliquer **Send**

---

## 7. Test en temps réel — Webcam + Micro

```powershell
python webcam_emotion.py
```

Ce script :
- Ouvre la webcam et détecte les émotions faciales en continu (DeepFace)
- Enregistre le micro et prédit l'émotion audio (modèle RAVDESS si disponible)
- Affiche un overlay avec l'émotion détectée et les scores de soft skills

**Contrôles :**
- Appuyer sur `q` pour quitter

**Pré-requis :** webcam et micro branchés, `sounddevice` installé.

---

## 8. Validation des données

Le script `src/data_preparation/validate_data.py` permet de vérifier l'intégrité des datasets avant l'entraînement.

### Validation rapide (recommandée avant un entraînement)

```powershell
python src/data_preparation/validate_data.py --quick
```

### Validation d'intégrité uniquement

```powershell
python src/data_preparation/validate_data.py --integrity-only
```

### Validation complète

```powershell
python src/data_preparation/validate_data.py
```

### Résultat attendu

```
[INFO] Validation des datasets...
[OK]   FER-2013 : 35 887 images, 7 classes
[OK]   AffectNet : structure YOLO valide
[OK]   CK+48 : X images trouvées
[OK]   RAVDESS : X fichiers audio (.wav)
[INFO] Rapport exporté dans outputs/cleaning_reports/
```

---

## 9. Test du pipeline d'entraînement

### Entraîner le modèle facial (ResNet18 / FER-2013)

```powershell
python train_emotion_model.py
```

Le modèle entraîné est sauvegardé dans `models/fer2013_resnet18_best.pth`.

### Entraîner le modèle audio (RAVDESS MFCC → MLP)

```powershell
python train_audio_model.py
```

Le modèle entraîné est sauvegardé dans `models/ravdess_audio_best.pth`.

### Entraîner tous les modèles en une seule commande

```powershell
python train_all_models.py
```

### Vérifier que les modèles sont bien chargés après entraînement

```powershell
# Relancer les tests API — le test audio ne doit plus retourner 503
pytest test_api.py::test_predict_audio -v
```

---

## 10. Résolution des problèmes courants

### `ModuleNotFoundError: No module named 'src'`

```powershell
$env:PYTHONPATH = "c:\Users\User\Desktop\model-pim"
```

### `deepface` non installé — tests API skippés

```powershell
pip install deepface tensorflow tf-keras
```

### `503 Service Unavailable` sur `/predict/audio`

Le modèle RAVDESS n'est pas chargé. Entraîner le modèle :

```powershell
python train_audio_model.py
```

Vérifier que `models/ravdess_audio_best.pth` existe.

### Erreur avec `moviepy` dans `api_soft_skills.py`

```powershell
pip install moviepy
```

### Tests pytest non découverts pour `test_api.py`

`pytest.ini` pointe uniquement vers `tests/`. Pour inclure `test_api.py` :

```powershell
pytest tests/ test_api.py -v
```

### Webcam non détectée

Vérifier que la webcam est connectée et que le pilote est installé. Modifier l'indice de la caméra dans `webcam_emotion.py` si nécessaire (`cv2.VideoCapture(0)` → `cv2.VideoCapture(1)`).

---

## Récapitulatif des commandes

| Action | Commande |
|--------|----------|
| Tests unitaires | `pytest` |
| Tests API FastAPI | `pytest test_api.py -v` |
| Tous les tests | `pytest tests/ test_api.py -v` |
| Démarrer API FastAPI | `python api_emotion.py` |
| Démarrer API Flask | `python api_soft_skills.py` |
| Test webcam temps réel | `python webcam_emotion.py` |
| Valider les données | `python src/data_preparation/validate_data.py --quick` |
| Entraîner tous les modèles | `python train_all_models.py` |
