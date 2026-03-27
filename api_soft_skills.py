"""
API Flask pour l'analyse des soft skills à partir de vidéos
Analyse les émotions faciales et vocales pour évaluer les compétences douces
"""

import os
import logging
from pathlib import Path
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import cv2
import numpy as np
import librosa
from torchvision import transforms
from PIL import Image
import json
from datetime import datetime

# Configuration logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Créer le dossier uploads
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

# Classes d'émotions
FACIAL_EMOTIONS = {
    0: 'angry',
    1: 'disgust', 
    2: 'fear',
    3: 'happy',
    4: 'sad',
    5: 'surprise',
    6: 'neutral'
}

AUDIO_EMOTIONS = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'neutral',
    5: 'sad',
    6: 'surprise'
}

# Mapping émotions -> soft skills
SOFT_SKILLS_MAPPING = {
    'communication': {
        'happy': 0.9,
        'neutral': 0.7,
        'calm': 0.8,
        'surprise': 0.6,
        'sad': 0.3,
        'angry': 0.2,
        'fear': 0.3,
        'disgust': 0.4,
        'fearful': 0.3,
        'surprised': 0.6
    },
    'empathy': {
        'happy': 0.7,
        'sad': 0.8,
        'neutral': 0.5,
        'calm': 0.9,
        'fear': 0.6,
        'angry': 0.2,
        'disgust': 0.3,
        'surprise': 0.5,
        'fearful': 0.7,
        'surprised': 0.5
    },
    'confidence': {
        'happy': 0.8,
        'neutral': 0.7,
        'calm': 0.9,
        'surprise': 0.4,
        'sad': 0.2,
        'angry': 0.6,
        'fear': 0.1,
        'disgust': 0.3,
        'fearful': 0.1,
        'surprised': 0.4
    },
    'leadership': {
        'happy': 0.7,
        'neutral': 0.8,
        'calm': 0.9,
        'angry': 0.5,
        'surprise': 0.5,
        'sad': 0.3,
        'fear': 0.2,
        'disgust': 0.4,
        'fearful': 0.2,
        'surprised': 0.5
    },
    'adaptability': {
        'happy': 0.7,
        'surprise': 0.8,
        'neutral': 0.6,
        'calm': 0.7,
        'sad': 0.4,
        'angry': 0.3,
        'fear': 0.5,
        'disgust': 0.4,
        'fearful': 0.5,
        'surprised': 0.8
    },
    'stress_management': {
        'calm': 0.9,
        'neutral': 0.8,
        'happy': 0.7,
        'sad': 0.4,
        'angry': 0.2,
        'fear': 0.1,
        'surprise': 0.5,
        'disgust': 0.3,
        'fearful': 0.1,
        'surprised': 0.5
    }
}

class VideoEmotionAnalyzer:
    """Analyseur d'émotions vidéo et audio"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Device utilisé: {self.device}")
        
        # Charger les modèles
        self.facial_model = self.load_facial_model()
        self.audio_model = self.load_audio_model()
        
        # Transformation pour les images
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Détecteur de visage
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
    def load_facial_model(self):
        """Charge le modèle facial (FER-2013)"""
        try:
            # Classe EmotionClassifier complète
            class EmotionClassifier(nn.Module):
                def __init__(self, num_classes=7, dropout=0.5):
                    super().__init__()
                    from torchvision.models import resnet18
                    self.backbone = resnet18(weights=None)
                    num_features = self.backbone.fc.in_features
                    self.backbone.fc = nn.Sequential(
                        nn.Dropout(dropout),
                        nn.Linear(num_features, 256),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(256, num_classes)
                    )
                
                def forward(self, x):
                    return self.backbone(x)
            
            model = EmotionClassifier()
            model_path = Path('models/fer2013_resnet18_best.pth')
            
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"✅ Modèle facial chargé - Précision: {checkpoint.get('val_acc', 0):.2f}%")
                else:
                    model.load_state_dict(checkpoint)
                    logger.info("✅ Modèle facial chargé")
            else:
                logger.warning("⚠️ Modèle facial non trouvé, utilisation du modèle non entraîné")
            
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            logger.error(f"Erreur chargement modèle facial: {e}")
            return None
    
    def load_audio_model(self):
        """Charge le modèle audio (RAVDESS)"""
        try:
            # Architecture AudioEmotionModel exacte de train_audio_model.py
            class AudioEmotionModel(nn.Module):
                def __init__(self, input_size=40, num_classes=7):  # 7 classes, pas 8!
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
            
            model = AudioEmotionModel()
            model_path = Path('models/ravdess_audio_best.pth')
            
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location=self.device)
                # Les checkpoints contiennent 'model_state_dict'
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"✅ Modèle audio chargé - Précision: {checkpoint.get('val_acc', 0):.2f}%")
                else:
                    model.load_state_dict(checkpoint)
                    logger.info("✅ Modèle audio chargé")
            else:
                logger.warning("⚠️ Modèle audio non trouvé, utilisation du modèle non entraîné")
            
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            logger.error(f"Erreur chargement modèle audio: {e}")
            return None
    
    def extract_audio_from_video(self, video_path):
        """Extrait l'audio d'une vidéo"""
        try:
            audio_path = video_path.replace('.mp4', '.wav').replace('.avi', '.wav').replace('.mov', '.wav').replace('.mkv', '.wav').replace('.webm', '.wav')
            
            # Utiliser moviepy pour extraire l'audio
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(str(video_path))
            
            if video.audio is None:
                logger.warning("Pas d'audio dans la vidéo")
                return None
            
            video.audio.write_audiofile(audio_path, verbose=False, logger=None)
            video.close()
            
            return audio_path
        except Exception as e:
            logger.error(f"Erreur extraction audio: {e}")
            return None
    
    def extract_mfcc(self, audio_path, n_mfcc=40):
        """Extrait les caractéristiques MFCC de l'audio"""
        try:
            y, sr = librosa.load(audio_path, sr=None)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            return mfcc_mean
        except Exception as e:
            logger.error(f"Erreur extraction MFCC: {e}")
            return None
    
    def analyze_frame(self, frame):
        """Analyse une frame pour détecter l'émotion faciale"""
        if self.facial_model is None:
            return None, None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        emotions = []
        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            face_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.facial_model(face_tensor)
                probabilities = torch.softmax(output, dim=1)
                emotion_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][emotion_idx].item()
                
                emotions.append({
                    'emotion': FACIAL_EMOTIONS[emotion_idx],
                    'confidence': confidence,
                    'bbox': (x, y, w, h)
                })
        
        return emotions
    
    def analyze_video(self, video_path, sample_rate=5):
        """Analyse complète de la vidéo"""
        results = {
            'facial_emotions': [],
            'audio_emotions': [],
            'soft_skills': {},
            'timeline': [],
            'summary': {}
        }
        
        # Analyse faciale
        logger.info("🎥 Analyse des émotions faciales...")
        cap = cv2.VideoCapture(str(video_path))
        frame_count = 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        facial_emotion_counts = {emotion: 0 for emotion in FACIAL_EMOTIONS.values()}
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Analyser une frame sur sample_rate
            if frame_count % sample_rate == 0:
                emotions = self.analyze_frame(frame)
                if emotions:
                    timestamp = frame_count / fps
                    for emotion_data in emotions:
                        facial_emotion_counts[emotion_data['emotion']] += 1
                        results['timeline'].append({
                            'timestamp': timestamp,
                            'type': 'facial',
                            'emotion': emotion_data['emotion'],
                            'confidence': emotion_data['confidence']
                        })
            
            frame_count += 1
            
            if frame_count % 100 == 0:
                logger.info(f"  Traité {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")
        
        cap.release()
        
        # Calculer les statistiques faciales
        total_facial = sum(facial_emotion_counts.values())
        if total_facial > 0:
            for emotion, count in facial_emotion_counts.items():
                results['facial_emotions'].append({
                    'emotion': emotion,
                    'percentage': (count / total_facial) * 100,
                    'count': count
                })
        
        # Analyse audio
        logger.info("🎵 Analyse des émotions audio...")
        audio_path = self.extract_audio_from_video(video_path)
        
        if audio_path and self.audio_model is not None:
            # Diviser l'audio en segments
            y, sr = librosa.load(audio_path, sr=None)
            segment_duration = 3.0  # 3 secondes par segment
            segment_samples = int(segment_duration * sr)
            
            audio_emotion_counts = {emotion: 0 for emotion in AUDIO_EMOTIONS.values()}
            
            for i in range(0, len(y), segment_samples):
                segment = y[i:i+segment_samples]
                if len(segment) < segment_samples:
                    break
                
                # Sauvegarder temporairement
                temp_path = f"temp_segment_{i}.wav"
                import soundfile as sf
                sf.write(temp_path, segment, sr)
                
                # Extraire MFCC
                mfcc = self.extract_mfcc(temp_path)
                if mfcc is not None:
                    mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        output = self.audio_model(mfcc_tensor)
                        probabilities = torch.softmax(output, dim=1)
                        emotion_idx = torch.argmax(probabilities, dim=1).item()
                        confidence = probabilities[0][emotion_idx].item()
                        
                        emotion = AUDIO_EMOTIONS[emotion_idx]
                        audio_emotion_counts[emotion] += 1
                        
                        results['timeline'].append({
                            'timestamp': i / sr,
                            'type': 'audio',
                            'emotion': emotion,
                            'confidence': confidence
                        })
                
                # Nettoyer
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            
            # Calculer les statistiques audio
            total_audio = sum(audio_emotion_counts.values())
            if total_audio > 0:
                for emotion, count in audio_emotion_counts.items():
                    results['audio_emotions'].append({
                        'emotion': emotion,
                        'percentage': (count / total_audio) * 100,
                        'count': count
                    })
            
            # Nettoyer le fichier audio temporaire
            if os.path.exists(audio_path):
                os.remove(audio_path)
        
        # Calculer les soft skills
        logger.info("💡 Calcul des soft skills...")
        results['soft_skills'] = self.calculate_soft_skills(
            results['facial_emotions'],
            results['audio_emotions']
        )
        
        # Résumé
        results['summary'] = {
            'duration': total_frames / fps if fps > 0 else 0,
            'frames_analyzed': frame_count,
            'facial_detections': total_facial,
            'audio_segments': total_audio if audio_path else 0
        }
        
        logger.info("✅ Analyse terminée!")
        return results
    
    def calculate_soft_skills(self, facial_emotions, audio_emotions):
        """Calcule les soft skills basés sur les émotions détectées"""
        soft_skills = {}
        
        # Combiner les émotions faciales et audio
        all_emotions = {}
        
        for emotion_data in facial_emotions:
            emotion = emotion_data['emotion']
            percentage = emotion_data['percentage']
            all_emotions[emotion] = all_emotions.get(emotion, 0) + percentage * 0.6  # 60% poids facial
        
        for emotion_data in audio_emotions:
            emotion = emotion_data['emotion']
            percentage = emotion_data['percentage']
            all_emotions[emotion] = all_emotions.get(emotion, 0) + percentage * 0.4  # 40% poids audio
        
        # Calculer chaque soft skill
        for skill, emotion_weights in SOFT_SKILLS_MAPPING.items():
            skill_score = 0
            total_weight = 0
            
            for emotion, percentage in all_emotions.items():
                if emotion in emotion_weights:
                    weight = emotion_weights[emotion]
                    skill_score += percentage * weight
                    total_weight += percentage
            
            if total_weight > 0:
                normalized_score = (skill_score / total_weight) * 100
                soft_skills[skill] = {
                    'score': round(normalized_score, 2),
                    'level': self.get_skill_level(normalized_score)
                }
        
        return soft_skills
    
    def get_skill_level(self, score):
        """Détermine le niveau de compétence"""
        if score >= 80:
            return 'Excellent'
        elif score >= 70:
            return 'Très bien'
        elif score >= 60:
            return 'Bien'
        elif score >= 50:
            return 'Moyen'
        else:
            return 'À améliorer'

# Instance globale de l'analyseur
analyzer = VideoEmotionAnalyzer()

def allowed_file(filename):
    """Vérifie si le fichier est autorisé"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('soft_skills_interface.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    """Upload et analyse d'une vidéo"""
    if 'video' not in request.files:
        return jsonify({'error': 'Aucun fichier fourni'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'Nom de fichier vide'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Format de fichier non supporté'}), 400
    
    try:
        # Sauvegarder le fichier
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"📹 Vidéo reçue: {filename}")
        
        # Analyser la vidéo
        results = analyzer.analyze_video(filepath)
        
        # Nettoyer le fichier uploadé
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Erreur lors de l'analyse: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Endpoint de santé"""
    return jsonify({
        'status': 'ok',
        'device': str(analyzer.device),
        'models': {
            'facial': analyzer.facial_model is not None,
            'audio': analyzer.audio_model is not None
        }
    })

def create_interface_template():
    """Crée le template HTML de l'interface"""
    template_dir = Path('templates')
    template_dir.mkdir(exist_ok=True)
    
    html_content = '''<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analyse des Soft Skills - Upload Vidéo</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .upload-section {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        
        .upload-zone {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 60px 20px;
            text-align: center;
            transition: all 0.3s;
            cursor: pointer;
            background: rgba(102, 126, 234, 0.05);
        }
        
        .upload-zone:hover {
            border-color: #764ba2;
            background: rgba(118, 75, 162, 0.1);
            transform: scale(1.02);
        }
        
        .upload-zone.dragover {
            border-color: #4CAF50;
            background: rgba(76, 175, 80, 0.1);
        }
        
        .upload-icon {
            font-size: 4em;
            margin-bottom: 20px;
        }
        
        .file-input {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.1em;
            border-radius: 50px;
            cursor: pointer;
            transition: all 0.3s;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }
        
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            pointer-events: none;
        }
        
        .btn:not(:disabled) {
            cursor: pointer;
            pointer-events: auto;
        }
        
        .btn:not(:disabled):hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }
        
        .btn:not(:disabled):active {
            transform: translateY(0);
        }
        
        .progress-section {
            display: none;
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        
        .progress-bar {
            width: 100%;
            height: 30px;
            background: #f0f0f0;
            border-radius: 15px;
            overflow: hidden;
            margin: 20px 0;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .results-section {
            display: none;
        }
        
        .results-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .result-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        
        .result-card h3 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.3em;
        }
        
        .skill-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px 0;
            border-bottom: 1px solid rgba(0,0,0,0.1);
        }
        
        .skill-item:last-child {
            border-bottom: none;
        }
        
        .skill-name {
            font-weight: 600;
            color: #333;
            text-transform: capitalize;
        }
        
        .skill-score {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .score-value {
            font-size: 1.2em;
            font-weight: bold;
            color: #667eea;
        }
        
        .skill-level {
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
        }
        
        .level-excellent { background: #4CAF50; color: white; }
        .level-tres-bien { background: #8BC34A; color: white; }
        .level-bien { background: #FFC107; color: white; }
        .level-moyen { background: #FF9800; color: white; }
        .level-a-ameliorer { background: #F44336; color: white; }
        
        .emotion-item {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 0;
        }
        
        .emotion-bar {
            flex: 1;
            height: 25px;
            background: #f0f0f0;
            border-radius: 12px;
            overflow: hidden;
        }
        
        .emotion-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            display: flex;
            align-items: center;
            padding-left: 10px;
            color: white;
            font-size: 0.9em;
            font-weight: 600;
        }
        
        .chart-container {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }
        
        .summary-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        
        .stat-box {
            background: rgba(102, 126, 234, 0.1);
            border-radius: 10px;
            padding: 15px;
            text-align: center;
        }
        
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        
        .stat-label {
            color: #666;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 Analyse des Soft Skills</h1>
            <p>Uploadez une vidéo pour analyser les compétences douces</p>
        </div>
        
        <div class="upload-section" id="uploadSection">
            <div class="upload-zone" id="uploadZone">
                <div class="upload-icon">📹</div>
                <h2 id="uploadText">Glissez-déposez votre vidéo ici</h2>
                <p style="margin: 15px 0; color: #666;">ou</p>
                <button class="btn" onclick="document.getElementById('fileInput').click()" type="button">
                    Choisir une vidéo
                </button>
                <input type="file" id="fileInput" class="file-input" accept="video/*">
                <p style="margin-top: 20px; color: #999; font-size: 0.9em;">
                    Formats supportés: MP4, AVI, MOV, MKV, WEBM (max 500MB)
                </p>
            </div>
            <div style="text-align: center; margin-top: 20px;">
                <button class="btn" id="analyzeBtn" type="button" style="opacity: 0.5; cursor: not-allowed;">
                    🚀 Lancer l'analyse
                </button>
            </div>
        </div>
        
        <div class="progress-section" id="progressSection">
            <h2 style="text-align: center; color: #667eea;">Analyse en cours...</h2>
            <div class="spinner"></div>
            <div class="progress-bar">
                <div class="progress-fill" id="progressFill">0%</div>
            </div>
            <p id="progressText" style="text-align: center; color: #666;">
                Initialisation...
            </p>
        </div>
        
        <div class="results-section" id="resultsSection">
            <div class="chart-container">
                <h2 style="color: #667eea; margin-bottom: 20px;">📊 Soft Skills Globaux</h2>
                <canvas id="skillsChart"></canvas>
            </div>
            
            <div class="results-grid">
                <div class="result-card">
                    <h3>💼 Compétences Détaillées</h3>
                    <div id="skillsList"></div>
                </div>
                
                <div class="result-card">
                    <h3>😊 Émotions Faciales</h3>
                    <div id="facialEmotions"></div>
                </div>
                
                <div class="result-card">
                    <h3>🎵 Émotions Audio</h3>
                    <div id="audioEmotions"></div>
                </div>
            </div>
            
            <div class="chart-container">
                <h2 style="color: #667eea; margin-bottom: 20px;">📈 Timeline des Émotions</h2>
                <canvas id="timelineChart"></canvas>
            </div>
            
            <div class="summary-stats" id="summaryStats"></div>
            
            <div style="text-align: center; margin-top: 30px;">
                <button class="btn" onclick="location.reload()">
                    🔄 Analyser une autre vidéo
                </button>
            </div>
        </div>
    </div>
    
    <script>
        let selectedFile = null;
        
        const uploadZone = document.getElementById('uploadZone');
        const fileInput = document.getElementById('fileInput');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const progressSection = document.getElementById('progressSection');
        const resultsSection = document.getElementById('resultsSection');
        
        // Drag and drop
        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        });
        
        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('dragover');
        });
        
        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect(files[0]);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            console.log('Fichier selectionne via input');
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });
        
        analyzeBtn.addEventListener('click', () => {
            console.log('Clic sur bouton analyse');
            if (!selectedFile) {
                alert('Veuillez selectionner une video');
                return;
            }
            startAnalysis();
        });
        
        function handleFileSelect(file) {
            console.log('handleFileSelect appele:', file.name);
            selectedFile = file;
            
            const uploadText = document.getElementById('uploadText');
            uploadText.textContent = `✅ ${file.name}`;
            uploadText.style.color = '#4CAF50';
            
            analyzeBtn.classList.remove('disabled');
            
            console.log('Bouton active, fichier pret:', file.name, file.size, 'bytes');
        }
        
        function startAnalysis() {
            console.log('Demarrage de analyse...');
            
            const formData = new FormData();
            formData.append('video', selectedFile);
            
            // Afficher la progression
            document.querySelector('.upload-section').style.display = 'none';
            progressSection.style.display = 'block';
            
            // Simuler la progression
            let progress = 0;
            const progressInterval = setInterval(() => {
                progress += Math.random() * 15;
                if (progress > 90) progress = 90;
                updateProgress(progress);
            }, 1000);
            
            console.log('Envoi de la requete POST a /upload');
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => {
                console.log('Reponse recue, status:', response.status);
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }
                return response.json();
            })
            .then(data => {
                console.log('Donnees recues:', data);
                clearInterval(progressInterval);
                updateProgress(100);
                
                setTimeout(() => {
                    if (data.error) {
                        alert('❌ Erreur: ' + data.error);
                        location.reload();
                    } else {
                        displayResults(data);
                    }
                }, 500);
            })
            .catch(error => {
                console.error('Erreur fetch:', error);
                clearInterval(progressInterval);
                alert('Erreur lors de analyse: ' + error.message);
                location.reload();
            });
        }
        
        function updateProgress(percent) {
            const progressFill = document.getElementById('progressFill');
            const progressText = document.getElementById('progressText');
            
            progressFill.style.width = percent + '%';
            progressFill.textContent = Math.round(percent) + '%';
            
            if (percent < 30) {
                progressText.textContent = '🎥 Extraction des frames vidéo...';
            } else if (percent < 60) {
                progressText.textContent = '😊 Analyse des émotions faciales...';
            } else if (percent < 90) {
                progressText.textContent = '🎵 Analyse de la voix...';
            } else {
                progressText.textContent = '💡 Calcul des soft skills...';
            }
        }
        
        function displayResults(data) {
            progressSection.style.display = 'none';
            resultsSection.style.display = 'block';
            
            // Afficher les soft skills
            displaySoftSkills(data.soft_skills);
            displayEmotions(data.facial_emotions, 'facialEmotions');
            displayEmotions(data.audio_emotions, 'audioEmotions');
            displayTimeline(data.timeline);
            displaySummary(data.summary);
        }
        
        function displaySoftSkills(skills) {
            const skillsList = document.getElementById('skillsList');
            skillsList.innerHTML = '';
            
            const labels = [];
            const scores = [];
            
            for (const [skill, data] of Object.entries(skills)) {
                const skillItem = document.createElement('div');
                skillItem.className = 'skill-item';
                
                const levelClass = 'level-' + data.level.toLowerCase().replace(' ', '-');
                
                skillItem.innerHTML = `
                    <span class="skill-name">${skill.replace('_', ' ')}</span>
                    <div class="skill-score">
                        <span class="score-value">${data.score}%</span>
                        <span class="skill-level ${levelClass}">${data.level}</span>
                    </div>
                `;
                
                skillsList.appendChild(skillItem);
                
                labels.push(skill.replace('_', ' '));
                scores.push(data.score);
            }
            
            // Créer le graphique radar
            const ctx = document.getElementById('skillsChart').getContext('2d');
            new Chart(ctx, {
                type: 'radar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Score',
                        data: scores,
                        backgroundColor: 'rgba(102, 126, 234, 0.2)',
                        borderColor: 'rgba(102, 126, 234, 1)',
                        borderWidth: 2,
                        pointBackgroundColor: 'rgba(118, 75, 162, 1)',
                        pointBorderColor: '#fff',
                        pointHoverBackgroundColor: '#fff',
                        pointHoverBorderColor: 'rgba(118, 75, 162, 1)'
                    }]
                },
                options: {
                    scales: {
                        r: {
                            beginAtZero: true,
                            max: 100,
                            ticks: {
                                stepSize: 20
                            }
                        }
                    },
                    plugins: {
                        legend: {
                            display: false
                        }
                    }
                }
            });
        }
        
        function displayEmotions(emotions, containerId) {
            const container = document.getElementById(containerId);
            container.innerHTML = '';
            
            if (!emotions || emotions.length === 0) {
                container.innerHTML = '<p style="text-align: center; color: #999;">Aucune donnée</p>';
                return;
            }
            
            emotions.sort((a, b) => b.percentage - a.percentage);
            
            emotions.forEach(emotion => {
                const emotionItem = document.createElement('div');
                emotionItem.className = 'emotion-item';
                
                const emoji = getEmotionEmoji(emotion.emotion);
                
                emotionItem.innerHTML = `
                    <span style="font-size: 1.5em;">${emoji}</span>
                    <span style="width: 100px;">${emotion.emotion}</span>
                    <div class="emotion-bar">
                        <div class="emotion-fill" style="width: ${emotion.percentage}%">
                            ${emotion.percentage.toFixed(1)}%
                        </div>
                    </div>
                `;
                
                container.appendChild(emotionItem);
            });
        }
        
        function getEmotionEmoji(emotion) {
            const emojis = {
                'happy': '😊',
                'sad': '😢',
                'angry': '😠',
                'fear': '😨',
                'surprise': '😲',
                'disgust': '🤢',
                'neutral': '😐',
                'calm': '😌',
                'fearful': '😰',
                'surprised': '😯'
            };
            return emojis[emotion] || '😐';
        }
        
        function displayTimeline(timeline) {
            if (!timeline || timeline.length === 0) return;
            
            // Grouper par type d'émotion pour la timeline
            const facialData = timeline.filter(t => t.type === 'facial');
            const audioData = timeline.filter(t => t.type === 'audio');
            
            const ctx = document.getElementById('timelineChart').getContext('2d');
            new Chart(ctx, {
                type: 'line',
                data: {
                    datasets: [
                        {
                            label: 'Émotions Faciales',
                            data: facialData.map(t => ({ x: t.timestamp, y: t.confidence * 100 })),
                            borderColor: 'rgba(102, 126, 234, 1)',
                            backgroundColor: 'rgba(102, 126, 234, 0.1)',
                            fill: true
                        },
                        {
                            label: 'Émotions Audio',
                            data: audioData.map(t => ({ x: t.timestamp, y: t.confidence * 100 })),
                            borderColor: 'rgba(118, 75, 162, 1)',
                            backgroundColor: 'rgba(118, 75, 162, 0.1)',
                            fill: true
                        }
                    ]
                },
                options: {
                    scales: {
                        x: {
                            type: 'linear',
                            title: {
                                display: true,
                                text: 'Temps (secondes)'
                            }
                        },
                        y: {
                            beginAtZero: true,
                            max: 100,
                            title: {
                                display: true,
                                text: 'Confiance (%)'
                            }
                        }
                    },
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const point = timeline[context.dataIndex];
                                    return `${point.emotion}: ${(point.confidence * 100).toFixed(1)}%`;
                                }
                            }
                        }
                    }
                }
            });
        }
        
        function displaySummary(summary) {
            const summaryStats = document.getElementById('summaryStats');
            summaryStats.innerHTML = `
                <div class="stat-box">
                    <div class="stat-value">${Math.round(summary.duration)}s</div>
                    <div class="stat-label">Durée vidéo</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">${summary.frames_analyzed}</div>
                    <div class="stat-label">Frames analysées</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">${summary.facial_detections}</div>
                    <div class="stat-label">Détections faciales</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">${summary.audio_segments}</div>
                    <div class="stat-label">Segments audio</div>
                </div>
            `;
        }
    </script>
</body>
</html>'''
    
    template_path = template_dir / 'soft_skills_interface.html'
    template_path.write_text(html_content, encoding='utf-8')
    logger.info(f"✅ Template créé: {template_path}")

if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("🚀 LANCEMENT DE L'API D'ANALYSE DES SOFT SKILLS")
    logger.info("=" * 80)
    
    # Créer le template
    create_interface_template()
    
    logger.info("\n🌐 Interface disponible sur:")
    logger.info("   → http://localhost:5001")
    logger.info("   → http://127.0.0.1:5001")
    logger.info("\n⏹️  Pour arrêter: Ctrl+C")
    logger.info("=" * 80)
    
    app.run(host='0.0.0.0', port=5001, debug=False)
