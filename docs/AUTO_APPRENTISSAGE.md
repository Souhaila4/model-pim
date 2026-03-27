# 🤖 Système d'Auto-Apprentissage

Votre modèle dispose maintenant d'un **système d'apprentissage continu** qui lui permet de s'améliorer automatiquement !

## 🎯 Fonctionnalités

✅ **Apprentissage continu** : Le modèle s'améliore avec les feedbacks  
✅ **Détection d'incertitude** : Demande de l'aide seulement quand nécessaire  
✅ **Réentraînement automatique** : Se réentraîne tout seul quand seuil atteint  
✅ **Versioning** : Garde trace de toutes les versions  
✅ **API REST** : Endpoints pour prédictions et feedbacks  
✅ **Statistiques** : Suivi en temps réel de la précision

---

## 📦 Installation des dépendances supplémentaires

```powershell
pip install flask flask-cors
```

---

## 🚀 Utilisation

### Option 1 : Script Python

```python
from src.training.continuous_learning import ContinuousLearningSystem

# 1. Initialiser le système
system = ContinuousLearningSystem(
    model_path="models/fer2013_resnet18_best.pth",
    retrain_threshold=100,  # Réentraîner tous les 100 feedbacks
    min_confidence=0.7       # Demander feedback si < 70% de confiance
)

# 2. Faire une prédiction
emotion, confidence, need_feedback = system.predict_with_confidence(image_tensor)

print(f"Émotion: {emotion}")
print(f"Confiance: {confidence:.1%}")
print(f"Besoin feedback? {need_feedback}")

# 3. Si confiance faible, collecter feedback
if need_feedback:
    correct_emotion = input("Quelle est la vraie émotion ? ")
    
    system.add_feedback(
        image=pil_image,
        predicted_emotion=emotion,
        correct_emotion=correct_emotion,
        confidence=confidence,
        metadata={'user_id': '123'}
    )

# 4. Le système se réentraîne automatiquement !
# Quand 100 feedbacks → Fine-tuning automatique → Nouveau modèle v1.1

# 5. Voir les statistiques
stats = system.get_statistics()
print(f"Précision: {stats['accuracy']*100:.2f}%")
print(f"Version: {stats['current_version']}")
```

### Option 2 : Démonstration

```powershell
# Voir comment fonctionne le système
python demo_continuous_learning.py
```

### Option 3 : API REST

```powershell
# Démarrer l'API
python api_continuous_learning.py

# L'API sera disponible sur http://localhost:5000
```

#### Endpoints de l'API

**1. Prédire une émotion**
```bash
POST /predict
{
  "image": "base64_encoded_image"
}

Response:
{
  "emotion": "happy",
  "confidence": 0.85,
  "need_feedback": false,
  "all_probabilities": {...},
  "model_version": "1.0"
}
```

**2. Ajouter un feedback**
```bash
POST /feedback
{
  "image": "base64_encoded_image",
  "predicted_emotion": "sad",
  "correct_emotion": "happy",
  "confidence": 0.65,
  "metadata": {
    "participant_id": "user123",
    "hackathon_id": "hack2026"
  }
}

Response:
{
  "success": true,
  "total_feedbacks": 45,
  "pending_feedbacks": 45,
  "will_retrain_soon": false
}
```

**3. Obtenir les statistiques**
```bash
GET /stats

Response:
{
  "total_feedbacks": 150,
  "accuracy": 0.87,
  "pending_feedbacks": 25,
  "current_version": "1.3",
  "emotion_stats": {...}
}
```

**4. Déclencher réentraînement manuel**
```bash
POST /retrain
{
  "epochs": 5,
  "learning_rate": 0.0001
}

Response:
{
  "success": true,
  "new_version": "1.4",
  "trained_on": 75
}
```

---

## 🔄 Workflow d'Auto-Apprentissage

```
┌─────────────────────────────────────┐
│  1. PRÉDICTION                      │
│  - Modèle analyse l'image           │
│  - Calcule la confiance             │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  2. DÉTECTION D'INCERTITUDE         │
│  - Confiance > 70% ? ✅ Fini        │
│  - Confiance < 70% ? ⚠️ Feedback    │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  3. COLLECTE FEEDBACK               │
│  - Utilisateur corrige si besoin    │
│  - Stockage de l'exemple            │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  4. ACCUMULATION                    │
│  - Feedbacks: 45/100                │
│  - Attend le seuil...               │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  5. RÉENTRAÎNEMENT AUTO (100+)      │
│  - Fine-tuning 5 epochs             │
│  - Sauvegarde modèle v1.1           │
│  - Précision améliorée ! ✅         │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  6. DÉPLOIEMENT AUTO                │
│  - Nouveau modèle actif             │
│  - Cycle recommence                 │
└─────────────────────────────────────┘
```

---

## 📊 Exemple de Progression

| Version | Feedbacks | Précision | Commentaire |
|---------|-----------|-----------|-------------|
| 1.0 | 0 | 58% | Modèle initial |
| 1.1 | 100 | 62% | +4% après 1er réentraînement |
| 1.2 | 200 | 65% | +3% après 2e réentraînement |
| 1.3 | 300 | 68% | +3% après 3e réentraînement |
| 2.0 | 500 | 72% | +4% version majeure |

---

## 💾 Structure des Fichiers

```
outputs/
└── feedbacks/
    ├── feedbacks.json           # Base de données des feedbacks
    └── images/                  # Images des feedbacks
        ├── feedback_0_20260201_120000.jpg
        ├── feedback_1_20260201_120030.jpg
        └── ...

models/
├── fer2013_resnet18_best.pth   # Modèle original (v1.0)
├── fer2013_resnet18_v1.1.pth   # Après 100 feedbacks
├── fer2013_resnet18_v1.2.pth   # Après 200 feedbacks
└── ...
```

---

## 🎓 Avantages du Système

✅ **Auto-amélioration** : Plus le système est utilisé, plus il devient précis  
✅ **Adaptation contextuelle** : S'adapte aux spécificités de vos hackathons  
✅ **Économie de temps** : Pas besoin de réentraîner manuellement  
✅ **Production-ready** : Peut tourner 24/7 en autonomie  
✅ **Transparent** : Statistiques et versioning complets  
✅ **Intelligent** : Ne demande de l'aide que quand nécessaire

---

## 🔮 Utilisation en Production

```python
# Dans votre API NestJS/Flask
@app.route('/analyze_hackathon', methods=['POST'])
def analyze_hackathon():
    video = request.files['video']
    
    # Extraire les frames
    frames = extract_frames(video)
    
    results = []
    for frame in frames:
        # Prédiction avec auto-apprentissage
        emotion, confidence, need_feedback = system.predict_with_confidence(frame)
        
        results.append({
            'emotion': emotion,
            'confidence': confidence,
            'timestamp': frame.timestamp
        })
    
    # Le modèle s'améliore automatiquement avec les feedbacks !
    return jsonify(results)
```

---

## ⚙️ Configuration Avancée

```python
system = ContinuousLearningSystem(
    model_path="models/fer2013_resnet18_best.pth",
    retrain_threshold=50,        # Réentraîner plus souvent
    min_confidence=0.8,          # Être plus strict (demander plus de feedbacks)
    device='cuda',               # Utiliser GPU si disponible
    feedback_dir=Path('custom_feedback_dir')
)
```

---

## 📈 Prochaines Améliorations Possibles

- 🔄 A/B Testing automatique (comparer v1.0 vs v1.1)
- 📊 Dashboard de monitoring en temps réel
- 🎯 Active Learning (prioriser les exemples difficiles)
- 🔗 Intégration avec base de données PostgreSQL
- 🌐 API GraphQL pour feedbacks complexes

---

**🎉 Votre modèle est maintenant auto-apprenant !**
