"""
API FastAPI pour la reconnaissance d'émotions (vidéo via DeepFace + audio RAVDESS).
- Modèle vidéo : DeepFace (remplace ResNet18)
- Modèle audio : RAVDESS conservé
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
import numpy as np
import io
import cv2
from pathlib import Path

# DeepFace pour l'analyse d'émotions sur image/vidéo
from deepface import DeepFace

# Modèle audio RAVDESS (PyTorch)
import torch
import librosa
from train_audio_model import AudioEmotionModel

# Constantes
DEEPFACE_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
DETECTOR_BACKEND = "opencv"
ENFORCE_DETECTION = False

# Modèle audio (RAVDESS)
audio_model = None
MODELS_DIR = Path(__file__).parent / "models"


def _deepface_analyze(image_input) -> list:
    """
    Analyse les émotions avec DeepFace.
    image_input: chemin (str), bytes, ou array numpy (BGR).
    Retourne une liste de dicts (un par visage) avec 'dominant_emotion' et 'emotion'.
    """
    return DeepFace.analyze(
        image_input,
        actions=["emotion"],
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=ENFORCE_DETECTION,
        silent=True,
    )


def _format_emotion_response(analysis_list: list) -> dict:
    """
    Formate le résultat DeepFace vers le format API souhaité.
    Si plusieurs visages, on prend le premier (ou on agrège : ici premier).
    """
    if not analysis_list:
        return {
            "emotion": "neutral",
            "confidence": 0.0,
            "all_emotions": {e: 0.0 for e in DEEPFACE_EMOTIONS},
            "model": "deepface",
            "message": "Aucun visage détecté",
        }
    first = analysis_list[0]
    emotions = first.get("emotion") or {}
    # S'assurer que toutes les clés sont présentes (DeepFace retourne les 7)
    all_emotions = {e: float(emotions.get(e, 0.0)) for e in DEEPFACE_EMOTIONS}
    dominant = first.get("dominant_emotion", "neutral")
    confidence = float(emotions.get(dominant, 0.0) / 100.0)  # DeepFace donne des pourcentages 0-100
    if confidence > 1.0:
        confidence = confidence / 100.0
    return {
        "emotion": dominant,
        "confidence": round(confidence, 2),
        "all_emotions": {k: round(v / 100.0 if v > 1.0 else v, 2) for k, v in all_emotions.items()},
        "model": "deepface",
    }


def load_audio_model():
    """Charge uniquement le modèle audio RAVDESS (vidéo = DeepFace, pas de chargement)."""
    global audio_model
    try:
        audio_model_path = MODELS_DIR / "ravdess_audio_best.pth"
        if audio_model_path.exists():
            audio_model = AudioEmotionModel(input_size=40, num_classes=7)
            checkpoint = torch.load(audio_model_path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                audio_model.load_state_dict(checkpoint["model_state_dict"])
            else:
                audio_model.load_state_dict(checkpoint)
            audio_model.eval()
            print(f"✅ Modèle audio chargé: {audio_model_path}")
        else:
            print("⚠️ Modèle audio non trouvé (RAVDESS). Endpoint /predict/audio désactivé.")
    except Exception as e:
        print(f"❌ Erreur chargement modèle audio: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan: chargement du modèle audio au démarrage (DeepFace chargé à la demande)."""
    load_audio_model()
    yield


app = FastAPI(title="Emotion Recognition API", version="2.0.0", lifespan=lifespan)


@app.get("/")
async def root():
    """Page d'accueil."""
    return {
        "message": "API de reconnaissance d'émotions",
        "version": "2.0.0",
        "video_model": "deepface",
        "audio_model": "ravdess",
        "endpoints": {
            "/predict/image": "Prédire l'émotion depuis une image (DeepFace)",
            "/predict/audio": "Prédire l'émotion depuis un fichier audio (RAVDESS)",
            "/predict/webcam": "Prédire l'émotion depuis une frame webcam (DeepFace)",
            "/predict/video": "Prédire les émotions sur une vidéo (DeepFace)",
            "/test": "Interface pour tester (upload image / audio / vidéo)",
            "/health": "Vérifier l'état de l'API",
        },
    }


@app.get("/health")
async def health():
    """Vérifier l'état de l'API."""
    return {
        "status": "ok",
        "models": {
            "video": "deepface",  # Toujours disponible (librairie)
            "audio": audio_model is not None,
        },
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """
    Prédire l'émotion depuis une image (DeepFace).
    Format de réponse : emotion, confidence, all_emotions (7), model.
    """
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Image invalide ou format non supporté")
        analysis = _deepface_analyze(img)
        return _format_emotion_response(analysis)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction: {str(e)}")


@app.post("/predict/webcam")
async def predict_webcam(file: UploadFile = File(...)):
    """
    Prédire l'émotion depuis une frame webcam (même logique que /predict/image).
    Accepte une image (frame) envoyée par le client pour analyse temps réel.
    """
    return await predict_image(file)


@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)):
    """
    Prédire l'émotion depuis un fichier audio (modèle RAVDESS conservé).
    """
    if audio_model is None:
        raise HTTPException(status_code=503, detail="Modèle audio non disponible")
    try:
        contents = await file.read()
        y, sr = librosa.load(io.BytesIO(contents), sr=22050, duration=3)
        max_len = sr * 3
        if len(y) < max_len:
            y = np.pad(y, (0, max_len - len(y)))
        else:
            y = y[:max_len]
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs = np.mean(mfccs.T, axis=0)
        with torch.no_grad():
            mfccs_tensor = torch.FloatTensor(mfccs).unsqueeze(0)
            outputs = audio_model(mfccs_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()
        audio_classes = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
        all_scores = {audio_classes[i]: float(probabilities[i]) for i in range(len(audio_classes))}
        return {
            "emotion": audio_classes[predicted_idx],
            "confidence": float(probabilities[predicted_idx]),
            "all_emotions": all_scores,
            "model": "ravdess",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction: {str(e)}")


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    """
    Prédire les émotions sur une vidéo (DeepFace sur des frames extraites).
    """
    import tempfile
    from collections import Counter

    try:
        contents = await file.read()
        suffix = Path(file.filename or "video").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(contents)
            tmp.flush()
            tmp_path = tmp.name
        cap = cv2.VideoCapture(tmp_path)
        try:
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Impossible d'ouvrir la vidéo")
            fps = cap.get(cv2.CAP_PROP_FPS) or 10
            step = max(1, int(fps * 0.5))
            emotions_per_frame = []
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0 and frame is not None:
                    try:
                        analysis = _deepface_analyze(frame)
                        formatted = _format_emotion_response(analysis)
                        if formatted.get("message") != "Aucun visage détecté":
                            emotions_per_frame.append({
                                "frame": frame_idx,
                                "emotion": formatted["emotion"],
                                "confidence": formatted["confidence"],
                            })
                    except Exception:
                        pass
                frame_idx += 1
        finally:
            cap.release()
            Path(tmp_path).unlink(missing_ok=True)

        if not emotions_per_frame:
            return {
                "emotion": "neutral",
                "confidence": 0.0,
                "all_emotions": {e: 0.0 for e in DEEPFACE_EMOTIONS},
                "model": "deepface",
                "frames_analyzed": 0,
                "per_frame": [],
                "message": "Aucune frame avec visage détecté",
            }
        emotion_counts = Counter(e["emotion"] for e in emotions_per_frame)
        dominant_emotion, count = emotion_counts.most_common(1)[0]
        confidence = count / len(emotions_per_frame)
        return {
            "emotion": dominant_emotion,
            "confidence": round(confidence, 2),
            "all_emotions": None,
            "model": "deepface",
            "frames_analyzed": len(emotions_per_frame),
            "per_frame": emotions_per_frame,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur vidéo: {str(e)}")


# Page de test
TEST_HTML = """
<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Test API Émotions (DeepFace + RAVDESS)</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; max-width: 700px; margin: 2rem auto; padding: 1rem; }
    h1 { color: #333; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem; margin: 1rem 0; }
    .card h2 { margin-top: 0; font-size: 1.1rem; }
    input[type="file"] { margin: 0.5rem 0; }
    button { background: #2563eb; color: white; border: none; padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; }
    button:disabled { background: #94a3b8; cursor: not-allowed; }
    .result { margin-top: 1rem; padding: 1rem; background: #f1f5f9; border-radius: 6px; white-space: pre-wrap; }
    .error { background: #fef2f2; color: #991b1b; }
    .ok { color: #166534; }
  </style>
</head>
<body>
  <h1>Test du modèle d'émotions</h1>
  <p>Vidéo : <strong>DeepFace</strong> | Audio : <strong>RAVDESS</strong></p>
  <p>Uploadez une image, un audio ou une vidéo.</p>

  <div class="card">
    <h2>Image (visage)</h2>
    <input type="file" id="fileImage" accept="image/*">
    <button type="button" id="btnImage">Prédire (image)</button>
    <div id="resultImage" class="result" style="display:none;"></div>
  </div>

  <div class="card">
    <h2>Audio (WAV / MP3)</h2>
    <input type="file" id="fileAudio" accept="audio/*">
    <button type="button" id="btnAudio">Prédire (audio)</button>
    <div id="resultAudio" class="result" style="display:none;"></div>
  </div>

  <div class="card">
    <h2>Vidéo</h2>
    <input type="file" id="fileVideo" accept="video/*">
    <button type="button" id="btnVideo">Prédire (vidéo)</button>
    <div id="resultVideo" class="result" style="display:none;"></div>
  </div>

  <script>
    const base = window.location.origin;
    function showResult(el, text, isError) {
      el.style.display = 'block';
      el.textContent = text;
      el.className = 'result ' + (isError ? 'error' : 'ok');
    }
    async function upload(endpoint, file, resultEl, btn) {
      if (!file) { showResult(resultEl, 'Choisissez un fichier.', true); return; }
      btn.disabled = true;
      resultEl.style.display = 'block';
      resultEl.textContent = 'Envoi...';
      const form = new FormData();
      form.append('file', file);
      try {
        const r = await fetch(base + endpoint, { method: 'POST', body: form });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || r.statusText);
        showResult(resultEl, JSON.stringify(data, null, 2), false);
      } catch (e) {
        showResult(resultEl, 'Erreur: ' + e.message, true);
      }
      btn.disabled = false;
    }
    document.getElementById('btnImage').onclick = () => {
      const f = document.getElementById('fileImage').files[0];
      upload('/predict/image', f, document.getElementById('resultImage'), document.getElementById('btnImage'));
    };
    document.getElementById('btnAudio').onclick = () => {
      const f = document.getElementById('fileAudio').files[0];
      upload('/predict/audio', f, document.getElementById('resultAudio'), document.getElementById('btnAudio'));
    };
    document.getElementById('btnVideo').onclick = () => {
      const f = document.getElementById('fileVideo').files[0];
      upload('/predict/video', f, document.getElementById('resultVideo'), document.getElementById('btnVideo'));
    };
  </script>
</body>
</html>
"""


@app.get("/test", response_class=HTMLResponse)
async def test_page():
    """Page pour tester le modèle (upload image, audio, vidéo)."""
    return HTMLResponse(TEST_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
