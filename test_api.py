"""
Tests pour l'API FastAPI de reconnaissance d'émotions (DeepFace + RAVDESS).
- /predict/image : format réponse avec emotion, confidence, all_emotions, model
- /predict/webcam : même format que /predict/image
- /predict/audio : modèle RAVDESS (si disponible)

Pour exécuter tous les tests, installer : pip install deepface tensorflow
"""
import io
import sys

import pytest
from fastapi.testclient import TestClient

# Import api_emotion seulement si deepface est installé (sinon skip tout le module)
try:
    from api_emotion import app, DEEPFACE_EMOTIONS
except ModuleNotFoundError as e:
    if "deepface" in str(e).lower():
        pytest.skip(
            "deepface non installé. Installer avec: pip install deepface tensorflow",
            allow_module_level=True,
        )
    raise

client = TestClient(app)


def test_root():
    """GET / retourne la liste des endpoints et version."""
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert "endpoints" in data
    assert "/predict/image" in data["endpoints"]
    assert "/predict/webcam" in data["endpoints"]
    assert data.get("video_model") == "deepface"


def test_health():
    """GET /health indique deepface pour vidéo et état de l'audio."""
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["models"]["video"] == "deepface"
    assert "audio" in data["models"]


def _make_fake_image(size=(100, 100)):
    """Génère une image RGB minimal (fichier PNG en mémoire)."""
    try:
        from PIL import Image
        img = Image.new("RGB", size, color=(128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return None


def test_predict_image_structure():
    """
    POST /predict/image retourne le format attendu :
    emotion, confidence, all_emotions (7 émotions), model.
    Aucun visage sur une image factice -> message ou émotion par défaut.
    """
    img_bytes = _make_fake_image()
    if not img_bytes:
        pytest.skip("PIL non disponible")
    r = client.post("/predict/image", files={"file": ("test.png", img_bytes, "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert "emotion" in data
    assert "confidence" in data
    assert "all_emotions" in data
    assert "model" in data
    assert data["model"] == "deepface"
    for emo in DEEPFACE_EMOTIONS:
        assert emo in data["all_emotions"]
    assert isinstance(data["confidence"], (int, float))
    assert data["emotion"] in DEEPFACE_EMOTIONS or data.get("message")


def test_predict_webcam_structure():
    """
    POST /predict/webcam accepte une image (frame) et retourne le même format que /predict/image.
    """
    img_bytes = _make_fake_image()
    if not img_bytes:
        pytest.skip("PIL non disponible")
    r = client.post("/predict/webcam", files={"file": ("frame.png", img_bytes, "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert "emotion" in data
    assert "confidence" in data
    assert "all_emotions" in data
    assert data["model"] == "deepface"


def test_predict_image_no_file():
    """POST /predict/image sans fichier -> 422."""
    r = client.post("/predict/image")
    assert r.status_code == 422


def test_predict_audio():
    """
    POST /predict/audio : si modèle RAVDESS chargé, retourne emotion, confidence, model=ravdess.
    Sinon 503. On envoie un petit WAV factice pour tester la structure ou le 503.
    """
    # Fichier WAV minimal (44 bytes header + un peu de données)
    wav_minimal = (
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x22\x56\x00\x00\x44\xac\x00\x00"
        b"\x02\x00\x10\x00data\x00\x00\x00\x00"
    )
    r = client.post("/predict/audio", files={"file": ("test.wav", wav_minimal, "audio/wav")})
    if r.status_code == 503:
        detail = r.json().get("detail", "")
        assert "audio" in detail.lower() or "non disponible" in detail.lower()
        return
    assert r.status_code == 200
    data = r.json()
    assert "emotion" in data
    assert "confidence" in data
    assert data["model"] == "ravdess"


def test_test_page():
    """GET /test retourne du HTML."""
    r = client.get("/test")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    assert "Test" in r.text or "test" in r.text.lower()
