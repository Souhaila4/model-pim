"""
Script standalone pour l'analyse d'émotions, soft skills et voix en temps réel via webcam.
- Visage : DeepFace (émotions + 6 critères soft skills)
- Voix : modèle RAVDESS entraîné (analyse micro en direct)
- Capture d'écran dans ./captures/
- Log dans ./logs/emotion_log.csv
"""
import cv2
import time
import threading
from pathlib import Path
from datetime import datetime
from collections import deque
import numpy as np

# Backend DeepFace
from deepface import DeepFace

# Modèle audio RAVDESS (voix temps réel)
import torch
import librosa

try:
    from train_audio_model import AudioEmotionModel
    AUDIO_MODEL_AVAILABLE = True
except Exception:
    AudioEmotionModel = None
    AUDIO_MODEL_AVAILABLE = False

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    sd = None
    SOUNDDEVICE_AVAILABLE = False

# Dossiers de sortie
CAPTURES_DIR = Path(__file__).parent / "captures"
LOGS_DIR = Path(__file__).parent / "logs"
EMOTION_LOG_CSV = LOGS_DIR / "emotion_log.csv"
MODELS_DIR = Path(__file__).parent / "models"

# Audio (RAVDESS) : même config que l'API
SAMPLE_RATE = 22050   # taux pour le modèle (MFCC)
CAPTURE_SR = 44100    # taux capture micro (très supporté sur Windows)
AUDIO_DURATION_SEC = 3
AUDIO_MIN_SEC = 1
N_MFCC = 40
AUDIO_EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Émotions DeepFace (ordre pour les barres)
EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
DETECTOR_BACKEND = "opencv"
ENFORCE_DETECTION = False

# Mapping émotions -> scores par soft skill (même logique qu'api_soft_skills.py)
SOFT_SKILLS_MAPPING = {
    "communication": {"happy": 0.9, "neutral": 0.7, "calm": 0.8, "surprise": 0.6, "sad": 0.3, "angry": 0.2, "fear": 0.3, "disgust": 0.4, "fearful": 0.3, "surprised": 0.6},
    "empathy": {"happy": 0.7, "sad": 0.8, "neutral": 0.5, "calm": 0.9, "fear": 0.6, "angry": 0.2, "disgust": 0.3, "surprise": 0.5, "fearful": 0.7, "surprised": 0.5},
    "confidence": {"happy": 0.8, "neutral": 0.7, "calm": 0.9, "surprise": 0.4, "sad": 0.2, "angry": 0.6, "fear": 0.1, "disgust": 0.3, "fearful": 0.1, "surprised": 0.4},
    "leadership": {"happy": 0.7, "neutral": 0.8, "calm": 0.9, "angry": 0.5, "surprise": 0.5, "sad": 0.3, "fear": 0.2, "disgust": 0.4, "fearful": 0.2, "surprised": 0.5},
    "adaptability": {"happy": 0.7, "surprise": 0.8, "neutral": 0.6, "calm": 0.7, "sad": 0.4, "angry": 0.3, "fear": 0.5, "disgust": 0.4, "fearful": 0.5, "surprised": 0.8},
    "stress_management": {"calm": 0.9, "neutral": 0.8, "happy": 0.7, "sad": 0.4, "angry": 0.2, "fear": 0.1, "surprise": 0.5, "disgust": 0.3, "fearful": 0.1, "surprised": 0.5},
}
SOFT_SKILLS_NAMES = list(SOFT_SKILLS_MAPPING.keys())


class DeepFaceEmotionDetector:
    """
    Détecteur d'émotions temps réel basé sur DeepFace.
    """

    def __init__(self, detector_backend: str = "opencv", analyze_frequency: int = 3):
        """
        Args:
            detector_backend: Backend de détection de visage ('opencv' pour rapidité).
            analyze_frequency: Analyser 1 frame sur N (3 = 1 sur 3).
        """
        self.detector_backend = detector_backend
        self.analyze_frequency = analyze_frequency
        self.frame_count = 0
        self.last_result = None
        self.show_emotions_bars = True
        self.show_soft_skills_bars = True
        self.show_voice = True
        self.fps_deque = deque(maxlen=30)
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._init_emotion_log()

        # Voix : modèle RAVDESS + buffer micro
        self.audio_model = None
        self.audio_buffer = []
        self.audio_lock = threading.Lock()
        self.last_voice_result = None  # {"emotion": str, "confidence": float}
        self.voice_analysis_interval = 25  # analyser la voix tous les N frames
        self.voice_frame_count = 0
        self._audio_thread = None
        self._audio_running = False
        self._audio_actual_sr = SAMPLE_RATE
        self._voice_error_logged = False
        self._load_audio_model()
        if SOUNDDEVICE_AVAILABLE and self.audio_model is not None:
            self._start_audio_stream()

    def _load_audio_model(self):
        """Charge le modèle RAVDESS pour l'analyse de la voix (entraîné)."""
        if not AUDIO_MODEL_AVAILABLE:
            return
        try:
            path = MODELS_DIR / "ravdess_audio_best.pth"
            if not path.exists():
                print("⚠️ Modèle voix RAVDESS non trouvé (ravdess_audio_best.pth). Voix désactivée.")
                return
            self.audio_model = AudioEmotionModel(input_size=40, num_classes=7)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.audio_model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.audio_model.load_state_dict(checkpoint)
            self.audio_model.eval()
            print("✅ Modèle voix RAVDESS chargé (temps réel)")
        except Exception as e:
            print(f"⚠️ Chargement modèle voix: {e}. Voix désactivée.")
            self.audio_model = None

    def _audio_record_loop(self):
        """Thread : trouve un taux d'échantillonnage qui marche, puis enregistre en boucle."""
        # Essayer plusieurs taux (Windows peut refuser 44100)
        for sr in [44100, 22050, 16000, 48000, 11025]:
            try:
                sd.rec(1024, samplerate=sr, channels=1, dtype="float32")
                sd.wait()
                self._audio_actual_sr = sr
                print(f"✅ Micro activé ({sr} Hz → analyse voix)")
                break
            except Exception:
                continue
        else:
            print("⚠️ Micro inaccessible. Vérifiez: Paramètres Windows > Confidentialité > Micro")
            return
        block_samples = int(sr * 0.05)
        max_samples = sr * 5
        while self._audio_running:
            try:
                rec = sd.rec(block_samples, samplerate=sr, channels=1, dtype="float32")
                sd.wait()
                if rec is not None and rec.size > 0:
                    chunk = rec.flatten().tolist()
                    with self.audio_lock:
                        self.audio_buffer.extend(chunk)
                        if len(self.audio_buffer) > max_samples:
                            self.audio_buffer[:] = self.audio_buffer[-max_samples:]
            except Exception as e:
                if not getattr(self, "_audio_thread_error_logged", False):
                    self._audio_thread_error_logged = True
                    print(f"⚠️ Thread micro arrêté: {e}")
                break

    def _start_audio_stream(self):
        """Démarre le thread micro (essaie 44100, 22050, 16000... jusqu'à ce qu'un marche)."""
        self._audio_thread_error_logged = False
        self._audio_actual_sr = CAPTURE_SR
        self._audio_running = True
        self._audio_thread = threading.Thread(target=self._audio_record_loop, daemon=True)
        self._audio_thread.start()

    def _stop_audio_stream(self):
        """Arrête le thread d'enregistrement micro."""
        self._audio_running = False
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=1.0)
            self._audio_thread = None

    def _get_audio_buffer_seconds(self):
        """Retourne la durée du buffer en secondes (pour affichage)."""
        sr = getattr(self, "_audio_actual_sr", CAPTURE_SR) or CAPTURE_SR
        with self.audio_lock:
            n = len(self.audio_buffer)
        return n / sr

    def _process_voice(self):
        """Analyse l'audio : buffer à 44100 Hz → resample 22050 → MFCC → modèle RAVDESS."""
        if self.audio_model is None:
            return
        with self.audio_lock:
            buf = list(self.audio_buffer)
        sr_capture = self._audio_actual_sr
        needed_min = int(sr_capture * AUDIO_MIN_SEC)
        if len(buf) < needed_min:
            return
        take = min(len(buf), int(sr_capture * AUDIO_DURATION_SEC))
        y = np.array(buf[-take:], dtype=np.float32)
        y = librosa.resample(y, orig_sr=sr_capture, target_sr=SAMPLE_RATE)
        needed_samples = SAMPLE_RATE * AUDIO_DURATION_SEC
        if len(y) < needed_samples:
            y = np.pad(y, (0, needed_samples - len(y)), mode="constant", constant_values=0.0)
        else:
            y = y[-needed_samples:]
        try:
            mfccs = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
            mfccs = np.mean(mfccs.T, axis=0).astype(np.float32)
            if mfccs.shape[0] != N_MFCC:
                return
            with torch.no_grad():
                x = torch.FloatTensor(mfccs).unsqueeze(0)
                out = self.audio_model(x)
                probs = torch.softmax(out, dim=1)[0]
                idx = torch.argmax(probs).item()
            self.last_voice_result = {
                "emotion": AUDIO_EMOTION_NAMES[idx],
                "confidence": float(probs[idx]),
            }
        except Exception as e:
            if not getattr(self, "_voice_error_logged", False):
                self._voice_error_logged = True
                print(f"⚠️ Erreur analyse voix: {e}")

    def _init_emotion_log(self):
        """Crée le fichier CSV avec en-têtes si nécessaire (émotion + 6 soft skills)."""
        if not EMOTION_LOG_CSV.exists():
            with open(EMOTION_LOG_CSV, "w", encoding="utf-8") as f:
                f.write("timestamp,emotion,confidence," + ",".join(SOFT_SKILLS_NAMES) + "\n")

    def _log_emotion(self, emotion: str, confidence: float, soft_skills: dict = None):
        """Enregistre une détection dans emotion_log.csv (+ soft skills si fournis)."""
        with open(EMOTION_LOG_CSV, "a", encoding="utf-8") as f:
            line = f"{datetime.now().isoformat()},{emotion},{confidence}"
            if soft_skills:
                line += "," + ",".join(f"{v:.2f}" for v in soft_skills.values())
            f.write(line + "\n")

    @staticmethod
    def _compute_soft_skills(all_emotions: dict) -> dict:
        """Calcule les scores soft skills (0-1) à partir des probabilités d'émotions."""
        scores = {}
        for skill, emotion_weights in SOFT_SKILLS_MAPPING.items():
            total = 0.0
            weight_sum = 0.0
            for emo, prob in all_emotions.items():
                w = emotion_weights.get(emo, 0.5)
                total += w * prob
                weight_sum += prob
            if weight_sum > 0:
                scores[skill] = total / weight_sum
            else:
                scores[skill] = 0.5
            scores[skill] = max(0.0, min(1.0, scores[skill]))
        return scores

    def process_frame(self, frame):
        """
        Analyse le frame avec DeepFace (1 frame sur analyze_frequency).
        Retourne un dict avec 'emotion', 'confidence', 'all_emotions' ou None si pas analysé.
        """
        self.frame_count += 1
        if self.frame_count % self.analyze_frequency != 0:
            return self.last_result

        try:
            analysis = DeepFace.analyze(
                frame,
                actions=["emotion"],
                detector_backend=self.detector_backend,
                enforce_detection=ENFORCE_DETECTION,
                silent=True,
            )
        except Exception:
            return self.last_result

        if not analysis:
            return self.last_result

        first = analysis[0]
        emotions = first.get("emotion") or {}
        all_emotions = {e: emotions.get(e, 0) for e in EMOTION_NAMES}
        for k, v in all_emotions.items():
            if v > 1.0:
                all_emotions[k] = v / 100.0
        dominant = first.get("dominant_emotion", "neutral")
        conf = all_emotions.get(dominant, 0.0)
        if conf > 1.0:
            conf = conf / 100.0

        soft_skills = self._compute_soft_skills(all_emotions)
        self.last_result = {
            "emotion": dominant,
            "confidence": conf,
            "all_emotions": all_emotions,
            "soft_skills": soft_skills,
            "region": first.get("region"),
        }
        self._log_emotion(dominant, conf, soft_skills)
        return self.last_result

    def draw_results(self, frame, results):
        """
        Dessine sur le frame :
        - Rectangle vert autour du visage
        - Émotion dominante au-dessus du rectangle
        - Barres des 7 émotions sur le côté droit (si show_emotions_bars)
        - FPS en haut à gauche
        - Instructions en bas
        """
        h, w = frame.shape[:2]
        # FPS
        if self.fps_deque:
            fps = len(self.fps_deque) / (self.fps_deque[-1] - self.fps_deque[0]) if len(self.fps_deque) > 1 else 0
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Voix (modèle RAVDESS temps réel)
        if self.show_voice:
            if self.last_voice_result:
                v = self.last_voice_result
                cv2.putText(frame, f"Voix: {v['emotion']} {v['confidence']:.2f}", (w - 280, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
            elif self.audio_model is not None:
                buf_sec = self._get_audio_buffer_seconds()
                cv2.putText(frame, f"Voix: buffer {buf_sec:.1f}s...", (w - 280, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.rectangle(frame, (w - 285, 8), (w - 5, 48), (50, 50, 50), 1)

        if results is None:
            cv2.putText(frame, "No face", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self._draw_instructions(frame, h)
            return

        emotion = results["emotion"]
        confidence = results["confidence"]
        region = results.get("region")
        if region:
            x, y, rw, rh = region.get("x", 0), region.get("y", 0), region.get("w", 0), region.get("h", 0)
            cv2.rectangle(frame, (int(x), int(y)), (int(x + rw), int(y + rh)), (0, 255, 0), 2)
            cv2.putText(frame, f"{emotion} {confidence:.2f}", (x, max(0, y - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f"{emotion} {confidence:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if self.show_emotions_bars and results.get("all_emotions"):
            self._draw_emotion_bars(frame, results["all_emotions"], w)
        if self.show_soft_skills_bars and results.get("soft_skills"):
            self._draw_soft_skills_bars(frame, results["soft_skills"])

        self._draw_instructions(frame, h)

    def _draw_emotion_bars(self, frame, all_emotions: dict, frame_width: int):
        """Dessine les barres de progression des 7 émotions sur le côté droit."""
        bar_x = frame_width - 180
        bar_width = 120
        bar_height = 12
        start_y = 60
        for i, emo in enumerate(EMOTION_NAMES):
            y = start_y + i * (bar_height + 4)
            cv2.putText(frame, emo[:6], (bar_x - 55, y + bar_height - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            val = all_emotions.get(emo, 0)
            if val > 1.0:
                val = val / 100.0
            fill_w = int(bar_width * min(1.0, val))
            cv2.rectangle(frame, (bar_x, y), (bar_x + bar_width, y + bar_height), (80, 80, 80), 1)
            cv2.rectangle(frame, (bar_x, y), (bar_x + fill_w, y + bar_height), (0, 255, 0), -1)

    def _draw_soft_skills_bars(self, frame, soft_skills: dict):
        """Dessine les 6 critères soft skills sur le côté gauche (barres + labels)."""
        bar_x = 10
        bar_width = 140
        bar_height = 14
        start_y = 55
        for i, skill in enumerate(SOFT_SKILLS_NAMES):
            y = start_y + i * (bar_height + 2)
            label = skill.replace("_", " ")[:12]
            cv2.putText(frame, label, (bar_x, y + bar_height - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            val = soft_skills.get(skill, 0.0)
            fill_w = int(bar_width * min(1.0, val))
            cv2.rectangle(frame, (bar_x + 95, y), (bar_x + 95 + bar_width, y + bar_height), (60, 60, 60), 1)
            cv2.rectangle(frame, (bar_x + 95, y), (bar_x + 95 + fill_w, y + bar_height), (255, 200, 0), -1)
            cv2.putText(frame, f"{val:.0%}", (bar_x + 95 + bar_width + 5, y + bar_height - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1)

    def _draw_instructions(self, frame, height: int):
        """Affiche les raccourcis en bas de l'image."""
        y = height - 20
        cv2.putText(frame, "Q: Quit | S: Screenshot | E: Emotions | T: Soft skills | V: Voice", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def run(self):
        """Boucle principale : capture webcam, analyse, affichage, gestion des touches."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Impossible d'ouvrir la webcam.")
            return

        print("Webcam démarrée. Q: quitter | S: capture | E: émotions | T: soft skills | V: voix")
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            results = self.process_frame(frame)
            self.voice_frame_count += 1
            if self.voice_frame_count >= self.voice_analysis_interval:
                self.voice_frame_count = 0
                self._process_voice()
            self.draw_results(frame, results)
            self.fps_deque.append(t0)

            cv2.imshow("Emotion Detection (DeepFace)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                break
            if key == ord("s") or key == ord("S"):
                path = CAPTURES_DIR / f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Capture sauvegardée: {path}")
            if key == ord("e") or key == ord("E"):
                self.show_emotions_bars = not self.show_emotions_bars
            if key == ord("t") or key == ord("T"):
                self.show_soft_skills_bars = not self.show_soft_skills_bars
            if key == ord("v") or key == ord("V"):
                self.show_voice = not self.show_voice

        self._stop_audio_stream()
        cap.release()
        cv2.destroyAllWindows()
        print("Session terminée.")


def main():
    detector = DeepFaceEmotionDetector(detector_backend=DETECTOR_BACKEND, analyze_frequency=3)
    detector.run()


if __name__ == "__main__":
    main()
