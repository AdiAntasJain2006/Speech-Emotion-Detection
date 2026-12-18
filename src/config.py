from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Ravdess"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "emotion_pipeline.joblib"
EVALUATION_RESULTS_PATH = ARTIFACTS_DIR / "evaluation_results.json"

SAMPLE_RATE = 22050
AUDIO_OFFSET_SECONDS = 0.5
AUDIO_DURATION_SECONDS = 5.0

SUPPORTED_EMOTIONS = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}
