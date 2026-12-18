import librosa
import numpy as np


FEATURE_COUNT = 201


def load_audio(
    audio_path: str,
    sample_rate: int,
    offset_seconds: float,
    duration_seconds: float,
) -> tuple[np.ndarray, int]:
    """Load mono audio and reject recordings that contain no usable samples."""
    audio, sr = librosa.load(
        audio_path,
        sr=sample_rate,
        mono=True,
        offset=offset_seconds,
        duration=duration_seconds,
    )
    audio = np.asarray(audio, dtype=np.float64)

    if audio.size == 0:
        raise ValueError(f"Audio file contains no usable samples: {audio_path}")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Audio file contains invalid samples: {audio_path}")

    return audio, sr


def extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """Extract a fixed 201-value audio feature vector."""
    if audio.size == 0:
        raise ValueError("Cannot extract features from empty audio.")

    features = []

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40, n_fft=2048)
    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)

    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))
    features.extend(np.mean(delta, axis=1))
    features.extend(np.mean(delta_delta, axis=1))

    rms = librosa.feature.rms(y=audio)
    features.extend([np.mean(rms), np.std(rms)])

    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)

    features.extend([np.mean(spectral_centroid), np.std(spectral_centroid)])
    features.extend([np.mean(spectral_bandwidth), np.std(spectral_bandwidth)])
    features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
    features.extend(np.mean(spectral_contrast, axis=1))

    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))

    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=audio)
    features.extend([np.mean(zero_crossing_rate), np.std(zero_crossing_rate)])

    feature_vector = np.asarray(features, dtype=np.float64)
    if feature_vector.shape != (FEATURE_COUNT,):
        raise RuntimeError(
            f"Expected {FEATURE_COUNT} features, got {feature_vector.shape[0]}."
        )
    if not np.all(np.isfinite(feature_vector)):
        raise ValueError("Feature extraction produced NaN or infinite values.")

    return feature_vector
