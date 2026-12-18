from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SUPPORTED_EMOTIONS
from src.data.dataset import find_audio_files, split_by_actor
from src.features.feature_extractor import FEATURE_COUNT, extract_features


def test_supported_dataset_count_and_actor_split():
    records = find_audio_files(PROJECT_ROOT / "Ravdess", SUPPORTED_EMOTIONS)
    training_records, test_records = split_by_actor(records, {21, 22, 23, 24})

    assert len(records) == 672
    assert len(training_records) == 560
    assert len(test_records) == 112
    assert {record["actor_id"] for record in training_records}.isdisjoint(
        {record["actor_id"] for record in test_records}
    )


def test_feature_vector_dimension_and_finite_values():
    sample_rate = 22050
    audio = np.zeros(sample_rate, dtype=np.float64)
    audio[::100] = 0.1

    features = extract_features(audio, sample_rate)

    assert features.shape == (FEATURE_COUNT,)
    assert np.all(np.isfinite(features))
