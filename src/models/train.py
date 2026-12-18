import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    AUDIO_DURATION_SECONDS,
    AUDIO_OFFSET_SECONDS,
    DATASET_PATH,
    EVALUATION_RESULTS_PATH,
    MODEL_PATH,
    SAMPLE_RATE,
    SUPPORTED_EMOTIONS,
)
from src.data.dataset import find_audio_files, split_by_actor  # noqa: E402
from src.features.feature_extractor import extract_features, load_audio  # noqa: E402
from src.models.evaluate import evaluate_predictions, save_evaluation_results  # noqa: E402


TEST_ACTOR_IDS = {21, 22, 23, 24}
RANDOM_STATE = 42


def extract_record_features(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows = []
    labels = []
    actor_ids = []

    for record in records:
        audio, sr = load_audio(
            record["path"],
            sample_rate=SAMPLE_RATE,
            offset_seconds=AUDIO_OFFSET_SECONDS,
            duration_seconds=AUDIO_DURATION_SECONDS,
        )
        feature_rows.append(extract_features(audio, sr))
        labels.append(record["emotion"])
        actor_ids.append(record["actor_id"])

    return (
        np.asarray(feature_rows),
        np.asarray(labels),
        np.asarray(actor_ids),
    )


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", SelectKBest(score_func=f_classif)),
            ("scale", StandardScaler()),
            ("svm", SVC(random_state=RANDOM_STATE)),
        ]
    )


def tune_pipeline(
    features: np.ndarray,
    labels: np.ndarray,
    actor_ids: np.ndarray,
) -> RandomizedSearchCV:
    parameter_space = [
        {
            "select__k": [20, 40, 80, 120, "all"],
            "svm__kernel": ["linear"],
            "svm__C": [0.1, 1, 10, 100],
            "svm__class_weight": [None, "balanced"],
        },
        {
            "select__k": [20, 40, 80, 120, "all"],
            "svm__kernel": ["rbf"],
            "svm__C": [0.1, 1, 10, 100],
            "svm__gamma": ["scale", 0.01, 0.001, 0.0001],
            "svm__class_weight": [None, "balanced"],
        },
    ]
    grouped_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    search = RandomizedSearchCV(
        build_pipeline(),
        param_distributions=parameter_space,
        n_iter=12,
        scoring="f1_macro",
        cv=grouped_cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        error_score="raise",
    )
    search.fit(features, labels, groups=actor_ids)
    return search


def main() -> None:
    records = find_audio_files(DATASET_PATH, SUPPORTED_EMOTIONS)
    training_records, test_records = split_by_actor(records, TEST_ACTOR_IDS)

    training_features, training_labels, training_actor_ids = extract_record_features(
        training_records
    )
    test_features, test_labels, _ = extract_record_features(test_records)

    search = tune_pipeline(training_features, training_labels, training_actor_ids)
    test_predictions = search.predict(test_features)
    labels = sorted(set(training_labels))

    results = evaluate_predictions(test_labels, test_predictions, labels)
    results.update(
        {
            "methodology": "Speaker-independent actor split: actors 01-20 tuning/training, 21-24 final test.",
            "grouped_cross_validation": "StratifiedGroupKFold with 5 folds on training actors only.",
            "training_actor_ids": sorted({record["actor_id"] for record in training_records}),
            "test_actor_ids": sorted({record["actor_id"] for record in test_records}),
            "training_samples": len(training_records),
            "test_samples": len(test_records),
            "best_parameters": search.best_params_,
            "best_grouped_cv_f1_macro": float(search.best_score_),
            "randomized_search_iterations": 12,
        }
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    save_evaluation_results(results, EVALUATION_RESULTS_PATH)

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation: {EVALUATION_RESULTS_PATH}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
