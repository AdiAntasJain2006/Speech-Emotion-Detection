from pathlib import Path


def parse_ravdess_filename(audio_path: Path) -> tuple[int, str]:
    """Return the actor ID and RAVDESS emotion code from a filename."""
    parts = audio_path.name.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected RAVDESS filename: {audio_path.name}")

    actor_id = int(parts[-1].split(".")[0])
    emotion_code = parts[2]
    return actor_id, emotion_code


def find_audio_files(dataset_path: Path, supported_emotions: dict[str, str]) -> list[dict]:
    """Find supported RAVDESS recordings and their labels and actor IDs."""
    records = []
    for audio_path in sorted(dataset_path.glob("Actor_*/*.wav")):
        actor_id, emotion_code = parse_ravdess_filename(audio_path)
        if emotion_code not in supported_emotions:
            continue

        records.append(
            {
                "path": str(audio_path),
                "emotion": supported_emotions[emotion_code],
                "actor_id": actor_id,
            }
        )

    if not records:
        raise RuntimeError(f"No supported audio files found in {dataset_path}")

    return records


def split_by_actor(
    records: list[dict],
    test_actor_ids: set[int],
) -> tuple[list[dict], list[dict]]:
    """Separate records using actor IDs, without allowing actors to overlap."""
    training_records = [record for record in records if record["actor_id"] not in test_actor_ids]
    test_records = [record for record in records if record["actor_id"] in test_actor_ids]

    training_actors = {record["actor_id"] for record in training_records}
    test_actors = {record["actor_id"] for record in test_records}
    if training_actors & test_actors:
        raise RuntimeError("Training and test actor sets overlap.")

    if not training_records or not test_records:
        raise RuntimeError("Both training and test splits must contain recordings.")

    return training_records, test_records
