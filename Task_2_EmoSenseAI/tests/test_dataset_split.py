from src.data_loader import AudioRecord
from src.dataset_split import (
    TEST_ACTORS,
    TRAIN_ACTORS,
    VALIDATION_ACTORS,
    split_records_by_actor,
)


def _record(actor_id: int) -> AudioRecord:
    return AudioRecord(
        path=__import__("pathlib").Path(f"Actor_{actor_id:02d}") / "sample.wav",
        actor_id=actor_id,
        emotion_code="01",
        emotion="neutral",
        sample_rate=16000,
        channels=1,
        sample_width=2,
        frames=48000,
    )


def test_actor_splits_are_disjoint():
    records = tuple(_record(actor_id) for actor_id in range(1, 25))
    split = split_records_by_actor(records)
    train_actors = {record.actor_id for record in split.train}
    validation_actors = {record.actor_id for record in split.validation}
    test_actors = {record.actor_id for record in split.test}
    assert train_actors == set(TRAIN_ACTORS)
    assert validation_actors == set(VALIDATION_ACTORS)
    assert test_actors == set(TEST_ACTORS)
    assert train_actors.isdisjoint(validation_actors)
    assert train_actors.isdisjoint(test_actors)
    assert validation_actors.isdisjoint(test_actors)
