"""Actor-isolated train, validation, and test splits for RAVDESS records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.data_loader import AudioRecord

TRAIN_ACTORS = frozenset(range(1, 17))
VALIDATION_ACTORS = frozenset(range(17, 21))
TEST_ACTORS = frozenset(range(21, 25))


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[AudioRecord, ...]
    validation: tuple[AudioRecord, ...]
    test: tuple[AudioRecord, ...]


def split_records_by_actor(records: Iterable[AudioRecord]) -> DatasetSplit:
    """Partition records by the fixed actor ranges, preserving input order."""
    train: list[AudioRecord] = []
    validation: list[AudioRecord] = []
    test: list[AudioRecord] = []

    for record in records:
        if record.actor_id in TRAIN_ACTORS:
            train.append(record)
        elif record.actor_id in VALIDATION_ACTORS:
            validation.append(record)
        elif record.actor_id in TEST_ACTORS:
            test.append(record)
        else:
            raise ValueError(f"actor id outside RAVDESS range: {record.actor_id}")

    split = DatasetSplit(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
    )
    actor_sets = (
        {record.actor_id for record in split.train},
        {record.actor_id for record in split.validation},
        {record.actor_id for record in split.test},
    )
    if (
        actor_sets[0] & actor_sets[1]
        or actor_sets[0] & actor_sets[2]
        or actor_sets[1] & actor_sets[2]
    ):
        raise RuntimeError("actor leakage detected between dataset splits")
    return split
