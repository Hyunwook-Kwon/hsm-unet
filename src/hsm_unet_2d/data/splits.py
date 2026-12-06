from __future__ import annotations

from dataclasses import dataclass
from random import Random

RATIO_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class SplitRatios:
    train: float
    validation: float
    test: float

    def __post_init__(self) -> None:
        if abs(self.train + self.validation + self.test - 1.0) > RATIO_TOLERANCE:
            raise InvalidSplitRatiosError(total=self.train + self.validation + self.test)


@dataclass(frozen=True, slots=True)
class GroupSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InvalidSplitRatiosError(Exception):
    total: float


def grouped_split(
    group_ids: tuple[str, ...],
    *,
    ratios: SplitRatios,
    seed: int,
) -> GroupSplit:
    unique_groups = sorted(set(group_ids))
    Random(seed).shuffle(unique_groups)
    count = len(unique_groups)
    train_count = round(count * ratios.train)
    validation_count = round(count * ratios.validation)
    train_end = train_count
    validation_end = train_end + validation_count
    return GroupSplit(
        train=tuple(unique_groups[:train_end]),
        validation=tuple(unique_groups[train_end:validation_end]),
        test=tuple(unique_groups[validation_end:]),
    )
