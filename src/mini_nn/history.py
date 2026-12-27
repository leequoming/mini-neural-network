from collections.abc import Callable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class EpochResult:
    """Store training and validation metrics for one epoch."""

    epoch: int
    loss: float
    accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None


class History:
    """Container for training results across epochs."""

    def __init__(self) -> None:
        """Initialize an empty training history."""
        self.records: list[EpochResult] = []

    def append(self, epoch: EpochResult) -> None:
        """Append an epoch result to the history."""
        self.records.append(epoch)

    def __len__(self) -> int:
        """Return the number of recorded epochs."""
        return len(self.records)

    def __iter__(self) -> Iterator[EpochResult]:
        """Return an iterator over recorded epoch results."""
        return iter(self.records)

    def __contains__(self, find: object) -> bool:
        """Check whether an epoch result is present in the history."""
        return find in self.records

    def __getitem__(self, key: int) -> EpochResult:
        """Return an epoch result by index."""
        return self.records[key]

    def __repr__(self) -> str:
        """Return a string representation of the history."""
        return f'History({self.records})'

    def clear(self) -> None:
        """Remove all recorded epoch results."""
        self.records.clear()

    def best(
        self,
        key: Callable[[EpochResult], float] | None = None,
    ) -> EpochResult:
        """Return the epoch result with the smallest key value."""
        if not self.records:
            raise ValueError("History is empty")
        if key is None:
            return min(self.records, key=lambda record: record.loss)
        return min(self.records, key=key)
