from dataclasses import dataclass

@dataclass(frozen=True)
class EpochResult:
    epoch: int
    loss: float
    accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None


class History:
    def __init__(self) -> None:
        self.records: list[EpochResult] = []

    def append(self, epoch: EpochResult) -> None:
        self.records.append(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def __contains__(self, find) -> bool:
        return find in self.records

    def __getitem__(self, key) -> EpochResult:
        return self.records[key]

    def __repr__(self) -> str:
        return f'History({self.records})'

    def clear(self) -> None:
        self.records.clear()
