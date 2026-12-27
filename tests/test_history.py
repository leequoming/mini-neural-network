import pytest

from mini_nn.history import EpochResult, History


def test_history_append_and_access() -> None:
    history = History()
    record1 = EpochResult(1, 0.90, 0.45, 0.95, 0.40)
    history.append(record1)
    assert len(history) == 1
    assert history[0] == record1
    record2 = EpochResult(2, 0.70, 0.60, 0.78, 0.55)
    history.append(record2)
    assert len(history) == 2
    assert history[1] == record2
    record3 = EpochResult(3, 0.50, 0.75, 0.60, 0.70)
    history.append(record3)
    assert len(history) == 3
    assert history[2] == record3
    record4 = EpochResult(4, 0.35, 0.85, 0.45, 0.80)
    history.append(record4)
    assert len(history) == 4
    assert history[3] == record4
    record5 = EpochResult(5, 0.20, 0.95, 0.38, 0.88)
    history.append(record5)
    assert len(history) == 5
    assert history[4] == record5
    assert history[-1] == record5
    assert history[-5] == record1
    with pytest.raises(IndexError):
        history[5]
    with pytest.raises(IndexError):
        history[-6]


def test_history_clear() -> None:
    history = History()
    record1 = EpochResult(1, 0.90, 0.45, 0.95, 0.40)
    history.append(record1)
    assert len(history) == 1
    history.clear()
    assert len(history) == 0


def test_history_iter() -> None:
    history = History()
    record1 = EpochResult(1, 0.90, 0.45, 0.95, 0.40)
    record2 = EpochResult(2, 0.70, 0.60, 0.78, 0.55)
    record3 = EpochResult(3, 0.50, 0.75, 0.60, 0.70)
    history.append(record1)
    history.append(record2)
    history.append(record3)
    expected = [record1, record2, record3]
    actual = list(history)
    assert actual == expected


def test_history_contains() -> None:
    history = History()
    record1 = EpochResult(1, 0.90, 0.45, 0.95, 0.40)
    record2 = EpochResult(2, 0.70, 0.60, 0.78, 0.55)
    record3 = EpochResult(3, 0.50, 0.75, 0.60, 0.70)
    history.append(record1)
    assert record1 in history
    assert record3 not in history
    assert record2 not in history
    history.clear()
    assert record1 not in history
    assert record2 not in history


def test_history_repr() -> None:
    history = History()
    assert repr(history) == f"History({history.records})"
    record1 = EpochResult(1, 0.90, 0.45, 0.95, 0.40)
    record2 = EpochResult(2, 0.70, 0.60, 0.78, 0.55)
    record3 = EpochResult(3, 0.50, 0.75, 0.60, 0.70)
    history.append(record1)
    history.append(record2)
    history.append(record3)
    assert repr(history) == f"History({[record1, record2, record3]})"


def test_history_best() -> None:
    history = History()
    with pytest.raises(ValueError):
        history.best()

    record1 = EpochResult(1, 0.80, 0.50, 0.90, 0.45)
    record2 = EpochResult(2, 0.30, 0.85, 0.40, 0.80)
    record3 = EpochResult(3, 0.45, 0.95, 0.50, 0.90)
    history.append(record1)
    history.append(record2)
    history.append(record3)

    assert history.best() == record2
    assert history.best(key=lambda r: -r.accuracy) == record3
