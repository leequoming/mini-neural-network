class Callback:
    def on_train_begin(self, model: Sequential) -> None:
        pass

    def on_epoch_begin(self, model: Sequential, epoch: int) -> None:
        pass

    def on_train_begin(self, result: EpochResult) -> None:
        pass

    def on_epoch_end(self, model: Sequential, result: EpochResult) -> bool:
        pass

    def on_train_end(self, model: Sequential, history: History) -> None:
        pass
