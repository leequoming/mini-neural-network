class Sequential:
    def __init__(self, layers: list):
        self.layers = list(layers)
        self.optimizer = None
        self.loss = None
        self.history = None

    def forward(self, X, training=False):
        for layer in self.layers:
            X = layer.forward(X, training)
        return X

    def backward(self):
        pass

    def parameters(self):
        pass

    def compile(self):
        """Initialize the loss function"""
        pass

    def fit(self):
        pass

    def predic(self):
        pass

    def evaluate(self):
        pass


class Multiply:
    def forward(self, X, training = False):
        return X * 2

class Add:
    def forward(self, X, training = False):
        return X + 1

class Adam:
    pass


class Optimizer:
    def __init__(self, lr: int):
        self.lr = lr

    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self):
        pass