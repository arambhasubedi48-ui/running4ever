"""A NumPy binary classifier with explicit gradients and train-only scaling.

Call windows on one continuous movement sequence at a time. Force provides
labels externally. The network never reads force, timestamps or participant IDs.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]
Parameters = dict[str, Matrix]


def _matrix(X: ArrayLike) -> Matrix:
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty, finite matrix of samples by features")
    return values


def windows(X: ArrayLike, radius: int) -> Matrix:
    """Flatten [past, center, future] for each row, extending endpoint rows."""
    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Window radius must be a nonnegative integer")
    values = _matrix(X)
    if radius == 0:
        return values
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    blocks = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=0)
    return blocks.transpose(0, 2, 1).reshape(len(values), -1)


def matrix_product(left: Matrix, right: Matrix) -> Matrix:
    """Manual sum of outer products for small independent gradient checks."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("Matrix product requires compatible inner dimensions")
    result = np.zeros((left.shape[0], right.shape[1]))
    for k in range(left.shape[1]):
        result += left[:, k, None] * right[None, k, :]
    return result


def sigmoid(logits: ArrayLike) -> Matrix:
    """Evaluate the logistic function using only nonpositive exponents."""
    z = np.asarray(logits, dtype=float)
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0, exp) / (1.0 + exp)


def binary_cross_entropy(logits: ArrayLike, y: ArrayLike) -> float:
    """Mean BCE for binary labels, evaluated on logits to avoid taking log(0)."""
    z = np.asarray(logits, dtype=float)
    target = np.asarray(y)
    if (
        z.shape != target.shape
        or not z.size
        or not np.all((target == 0) | (target == 1))
    ):
        raise ValueError("Provide one binary target per logit with identical shapes")
    return float(np.mean(np.logaddexp(0.0, np.where(target == 1, -z, z))))


class Adam:
    """In-place Adam with one shared batch counter for every weight and bias."""

    def __init__(self, params: Parameters):
        self.params = params
        self.first = {name: np.zeros_like(value) for name, value in params.items()}
        self.second = {name: np.zeros_like(value) for name, value in params.items()}
        self.step_count = 0

    def step(self, gradients: Parameters, learning_rate: float) -> None:
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        self.step_count += 1
        for key, grad in gradients.items():
            self.first[key] = beta1 * self.first[key] + (1 - beta1) * grad
            self.second[key] = beta2 * self.second[key] + (1 - beta2) * grad**2
            m_hat = self.first[key] / (1 - beta1**self.step_count)
            v_hat = self.second[key] / (1 - beta2**self.step_count)
            self.params[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)


class MLP:
    """Dense ReLU network with a single contact logit. Rows are observations."""

    def __init__(
        self, input_dim: int, hidden: tuple[int, ...] = (64, 32), seed: int = 42
    ):
        self.widths = (input_dim, *hidden, 1)
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in self.widths):
            raise ValueError("Layer widths must be positive integers")
        self.seed = int(seed)
        self.layers = len(self.widths) - 1
        self._reset()

    def _reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.params: Parameters = {}
        for i, (fan_in, fan_out) in enumerate(zip(self.widths, self.widths[1:])):
            # ReLU discards the negative half of the hidden preactivations.
            gain_squared = 2.0 if i < self.layers - 1 else 1.0
            std = np.sqrt(gain_squared / fan_in)
            self.params[f"W{i}"] = self.rng.normal(0, std, (fan_in, fan_out))
            self.params[f"b{i}"] = np.zeros(fan_out)
        self.mean = np.zeros(self.widths[0])
        self.scale = np.ones(self.widths[0])
        self.best_epoch = 0
        self.history: list[dict[str, float | int]] = []

    def _samples(self, X: ArrayLike, y: ArrayLike) -> tuple[Matrix, Matrix]:
        values = _matrix(X)
        labels = np.asarray(y, dtype=float)
        if values.shape[1] != self.widths[0]:
            raise ValueError("Feature count differs from model input dimension")
        if labels.shape != (len(values),) or not np.all((labels == 0) | (labels == 1)):
            raise ValueError("Expected a vector of one binary target per row")
        return values, labels

    def _forward(
        self, X: Matrix, multiply: Callable[[Matrix, Matrix], Matrix] = np.matmul
    ) -> tuple[Matrix, list[Matrix]]:
        """Keep the input of each layer for the chain rule. X is standardized."""
        inputs = [X]
        for i in range(self.layers):
            z = multiply(inputs[-1], self.params[f"W{i}"]) + self.params[f"b{i}"]
            if i < self.layers - 1:
                inputs.append(np.maximum(z, 0.0))
        return z[:, 0], inputs

    def _gradients(self, X: Matrix, y: Matrix, l2: float) -> Parameters:
        logits, inputs = self._forward(X)
        delta = ((sigmoid(logits) - y) / len(y))[:, None]
        gradients = {}
        for i in reversed(range(self.layers)):
            weight = self.params[f"W{i}"]
            gradients[f"W{i}"] = inputs[i].T @ delta + l2 * weight
            gradients[f"b{i}"] = delta.sum(axis=0)
            if i:
                # The previous hidden activation also records its ReLU mask.
                delta = (delta @ weight.T) * (inputs[i] > 0)
        return gradients

    def gradient_check(
        self, X: ArrayLike, y: ArrayLike, *, l2: float = 0.0, epsilon: float = 1e-5
    ) -> float:
        """Maximum absolute analytic vs. central difference error on a tiny network.

        Use continuous test inputs away from ReLU kinks. Each scalar parameter
        requires two full forward passes. Standardization is held fixed.
        """
        if epsilon <= 0 or l2 < 0 or not np.isfinite([epsilon, l2]).all():
            raise ValueError("Need positive finite epsilon and nonnegative finite L2")
        values, labels = self._samples(X, y)
        scaled = (values - self.mean) / self.scale
        gradients = self._gradients(scaled, labels, l2)

        def objective() -> float:
            logits, _ = self._forward(scaled, multiply=matrix_product)
            penalty = sum(np.sum(self.params[f"W{i}"] ** 2) for i in range(self.layers))
            return binary_cross_entropy(logits, labels) + 0.5 * l2 * penalty

        max_error = 0.0
        for name, value in self.params.items():
            for index in np.ndindex(value.shape):
                original = value[index]
                try:
                    value[index] = original + epsilon
                    plus = objective()
                    value[index] = original - epsilon
                    minus = objective()
                finally:
                    value[index] = original
                numerical = (plus - minus) / (2 * epsilon)
                error = abs(numerical - gradients[name][index])
                if not np.isfinite(error):
                    raise FloatingPointError("Nonfinite gradient or objective")
                max_error = max(max_error, error)
        return float(max_error)

    def _logits(self, values: Matrix) -> Matrix:
        # Bound peak memory during full-epoch scoring on long recordings.
        chunk = 4096
        output = np.empty(len(values))
        for start in range(0, len(values), chunk):
            batch = (values[start : start + chunk] - self.mean) / self.scale
            output[start : start + chunk] = self._forward(batch)[0]
        if not np.all(np.isfinite(output)):
            raise FloatingPointError(
                "Nonfinite network output. Check input scale and learning rate"
            )
        return output

    def predict_proba(self, X: ArrayLike) -> Matrix:
        """Return one contact probability per unstandardized feature row."""
        values = _matrix(X)
        if values.shape[1] != self.widths[0]:
            raise ValueError("Feature count differs from model input dimension")
        return sigmoid(self._logits(values))

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        X_val: ArrayLike,
        y_val: ArrayLike,
        *,
        epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        patience: int = 5,
        l2: float = 1e-5,
        optimizer: str = "adam",
        decay: float = 0.0,
    ) -> "MLP":
        """Train from the seed, restoring the epoch of lowest validation BCE.

        Loss history contains unpenalized BCE of each split after each epoch.
        Weight gradients include L2. Use distinct runners for the two splits.
        """
        counts = (epochs, batch_size, patience)
        if any(not isinstance(n, (int, np.integer)) or n <= 0 for n in counts):
            raise ValueError(
                "Epochs, batch size and patience must be positive integers"
            )
        if (
            not np.isfinite([learning_rate, l2, decay]).all()
            or learning_rate <= 0
            or min(l2, decay) < 0
        ):
            raise ValueError(
                "Require finite positive learning rate and nonnegative L2 and decay"
            )
        if optimizer not in ("adam", "sgd"):
            raise ValueError("Choose optimizer='adam' or 'sgd'")
        train, labels = self._samples(X, y)
        val, targets = self._samples(X_val, y_val)
        self._reset()
        self.mean = train.mean(axis=0)
        self.scale = train.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0
        adam = Adam(self.params) if optimizer == "adam" else None
        best_loss = np.inf

        for epoch in range(1, epochs + 1):
            rate = learning_rate / (1 + decay * (epoch - 1))
            order = self.rng.permutation(len(train))
            for start in range(0, len(train), batch_size):
                rows = order[start : start + batch_size]
                batch = (train[rows] - self.mean) / self.scale
                gradients = self._gradients(batch, labels[rows], l2)
                if adam is not None:
                    adam.step(gradients, rate)
                else:
                    for key, grad in gradients.items():
                        self.params[key] -= rate * grad

            loss = binary_cross_entropy(self._logits(train), labels)
            val_loss = binary_cross_entropy(self._logits(val), targets)
            self.history.append(
                {
                    "epoch": epoch,
                    "loss": loss,
                    "val_loss": val_loss,
                    "learning_rate": rate,
                }
            )
            if val_loss < best_loss:
                best_loss = val_loss
                self.best_epoch = epoch
                best = {key: value.copy() for key, value in self.params.items()}
            elif epoch - self.best_epoch >= patience:
                break

        self.params = best
        return self

    def save(self, path: str | Path) -> None:
        """Write an inference snapshot, including the feature scaler and history."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                widths=self.widths,
                seed=self.seed,
                mean=self.mean,
                scale=self.scale,
                best_epoch=self.best_epoch,
                history=json.dumps(self.history),
                **self.params,
            )

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        """Load arrays without unpickling objects. Calling fit starts fresh."""
        with np.load(path, allow_pickle=False) as archive:
            widths = archive["widths"].tolist()
            model = cls(widths[0], tuple(widths[1:-1]), seed=archive["seed"].item())
            for key, expected in {
                **model.params,
                "mean": model.mean,
                "scale": model.scale,
            }.items():
                data = archive[key]
                if data.shape != expected.shape or not np.isfinite(data).all():
                    raise ValueError(f"Invalid model array {key}")
                expected[:] = data
            if np.any(model.scale <= 0):
                raise ValueError("Feature scales must be positive")
            model.history = json.loads(archive["history"].item())
            model.best_epoch = archive["best_epoch"].item()
            return model
