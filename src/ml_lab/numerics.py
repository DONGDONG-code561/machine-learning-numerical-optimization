"""Educational NumPy implementations of solvers and backpropagation.

Quadratic solvers minimize 0.5 * x.T @ Q @ x - b.T @ x for SPD Q.
These small dense implementations prioritize clarity over large-scale performance.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass
class SolverResult:
    x: np.ndarray
    gradient_norms: np.ndarray
    path: np.ndarray
    converged: bool

    @property
    def iterations(self) -> int:
        return len(self.gradient_norms) - 1


def _quadratic_inputs(Q, b, x0, tol, max_iter):
    Q, b = np.asarray(Q, dtype=float), np.asarray(b, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1] or Q.shape[0] == 0:
        raise ValueError("Q must be a nonempty square matrix")
    if b.shape != (Q.shape[0],):
        raise ValueError("b must be a one-dimensional vector matching Q")
    if not np.isfinite(Q).all() or not np.isfinite(b).all():
        raise ValueError("Q and b must be finite")
    if not np.allclose(Q, Q.T, rtol=1e-12, atol=1e-12):
        raise ValueError("Q must be symmetric")
    try:
        np.linalg.cholesky(Q)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Q must be positive definite") from exc
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float, copy=True)
    if x.shape != b.shape or not np.isfinite(x).all():
        raise ValueError("x0 must be a finite vector matching b")
    if not np.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError("tol and max_iter must be positive")
    return Q, b, x


def gradient_descent(Q, b, x0=None, *, step_size=None, tol=1e-8, max_iter=20000):
    """Fixed-step GD, or steepest descent with exact quadratic line search.

    The stopping rule is ||Qx-b|| <= tol * max(1, ||b||).
    A supplied step must lie in (0, 2/lambda_max(Q)).
    """
    Q, b, x = _quadratic_inputs(Q, b, x0, tol, max_iter)
    if step_size is not None:
        if not np.isfinite(step_size) or not 0 < step_size < 2 / np.linalg.eigvalsh(Q)[-1]:
            raise ValueError("step_size must be in the stable interval (0, 2/lambda_max)")
    target = tol * max(1.0, np.linalg.norm(b))
    g = Q @ x - b
    path, norms = [x.copy()], [np.linalg.norm(g)]
    for _ in range(max_iter):
        if norms[-1] <= target:
            break
        alpha = step_size if step_size is not None else (g @ g) / (g @ Q @ g)
        x = x - alpha * g
        g = Q @ x - b
        path.append(x.copy())
        norms.append(np.linalg.norm(g))
    return SolverResult(x, np.asarray(norms), np.asarray(path), bool(norms[-1] <= target))


def conjugate_gradient(Q, b, x0=None, *, tol=1e-8, max_iter=20000):
    """Linear conjugate gradient with an explicit residual check at each step."""
    Q, b, x = _quadratic_inputs(Q, b, x0, tol, max_iter)
    target = tol * max(1.0, np.linalg.norm(b))
    r = b - Q @ x
    d = r.copy()
    rr = r @ r
    path, norms = [x.copy()], [np.linalg.norm(r)]
    for _ in range(max_iter):
        if norms[-1] <= target:
            break
        Qd = Q @ d
        curvature = d @ Qd
        if curvature <= 0 or not np.isfinite(curvature):
            raise FloatingPointError("CG encountered nonpositive curvature")
        alpha = rr / curvature
        x = x + alpha * d
        r = r - alpha * Qd
        new_rr = r @ r
        path.append(x.copy())
        norms.append(np.linalg.norm(Q @ x - b))
        if norms[-1] <= target:
            break
        # Restart if recurrence residuals have underflowed before the true residual.
        if new_rr == 0:
            r = b - Q @ x
            new_rr = r @ r
            d = r.copy()
        else:
            d = r + (new_rr / rr) * d
        rr = new_rr
    return SolverResult(x, np.asarray(norms), np.asarray(path), bool(norms[-1] <= target))


def least_squares_sgd(X, y, *, seed=42, epochs=1500, learning_rate=0.03):
    """Mini-batch-size-one SGD for ||Xw-y||^2/(2n).

    Shuffle each epoch and decay the step as learning_rate/(1 + epoch/20).
    Return final coefficients and the full-data loss recorded after each epoch.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or len(X) == 0 or y.shape != (len(X),):
        raise ValueError("Expected nonempty X[n, p] and y[n]")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must be finite")
    if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    history = [float(np.mean((X @ w - y) ** 2) / 2)]
    for epoch in range(epochs):
        rate = learning_rate / (1 + epoch / 20)
        for i in rng.permutation(len(X)):
            w -= rate * X[i] * (X[i] @ w - y[i])
        history.append(float(np.mean((X @ w - y) ** 2) / 2))
    return w, np.asarray(history)


class TinyMLP:
    """One tanh hidden layer and a sigmoid output, trained with full-batch GD.

    Binary cross-entropy is computed directly from logits with logaddexp.
    Gradients are written explicitly to expose the chain rule.
    """

    def __init__(self, n_inputs=2, n_hidden=4, seed=42):
        if n_inputs < 1 or n_hidden < 1:
            raise ValueError("Layer sizes must be positive")
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(n_inputs), (n_inputs, n_hidden)),
            "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, 1)),
            "b2": np.zeros(1),
        }

    def _forward(self, X):
        hidden = np.tanh(np.asarray(X) @ self.params["W1"] + self.params["b1"])
        logits = (hidden @ self.params["W2"] + self.params["b2"]).ravel()
        return hidden, logits

    def predict_proba(self, X):
        return expit(self._forward(X)[1])

    def loss_and_gradients(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) == 0 or X.shape[1] != self.params["W1"].shape[0]:
            raise ValueError("X must be a nonempty matrix matching the input layer")
        if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must be a binary vector with one label per sample")
        if not np.isfinite(X).all():
            raise ValueError("X must be finite")
        hidden, logits = self._forward(X)
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        delta2 = ((expit(logits) - y) / len(X))[:, None]
        delta1 = (delta2 @ self.params["W2"].T) * (1 - hidden**2)
        grads = {
            "W1": X.T @ delta1,
            "b1": delta1.sum(axis=0),
            "W2": hidden.T @ delta2,
            "b2": delta2.sum(axis=0),
        }
        return float(loss), grads

    def fit(self, X, y, *, epochs=8000, learning_rate=0.1):
        if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        self.loss_curve_ = []
        for _ in range(epochs):
            loss, gradients = self.loss_and_gradients(X, y)
            self.loss_curve_.append(loss)
            for name in self.params:
                self.params[name] -= learning_rate * gradients[name]
        self.loss_curve_.append(self.loss_and_gradients(X, y)[0])
        return self
