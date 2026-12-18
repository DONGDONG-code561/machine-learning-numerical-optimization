"""A transparent XOR network and a library-based handwritten-digit classifier."""
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import binary_metrics, plt, save_figure
from .numerics import TinyMLP


def neural_networks(out, seed=42, digit=5):
    if digit not in range(10):
        raise ValueError("digit must be an integer from 0 to 9")
    X_xor = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])
    tiny = TinyMLP(seed=seed).fit(X_xor, y_xor)
    probabilities = tiny.predict_proba(X_xor)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].semilogy(tiny.loss_curve_, color="#2563eb")
    axes[0].set(xlabel="Gradient update", ylabel="Binary cross-entropy", title="XOR training loss")
    xx, yy = np.meshgrid(np.linspace(-0.25, 1.25, 180), np.linspace(-0.25, 1.25, 180))
    zz = tiny.predict_proba(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    contour = axes[1].contourf(xx, yy, zz, levels=np.linspace(0, 1, 11), cmap="coolwarm", alpha=0.8)
    axes[1].scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, cmap="coolwarm", edgecolors="black", s=85, vmin=0, vmax=1)
    axes[1].set(xlabel="x1", ylabel="x2", title="XOR: fitted probability on the input plane")
    fig.colorbar(contour, ax=axes[1], label="P(class 1)")
    save_figure(fig, out, "xor_learning.png")

    digits = load_digits()
    y = (digits.target == digit).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed
    )
    X_train, X_test = digits.data[train_idx], digits.data[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(10, 10), activation="logistic", solver="sgd",
            learning_rate_init=0.05, momentum=0.9, batch_size=64,
            max_iter=3000, n_iter_no_change=40, tol=1e-5,
            early_stopping=False, random_state=seed,
        )),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    # Preserve warnings in the report and console instead of silently discarding them.
    for warning in caught:
        warnings.warn(str(warning.message), warning.category)
    pred = model.predict(X_test)
    metrics = binary_metrics(y_test, pred, model.predict_proba(X_test)[:, 1])
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline = binary_metrics(y_test, dummy.predict(X_test))
    network = model.named_steps["model"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(network.loss_curve_, color="#2563eb")
    axes[0].set(xlabel="Epoch", ylabel="Training objective", title="Digits MLP training")
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=[f"Not {digit}", str(digit)], ax=axes[1],
        colorbar=False, cmap="Blues",
    )
    axes[1].grid(False)
    axes[1].set_title(f"Held-out test set | accuracy: {metrics['accuracy']:.3f}")
    save_figure(fig, out, "digits_training.png")
    return {
        "xor": {
            "architecture": "2 inputs, 4 tanh hidden units, 1 sigmoid output",
            "optimizer": "full-batch gradient descent", "learning_rate": 0.1, "epochs": 8000,
            "inputs": X_xor.tolist(), "targets": y_xor.tolist(),
            "fitted_probabilities": probabilities.tolist(),
            "truth_table_fit_accuracy": float(np.mean((probabilities >= 0.5) == y_xor)),
            "final_training_loss": float(tiny.loss_curve_[-1]),
            "scope": "Fit to the four XOR truth-table entries; this is not a held-out generalization test.",
        },
        "digits": {
            "dataset": "scikit-learn Digits (8 x 8 images, 1797 samples); not MNIST",
            "positive_digit": digit, "train_size": len(train_idx), "test_size": len(test_idx),
            "train_indices": train_idx.tolist(), "test_indices": test_idx.tolist(),
            "positive_test_samples": int(y_test.sum()),
            "settings": {"hidden_layer_sizes": [10, 10], "activation": "logistic",
                         "solver": "sgd", "learning_rate_init": 0.05, "momentum": 0.9,
                         "batch_size": 64, "max_iter": 3000, "tol": 1e-5,
                         "n_iter_no_change": 40, "early_stopping": False},
            "epochs_run": int(network.n_iter_), "convergence_warnings": convergence_warnings,
            "test_metrics": metrics, "majority_baseline": baseline,
        },
        "figures": ["xor_learning.png", "digits_training.png"],
    }
