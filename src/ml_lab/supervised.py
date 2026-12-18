"""Classification and regression experiments with held-out evaluation."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import ConfusionMatrixDisplay, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .common import binary_metrics, plt, save_figure


def classification(out, seed=42):
    iris = load_iris()
    # Use all four features; positive class is virginica, as in the course example.
    X, y = iris.data, (iris.target == 2).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed
    )
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    knn = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
        {"model__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15]},
        cv=cv, scoring="balanced_accuracy", n_jobs=1, error_score="raise",
    )
    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "knn": knn,
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(solver="newton-cg", C=1.0, max_iter=1000)),
        ]),
    }
    scores = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores[name] = binary_metrics(y_test, pred, model.predict_proba(X_test)[:, 1])
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["Other", "Virginica"], ax=ax,
            colorbar=False, cmap="Blues",
        )
        ax.grid(False)
        ax.set_title(f"{name.replace('_', ' ').title()}\nAccuracy: {scores[name]['accuracy']:.3f}")
    fig.suptitle("Iris binary classification | held-out test set")
    save_figure(fig, out, "confusion_matrices.png")
    means, stds = knn.cv_results_["mean_test_score"], knn.cv_results_["std_test_score"]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    ax.errorbar([p["model__n_neighbors"] for p in knn.cv_results_["params"]], means, yerr=stds, fmt="o-", capsize=4)
    ax.set(xlabel="Number of neighbours", ylabel="Balanced accuracy", title="KNN: training-only five-fold cross-validation")
    save_figure(fig, out, "knn_cross_validation.png")
    return {
        "dataset": "scikit-learn Iris; virginica versus other species; all four features",
        "train_size": len(train_idx), "test_size": len(test_idx),
        "train_indices": train_idx.tolist(), "test_indices": test_idx.tolist(),
        "cv_folds": 5, "selection_metric": "balanced_accuracy",
        "knn_best_k": int(knn.best_params_["model__n_neighbors"]),
        "knn_best_cv_balanced_accuracy": float(knn.best_score_),
        "logistic_settings": {"solver": "newton-cg", "C": 1.0, "penalty": "l2"},
        "test_metrics": scores,
        "figures": ["confusion_matrices.png", "knn_cross_validation.png"],
    }


def polynomial_model(degree, estimator):
    """Fit both the polynomial transform and scaler inside each training fold."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("model", estimator),
    ])


def regression(out, seed=42):
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-2, 2, (40, 1))
    y_train = X_train[:, 0] ** 2 + rng.normal(0, 0.2, 40)
    X_test = rng.uniform(-2, 2, (200, 1))
    y_test = X_test[:, 0] ** 2 + rng.normal(0, 0.2, 200)
    ridge = GridSearchCV(
        polynomial_model(18, Ridge()),
        {"model__alpha": np.logspace(-4, 2, 7)},
        cv=KFold(5, shuffle=True, random_state=seed), scoring="neg_mean_squared_error",
        n_jobs=1, error_score="raise",
    )
    models = {
        "linear": polynomial_model(1, LinearRegression()),
        "quadratic": polynomial_model(2, LinearRegression()),
        "polynomial_18": polynomial_model(18, LinearRegression()),
        "ridge_18": ridge,
    }
    grid = np.linspace(-2, 2, 500).reshape(-1, 1)
    scores = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (name, model) in zip(axes.ravel(), models.items()):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores[name] = {
            "train_mse": float(mean_squared_error(y_train, model.predict(X_train))),
            "test_mse": float(mean_squared_error(y_test, pred)),
            "test_r2": float(r2_score(y_test, pred)),
        }
        ax.scatter(X_train[:, 0], y_train, s=20, alpha=0.65, color="#64748b", label="Training data")
        ax.plot(grid[:, 0], grid[:, 0] ** 2, "--", color="#0f172a", label="True function")
        ax.plot(grid[:, 0], model.predict(grid), color="#2563eb", label="Fitted model")
        ax.set(xlabel="x", ylabel="y", title=f"{name.replace('_', ' ').title()} | test MSE: {scores[name]['test_mse']:.3g}")
        # Keep all predictions visible; each panel has its own y-axis scale.
        ax.legend(fontsize=8)
    fig.suptitle("Polynomial regression and regularisation | independent noisy test samples")
    save_figure(fig, out, "regression_fits.png")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    positions = np.arange(len(models))
    ax.bar(positions - 0.18, [scores[n]["train_mse"] for n in models], width=0.36, label="Train")
    ax.bar(positions + 0.18, [scores[n]["test_mse"] for n in models], width=0.36, label="Test")
    ax.set_xticks(positions, [n.replace("_", " ") for n in models])
    ax.set(yscale="log", ylabel="Mean squared error (log scale)", title="Training and test errors")
    ax.legend()
    save_figure(fig, out, "regression_errors.png")
    return {
        "dataset": "Synthetic y = x^2 + Gaussian noise; x uniform on [-2, 2]",
        "noise_standard_deviation": 0.2, "train_size": 40, "test_size": 200,
        "cv_folds": 5, "ridge_best_alpha": float(ridge.best_params_["model__alpha"]),
        "ridge_best_cv_mse": float(-ridge.best_score_), "metrics": scores,
        "figures": ["regression_fits.png", "regression_errors.png"],
    }
