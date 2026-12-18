"""Experiments in convergence, conditioning and least-squares optimization."""
import numpy as np

from .common import plt, save_figure
from .numerics import conjugate_gradient, gradient_descent, least_squares_sgd


def optimization(out, seed=42):
    Q = np.array([[3.0, 0, 1], [0, 4, 2], [1, 2, 3]])
    b = np.array([1.0, 0, 1])
    exact = np.linalg.solve(Q, b)
    results = {
        "fixed_step_gd": gradient_descent(Q, b, step_size=1 / np.linalg.eigvalsh(Q)[-1]),
        "steepest_descent": gradient_descent(Q, b),
        "conjugate_gradient": conjugate_gradient(Q, b),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    scores = {}
    for name, result in results.items():
        ax.semilogy(np.maximum(result.gradient_norms, 1e-16), label=name.replace("_", " "))
        scores[name] = {
            "iterations": result.iterations, "converged": result.converged,
            "solution_l2_error": float(np.linalg.norm(result.x - exact)),
            "final_gradient_norm": float(result.gradient_norms[-1]),
        }
    ax.set(xlabel="Iteration", ylabel="Gradient norm", title="Solving the same positive-definite quadratic")
    ax.legend()
    save_figure(fig, out, "quadratic_convergence.png")

    # Feature scales differ, but both models represent the same least-squares fit.
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(100, 2)) * np.array([30.0, 1.0])
    y = 4 + raw @ np.array([0.3, 2.0]) + rng.normal(0, 0.2, 100)
    scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    matrices = {"unscaled": np.column_stack([np.ones(100), raw]), "standardized": np.column_stack([np.ones(100), scaled])}
    scale_scores = {}
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, X in matrices.items():
        q, rhs = X.T @ X / len(X), X.T @ y / len(X)
        reference = np.linalg.lstsq(X, y, rcond=None)[0]
        result = gradient_descent(q, rhs, tol=1e-10)
        # Prediction differences have the same units in both parameterizations.
        prediction_error = np.linalg.norm((result.path - reference) @ X.T, axis=1) / np.sqrt(len(X))
        ax.semilogy(np.maximum(prediction_error, 1e-16), label=name)
        reached = np.flatnonzero(prediction_error <= 1e-6)
        scale_scores[name] = {
            "hessian_condition_number": float(np.linalg.cond(q)),
            "iterations": result.iterations, "converged": result.converged,
            "iterations_to_prediction_rmse_1e-6": int(reached[0]) if len(reached) else None,
            "final_prediction_rmse_to_reference": float(prediction_error[-1]),
        }
    ax.set(xlabel="Iteration", ylabel="Prediction RMSE relative to least-squares fit", title="Feature scaling and steepest-descent convergence")
    ax.legend()
    save_figure(fig, out, "feature_scaling.png")

    X = matrices["standardized"]
    reference = np.linalg.lstsq(X, y, rcond=None)[0]
    w, losses = least_squares_sgd(X, y, seed=seed)
    reference_loss = np.mean((X @ reference - y) ** 2) / 2
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.semilogy(losses, label="SGD loss")
    ax.axhline(reference_loss, color="#f97316", linestyle="--", label="Least-squares reference")
    ax.set(xlabel="Epoch", ylabel="Half mean squared error", title="Stochastic gradient descent for least squares")
    ax.legend()
    save_figure(fig, out, "sgd_loss.png")
    return {
        "quadratic_matrix": Q.tolist(), "quadratic_rhs": b.tolist(),
        "quadratic_relative_tolerance": 1e-8, "quadratic": scores,
        "feature_scaling": scale_scores,
        "scaling_note": "Compare prediction RMSE, not raw gradient norms across differently scaled coordinates.",
        "sgd": {"epochs": 1500, "initial_learning_rate": 0.03,
                "decay": "0.03 / (1 + epoch / 20)", "train_samples": len(X),
                "final_loss": float(losses[-1]), "reference_loss": float(reference_loss),
                "coefficient_l2_error": float(np.linalg.norm(w - reference))},
        "figures": ["quadratic_convergence.png", "feature_scaling.png", "sgd_loss.png"],
    }
