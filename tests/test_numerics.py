"""Check numerical properties against independent analytic or finite-difference references."""
import unittest

import numpy as np

from ml_lab.numerics import TinyMLP, conjugate_gradient, gradient_descent, least_squares_sgd


class QuadraticSolverTests(unittest.TestCase):
    def test_solvers_match_direct_solution(self):
        rng = np.random.default_rng(3)
        A = rng.normal(size=(6, 6))
        Q = A.T @ A + np.eye(6)
        b = rng.normal(size=6)
        reference = np.linalg.solve(Q, b)
        for solver in [gradient_descent, conjugate_gradient]:
            with self.subTest(solver=solver.__name__):
                result = solver(Q, b, tol=1e-10)
                self.assertTrue(result.converged)
                np.testing.assert_allclose(result.x, reference, atol=1e-8, rtol=0)

    def test_fixed_step_loss_is_nonincreasing(self):
        Q = np.array([[3.0, 1.0], [1.0, 2.0]])
        b = np.array([1.0, -2.0])
        result = gradient_descent(Q, b, step_size=0.25)
        loss = np.einsum("ni,ij,nj->n", result.path, Q, result.path) / 2 - result.path @ b
        self.assertTrue(result.converged)
        self.assertTrue(np.all(np.diff(loss) <= 1e-12))

    def test_exact_initial_solution_and_iteration_limit(self):
        for solver in [gradient_descent, conjugate_gradient]:
            result = solver(np.eye(2), np.array([1.0, 2.0]), x0=np.array([1.0, 2.0]))
            self.assertEqual(result.iterations, 0)
            self.assertTrue(result.converged)
        limited = gradient_descent(np.diag([1.0, 20.0]), np.ones(2), step_size=0.01, max_iter=1)
        self.assertFalse(limited.converged)

    def test_invalid_problem_and_unstable_step_rejected(self):
        with self.assertRaises(ValueError):
            conjugate_gradient(np.diag([1, -1]), np.ones(2))
        with self.assertRaises(ValueError):
            gradient_descent(np.eye(2), np.ones(2), step_size=3)
        with self.assertRaises(ValueError):
            gradient_descent(np.array([[1, 2], [0, 1]]), np.ones(2))

    def test_sgd_recovers_noiseless_linear_coefficients(self):
        rng = np.random.default_rng(10)
        X = np.column_stack([np.ones(100), rng.normal(size=(100, 2))])
        expected = np.array([1.0, 2.0, -0.5])
        w, loss = least_squares_sgd(X, X @ expected, epochs=100, seed=7)
        np.testing.assert_allclose(w, expected, atol=1e-7, rtol=0)
        self.assertLess(loss[-1], loss[0] * 1e-10)


class NetworkTests(unittest.TestCase):
    def test_backpropagation_matches_central_differences(self):
        network = TinyMLP(seed=7)
        X = np.array([[0.2, -0.5], [1.0, 0.3], [-0.1, 0.7]])
        y = np.array([1, 0, 1])
        _, gradients = network.loss_and_gradients(X, y)
        epsilon = 1e-6
        for name, values in network.params.items():
            numerical = np.zeros_like(values)
            for index in np.ndindex(values.shape):
                old = values[index]
                values[index] = old + epsilon
                plus = network.loss_and_gradients(X, y)[0]
                values[index] = old - epsilon
                minus = network.loss_and_gradients(X, y)[0]
                values[index] = old
                numerical[index] = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(gradients[name], numerical, atol=1e-8, rtol=1e-5)

    def test_xor_truth_table_is_fit(self):
        X = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 1, 1, 0])
        network = TinyMLP(seed=42).fit(X, y, epochs=5000)
        np.testing.assert_array_equal(network.predict_proba(X) >= 0.5, y)
        self.assertLess(network.loss_curve_[-1], 0.05)

    def test_large_logits_have_finite_loss_and_gradients(self):
        network = TinyMLP(seed=0)
        network.params["b2"][:] = 1000
        loss, gradients = network.loss_and_gradients(np.zeros((2, 2)), np.array([0, 1]))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(g).all() for g in gradients.values()))


if __name__ == "__main__":
    unittest.main()
