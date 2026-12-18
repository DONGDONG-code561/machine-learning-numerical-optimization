# Project interview questions

Use these prompts to explain the decisions in this repository without reading from the code. For each answer, state the mathematical reason, the implementation choice, and how you would test it.

## Model evaluation

1. Why is `StandardScaler` inside the KNN pipeline used by `GridSearchCV`? What leakage would occur if it were fitted before the train/test split or cross-validation?
2. The Iris experiment reports accuracy, balanced accuracy and positive-class F1. What does each measure, and why can the majority baseline have reasonable accuracy but zero positive-class F1?
3. The degree-18 polynomial has lower training MSE than the quadratic model but much higher test MSE. Explain this through model capacity and variance. How does ridge regression change the optimization objective?
4. The regression target is generated from a known quadratic. Why is the degree-2 model included, and why should the ridge parameter be selected using training folds rather than the test set?

## Numerical optimization

5. Derive the gradient and Hessian of `0.5 * x.T @ Q @ x - b.T @ x`. Why does positive definiteness give a unique minimizer?
6. Derive the exact line-search step `(g.T @ g) / (g.T @ Q @ g)` for steepest descent. What condition makes the denominator positive?
7. What work and memory does one iteration of the dense gradient-descent and conjugate-gradient implementations use? Why can conjugate gradient finish in at most `n` iterations in exact arithmetic, yet take more in floating-point arithmetic?
8. Why can feature standardization accelerate gradient descent even when it leaves the set of representable least-squares predictions unchanged? Why does this project compare prediction RMSE instead of raw gradient norms across the two parameterizations?
9. Derive the per-sample SGD update for the half mean squared error. How do shuffling and the decaying learning rate affect the optimization path?

## Neural networks and engineering

10. Derive the output and hidden-layer gradients of the XOR network from binary cross-entropy with logits. Why is `logaddexp` more stable than taking the logarithm of a computed sigmoid probability?
11. How does the finite-difference test check backpropagation? What epsilon and tolerance trade-offs arise from truncation and floating-point error?
12. Why is fitting the four XOR truth-table entries not evidence of generalization? How is the Digits evaluation different?
13. What information in `metrics.json` helps reproduce a run? Which sources of variation remain even with a fixed seed?

For a coding follow-up, implement one solver or gradient check on a small example, then explain its stopping rule, time complexity and space complexity.
