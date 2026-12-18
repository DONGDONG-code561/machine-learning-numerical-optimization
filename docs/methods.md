# Methods and experiment design

## 1. Classification

Iris is converted into a binary task: virginica is positive and the other two species are negative. All four features are used. A stratified 75%/25% split is fixed by the run seed. KNN searches k in {1, 3, 5, 7, 9, 11, 13, 15} using five-fold stratified training CV with balanced accuracy as the selection metric. StandardScaler is fitted inside each fold. Logistic regression uses the newton-cg solver and fixed L2 regularization with C = 1; it is not an unregularized reproduction of the lecture example.

Both classifiers and a majority-class baseline are evaluated on the same test split. The report includes accuracy, balanced accuracy, positive-class F1 and confusion matrices. JSON also records ROC AUC for these models.

## 2. Regression

Generate 40 training and 200 independent test samples from x uniformly distributed on [-2, 2], with y = x² + ε and ε normally distributed with standard deviation 0.2. Compare degrees 1, 2 and 18, plus degree-18 ridge regression. Degree 2 is a simple reference matching the known synthetic signal; it is not inferred from test data.

Ridge selects alpha from 10⁻⁴ through 10² using five-fold training CV and MSE. Polynomial expansion and standardization are inside each pipeline. Each plot panel retains its full prediction range and has its own y-axis scale; numerical MSE provides a consistent comparison when an unregularized curve oscillates strongly.

## 3. Numerical optimization

The quadratic objective is

$$f(x)=\tfrac12 x^TQx-b^Tx,\qquad \nabla f(x)=Qx-b,$$

where Q is symmetric positive definite. Fixed-step GD uses α = 1/λmax(Q). Exact-line-search steepest descent uses

$$\alpha_k=\frac{g_k^Tg_k}{g_k^TQg_k}.$$

Linear conjugate gradient updates residuals and conjugate directions. The implementation checks the explicit residual Qx − b for stopping. All three use the criterion ||Qx − b|| ≤ tol max(1, ||b||), with tol = 10⁻⁸ in the comparison. A direct linear solve supplies the reference.

For a dense n × n matrix, fixed-step gradient descent uses one matrix-vector product per iteration by reusing the gradient computed for the stopping rule. Steepest descent adds one product for the line search. Conjugate gradient also uses two products per iteration here, one for the direction update and one to check the true residual. Each iteration costs O(n²) time, and storing k iterates costs O(kn) space in addition to the O(n²) matrix. The Cholesky check and the fixed-step eigenvalue check each cost O(n³) before iteration starts. The convergence plot compares iteration counts on a small example.

The feature-scaling example compares equivalent least-squares problems before and after standardization. It records Hessian condition numbers and iterations to a common prediction-RMSE threshold of 10⁻⁶ relative to the direct least-squares fit. Raw gradient norms in differently scaled coordinates are not treated as comparable error measures. These are training optimization diagnostics, not out-of-sample regression scores.

SGD minimizes ||Xw − y||²/(2n), samples by reshuffling each epoch, and uses αₑ = 0.03/(1 + e/20) over 1,500 epochs. It is compared with `numpy.linalg.lstsq`. Dense matrix solves and eigendecompositions are appropriate here because the examples are deliberately small.

## 4. Neural networks

### XOR

The explicit NumPy model has two inputs, four tanh hidden units and one sigmoid output. It uses full-batch gradient descent on binary cross-entropy, with 8,000 updates and learning rate 0.1. The loss is evaluated from logits with `logaddexp` to avoid taking logs of rounded probabilities. Central finite differences independently check every parameter gradient.

The four truth-table entries are the full fitting set. The output-space plot illustrates the learned extension between these inputs; there are no labels between the corners and no claim of held-out generalization.

### Digits

The dataset contains 1,797 images with 64 pixel features. The target is one chosen digit versus the other nine. The default digit is 5 and the CLI accepts 0–9. Use a stratified 75%/25% split and fit StandardScaler only on training samples.

The scikit-learn MLP has two hidden layers of ten logistic units. It uses SGD with learning rate 0.05, momentum 0.9, batches of 64, tolerance 10⁻⁵ and up to 3,000 epochs. Training stops after 40 epochs without sufficient training-objective improvement; `early_stopping=False`, so the test set never controls training duration. Convergence warnings, if any, are retained in the report.

Hyperparameters are fixed for this demonstration. There is no claim that the architecture is optimal. Settings differ from the original lecture notebooks, so the original 98.44% result is not carried into this project's report.

## References

- [scikit-learn: common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [scikit-learn: MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)

The supplied course exercises provided the project themes; see [provenance](provenance.md) for the mapping.
