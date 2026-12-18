# Machine Learning Models and Numerical Optimization

A course-based Python project connecting mathematical formulations, numerical algorithms and model evaluation. The experiments cover classification, polynomial regression, iterative optimization and neural networks.

[中文说明](README.zh-CN.md) · [Reference results](results/seed42/report.md) · [Methods and experiment design](docs/methods.md)

[Project interview questions](docs/interview.md)

## What this project does

| Module | Implementation | Main question |
| --- | --- | --- |
| Classification | KNN with five-fold grid search; logistic regression; majority baseline | How do we select a classifier using training data and evaluate it on unseen samples? |
| Regression | Linear, quadratic and degree-18 polynomial regression; ridge regularization | How do model complexity and regularization affect training and test error? |
| Numerical optimization | NumPy gradient descent, exact-line-search steepest descent, conjugate gradient and SGD | How do iterative solutions compare with direct solutions, and how does feature scaling affect convergence? |
| Neural networks | Explicit NumPy backpropagation on XOR; scikit-learn MLP on Digits | How does a network learn a nonlinear mapping, and how should an imbalanced classification task be evaluated? |

## Reference results

| Experiment | Observation at seed 42 |
| --- | --- |
| Quadratic optimization | Conjugate gradient met the residual tolerance in 3 iterations on the 3 × 3 problem. Steepest descent took 44 and fixed-step gradient descent took 80. |
| Feature scaling | Standardization reduced the Hessian condition number from about 1,060 to 1.37 and reduced the iterations to reach the same prediction error from 30 to 9. |
| Polynomial regression | For degree 18, ridge reduced held-out MSE from 14.91 to 0.056. The degree-2 reference achieved 0.042. |
| Digit recognition | On 450 held-out images, the digit-5 MLP reached 98.54% balanced accuracy and 95.74% positive-class F1. The majority baseline reached 50.00% and 0.00%, respectively. |

![Gradient norm by iteration for three solvers on the same quadratic](results/seed42/optimization/quadratic_convergence.png)

## Quick start

Use Python 3.10 or later. The checked-in reference run uses Python 3.10 and the versions in `requirements-tested.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements-tested.txt
python run_experiments.py --experiment all --seed 42 --output artifacts
```

For compatible dependency ranges instead of the reference versions, install with `python -m pip install -r requirements.txt`.

Once dependencies are installed, the experiments run without downloading datasets. Iris and Digits are bundled with scikit-learn, and the regression/optimization data are generated locally. The Digits task uses **8 × 8 images, not MNIST**. See the [official Digits dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

Open `artifacts/report.md` to view the results. This directory also contains `metrics.json` and nine PNG figures. Each run records the seed, dependency versions, settings and classification split indices. A subsequent run using the same output folder replaces the summary and the selected experiments' figures; use a new folder to keep separate runs.

You can also run individual modules:

```bash
python run_experiments.py --experiment classification
python run_experiments.py --experiment regression
python run_experiments.py --experiment optimization
python run_experiments.py --experiment neural_networks --digit 4

# Installed command-line entry point:
ml-lab --experiment all --seed 42 --output artifacts/seed42
```

The default digit is **5**. `--digit 4` changes the positive class to match the digit-4 exercise. Both use scikit-learn; TensorFlow is not required.

## Evaluation design

- Split Iris and Digits into stratified training/test sets before fitting any learned preprocessing.
- Fit preprocessing inside pipelines; KNN and ridge hyperparameters are selected by five-fold cross-validation on training data only.
- Report accuracy, balanced accuracy and positive-class F1, alongside a majority-class baseline. This is particularly relevant to one-digit-versus-rest classification.
- Treat XOR as a four-point truth-table fitting exercise. Do not duplicate the four points into nominally separate training and test sets or interpret that fit as evidence of generalization.
- Compare quadratic solvers with `numpy.linalg.solve` and least-squares fits with `numpy.linalg.lstsq`; avoid explicitly forming a matrix inverse.
- Check the handwritten neural-network gradients using central finite differences.

The split/pipeline design follows scikit-learn's [guidance on avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html).

## Results and interpretation

The [reference report](results/seed42/report.md) and [machine-readable metrics](results/seed42/metrics.json) were generated from this repository with seed 42. They are new runs, not copied notebook outputs. See [validation notes](docs/validation.md) for the checks performed.

These small experiments demonstrate implementation and evaluation methods. A single split or synthetic example does not establish a generally superior model. Fixed seeds aid reproducibility; results can vary with dependency versions, numerical libraries and hardware. Runtime is not used as a performance claim.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests check direct-solution agreement, objective decrease for a stable GD step, invalid inputs, noiseless SGD recovery, finite-difference gradient agreement, numerical stability of the logistic loss, XOR fitting, and CLI report generation. The GitHub Actions workflow is configured to run these tests and the complete experiments on Python 3.10 and 3.12; local validation details are recorded separately.

## Repository layout

```text
src/ml_lab/
  numerics.py          # NumPy solvers and explicit backpropagation
  supervised.py        # Classification and regression experiments
  optimization.py      # Convergence and conditioning experiments
  neural_networks.py   # XOR and Digits experiments
  cli.py               # CLI, JSON metrics and generated report
tests/                 # Numerical and integration checks
docs/                  # Methods, provenance and validation
results/seed42/        # Generated reference metrics and figures
run_experiments.py     # Source-tree entry point
```

## Course context

This portfolio edition reorganizes and extends exercises from **Mathematical Theories of Machine Learning**. It includes new modular code, evaluation conventions, tests and reporting. It is an educational implementation of established methods. The original lecture notebooks, assignment instructions and private local paths are not included.

The [provenance notes](docs/provenance.md) explain which concepts came from the supplied exercises and which engineering changes were introduced for this repository. Use that distinction when describing this project in a CV or interview.
