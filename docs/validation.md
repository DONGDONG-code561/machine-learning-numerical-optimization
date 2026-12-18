# Validation record

Validated locally on 2026-12-07 with Python 3.10.21, NumPy 2.2.5, SciPy 1.15.3, scikit-learn 1.7.2 and Matplotlib 3.10.9.

## Checks performed

| Check | Result |
| --- | --- |
| Build and install the package in a local virtual environment | Passed |
| `python -m unittest discover -s tests -v` | 9 tests passed |
| Run all four modules through `run_experiments.py` | Passed |
| Run all four modules through the installed `ml-lab` command | Passed |
| Compare source-entry and installed-entry JSON metrics at seed 42 | Identical in the tested environment |
| Run the configurable digit-4 neural-network task | Passed, no convergence warnings |
| Inspect all nine reference figures | Readable labels and complete plots |

The reference results are in [`results/seed42/report.md`](../results/seed42/report.md). For the default digit-5 task, the new run recorded test accuracy 0.991111, balanced accuracy 0.985418 and positive-class F1 0.957447 on 450 held-out samples. These values describe this repository's run and are not the original notebook results.

Tests verify mathematical properties and independent references: agreement with direct solutions, descent of the quadratic objective under a stable step, finite-difference agreement with backpropagation, and recovery of known coefficients in a noiseless linear problem. The CLI integration check also verifies disjoint train/test indices and generated artifacts.

The local environment reused preinstalled scientific dependencies. A fully clean dependency download and the remote GitHub Actions workflow have not been run here. The workflow is configured for Python 3.10 and 3.12; it will execute after the repository is uploaded and Actions is enabled. No claim of cross-platform bitwise reproducibility is made.

On 2026-12-18, all nine tests passed after gradient descent began reusing the gradient from the stopping check. A fresh seed-42 run generated nine figures, and its JSON metrics and Markdown report matched the reference files byte for byte in the same dependency environment.
