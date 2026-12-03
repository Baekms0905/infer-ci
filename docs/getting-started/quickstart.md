# Quick Start

**Language / 언어:** **English** | [한국어](quickstart.ko.md)

Get up and running with infer-ci in 5 minutes.

## Installation

```bash
pip install -U infer-ci
```

infer-ci supports Python 3.10 to 3.13. For virtual environment setup and other installation options, see [Installation](installation.md).

## Your First Evaluation

`MetricEvaluator.evaluate()` takes your true labels and model predictions and returns the metric value together with its confidence interval (CI).

### Inputs

| Argument | Description |
|---|---|
| `y_true` | Ground-truth values, as a 1-D NumPy array or list. For binary classification, use `0`/`1` labels (other labels such as `1`/`2` are rejected by binary-only metrics like `precision`). For regression, use numbers. |
| `y_pred` | Model predictions, in the same order and with the same length as `y_true`. For classification, use predicted **labels**, not probabilities. |
| `task` | Type of problem: `'classification'`, `'regression'` or `'detection'`. |
| `metric` | Metric to compute, for example `'accuracy'` or `'mae'`. See [Available Metrics](#available-metrics). |

!!! warning
    Passing predicted probabilities (for example `0.8`) as `y_pred` does not raise an error for `accuracy`: each probability is compared with the label as a number, so the result is wrong (often `0.0`). Convert probabilities to labels first, for example `(proba >= 0.5).astype(int)`.

`accuracy` and `f1` also work for multi-class labels (`0`, `1`, `2`, ...). `precision`, `recall`, `specificity`, `npv` and `fpr` work only for binary labels; for multi-class data, see [Multi-Class Classification](#3-multi-class-classification).

### Main options

| Option | Default | Description |
|---|---|---|
| `method` | `'bootstrap_bca'` | How the CI is calculated. Analytical methods such as `'wilson'` give the same result every run. Bootstrap methods (`'bootstrap_*'`) resample the data randomly. See [Available CI Methods](#available-ci-methods). |
| `confidence_level` | `0.95` | Confidence level of the interval. `0.95` gives a 95% CI, `0.90` a 90% CI. |
| `n_resamples` | `9999` | Number of bootstrap resamples. Used only by bootstrap methods. A smaller value such as `2000` runs faster. |
| `random_state` | `None` | Random seed for bootstrap methods. Set it (for example `random_state=42`) to reproduce the CI with the same data and library versions. |
| `compute_ci` | `True` | If `False`, only the metric value is returned and no CI is calculated. |
| `plot` | `False` | If `True` and a bootstrap method is used, saves a histogram of the bootstrap results as a PNG file in a `results/` folder in the current directory. Ignored by analytical methods and `jackknife`. |

The defaults above are for `MetricEvaluator.evaluate()`. Metric functions called directly (see [Direct Function Calls](#alternative-direct-function-calls)) accept the same options but can have a different default `method`: for example, `accuracy_score()` uses `'wilson'` and `mae()` uses `'bootstrap_bca'`.

### Return value

For classification and regression, the return value depends on the options:

| Options | Returns |
|---|---|
| default (`compute_ci=True`) | `value, (lower, upper)` |
| `compute_ci=False` | `value` only |
| `plot=True` with a bootstrap method | `value, (lower, upper), plot_path` |

```python
value, (lower, upper) = evaluator.evaluate(...)
```

- `value`: the metric computed on your data (a single number).
- `(lower, upper)`: the lower and upper bounds of the confidence interval.
- `plot_path`: the path of the saved histogram, for example `results/mae_bootstrap_bca_20250101_120000.png`.

The examples below unpack the interval as `ci` and read the bounds with `ci[0]` and `ci[1]`. For `task='detection'`, the return value is different; see the [Object Detection Guide](../object-detection-metrics-usage.md).

### Classification Example

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample binary classification data
y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

# Initialize evaluator
evaluator = MetricEvaluator()

# Compute accuracy with Wilson interval
accuracy, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='accuracy',
    method='wilson'
)

print(f"Accuracy: {accuracy:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
Accuracy: 0.900
95% CI: [0.596, 0.982]
```

The Wilson interval is calculated with a formula, so this example prints the same result every time.

### Regression Example

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample regression data
y_true = np.array([3.0, -0.5, 2.0, 7.0, 5.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0, 4.5])

# Initialize evaluator
evaluator = MetricEvaluator()

# Compute MAE with bootstrap
mae, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='regression',
    metric='mae',
    method='bootstrap_bca',
    n_resamples=2000,
    random_state=42
)

print(f"MAE: {mae:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
MAE: 0.500
95% CI: [0.200, 0.800]
```

Bootstrap methods resample the data randomly. With `random_state=42`, the CI is reproducible with the same data and library versions. Without `random_state`, the CI can change slightly from run to run, while the MAE itself stays the same.

While the bootstrap runs, a progress bar such as `Bootstrap CI (BCA): 100%|...| 2006/2006` is also displayed. For the BCa method the total is `n_resamples + number of samples + 1` (here 2000 + 5 + 1), because BCa also runs extra calculations to adjust the interval.

## Alternative: Direct Function Calls

You can also use metric functions directly:

```python
from infer_ci import accuracy_score, mae
import numpy as np

# Classification
y_true = np.array([0, 1, 1, 0, 1])
y_pred = np.array([0, 1, 1, 0, 0])

acc, ci = accuracy_score(y_true, y_pred, method='wilson')
print(f"Accuracy: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# Regression
y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

mae_val, ci = mae(y_true, y_pred, random_state=42)
print(f"MAE: {mae_val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
Accuracy: 0.800 [0.376, 0.964]
MAE: 0.500 [0.125, 0.875]
```

`accuracy_score()` uses the Wilson interval by default, and `mae()` uses bootstrap BCa, so `random_state=42` is set to make the MAE interval reproducible.

## Common Workflows

### 1. Evaluating Multiple Metrics

```python
from infer_ci import MetricEvaluator
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

evaluator = MetricEvaluator()

metrics = ['accuracy', 'precision', 'recall', 'f1']

for metric in metrics:
    value, ci = evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
Accuracy    : 0.900 [0.596, 0.982]
Precision   : 1.000 [0.566, 1.000]
Recall      : 0.833 [0.436, 0.970]
F1          : 0.909 [0.732, 1.000]
```

For `0`/`1` labels, `f1` returns the binary F1 score of class `1`. For multi-class labels it returns micro-F1 by default; pass `average='macro'` to `f1_score()` to weight every class equally.

The binary F1 interval is calculated with the delta method, so `method='wilson'` does not apply to it. This example therefore also prints `UserWarning: method='wilson' is ignored for binary F1 ...`. To use bootstrap for F1 instead, pass a bootstrap method such as `method='bootstrap_bca'`.

!!! note "infer-ci 0.2.1 from PyPI"
    In 0.2.1 from PyPI, `f1` uses micro averaging for all labels, so this example prints `F1 : 0.900 [0.714, 1.086]` (micro-F1 equals accuracy for single-label data), and Takahashi F1 intervals can have an upper bound above `1.0`. Pass `average='binary'` to `f1_score()` there to get the binary F1 score.

### 2. Comparing CI Methods

```python
from infer_ci import accuracy_score
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1])

methods = ['wilson', 'normal', 'bootstrap_bca']

for method in methods:
    acc, ci = accuracy_score(y_true, y_pred, method=method, n_resamples=2000, random_state=42)
    width = ci[1] - ci[0]
    print(f"{method:15s}: [{ci[0]:.3f}, {ci[1]:.3f}] (width: {width:.3f})")
```

**Output:**
```
wilson         : [0.621, 0.963] (width: 0.341)
normal         : [0.695, 1.000] (width: 0.305)
bootstrap_bca  : [0.600, 1.000] (width: 0.400)
```

The same data gives a different interval with each method. With only 15 samples, the intervals are wide (about 0.3 to 0.4). `n_resamples` and `random_state` are used only by `bootstrap_bca`; the analytical methods ignore them.

### 3. Multi-Class Classification

```python
from infer_ci import classification_report_with_ci
import numpy as np

y_true = [0, 1, 2, 2, 2, 1, 1, 1, 0, 2, 2, 1, 0, 2, 2, 1, 2, 2, 1, 1]
y_pred = [0, 1, 0, 0, 2, 1, 1, 1, 0, 2, 2, 1, 0, 1, 2, 1, 2, 2, 1, 1]

report = classification_report_with_ci(y_true, y_pred)  # returns a pandas DataFrame
print(report.to_string())
```

**Output:**
```
     Class  Precision  Recall  F1-Score    Precision CI       Recall CI   F1-Score CI  Support
0  Class 0      0.600   1.000     0.750  (0.231, 0.882)    (0.439, 1.0)  (0.415, 1.0)        3
1  Class 1      0.889   1.000     0.941   (0.565, 0.98)    (0.676, 1.0)  (0.826, 1.0)        8
2  Class 2      1.000   0.667     0.800     (0.61, 1.0)  (0.354, 0.879)  (0.578, 1.0)        9
3    micro      0.850   0.850     0.850    (0.694, 1.0)    (0.694, 1.0)  (0.694, 1.0)       20
4    macro      0.830   0.889     0.830  (0.671, 0.988)  (0.786, 0.992)  (0.656, 1.0)       20
```

Each class is evaluated one-vs-rest. Precision and recall CIs use the Wilson interval; Per-class F1 uses the binary F1 interval (delta method), and the `micro`/`macro` rows use the Takahashi method. Upper bounds are capped at `1.0` (in 0.2.1 from PyPI they can be above `1.0`).

## Available Metrics

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()

for task in ['classification', 'regression', 'detection']:
    print(f"{task}: {evaluator.get_available_metrics(task)}")
```

**Output:**
```
classification: ['accuracy', 'precision', 'recall', 'specificity', 'npv', 'fpr', 'f1', 'precision_takahashi', 'recall_takahashi', 'auc', 'jaccard']
regression: ['mae', 'mse', 'rmse', 'r2', 'mape', 'iou', 'med_abs_err', 'mean_bia_dev', 'huber_loss', 'exp_var_score', 'sym_mean_abs_per_error', 'rmse_log', 'adjusted_r2_score']
detection: ['map', 'map50', 'precision', 'recall']
```

### Classification Metrics

- `accuracy` - Share of correct predictions (binary and multi-class)
- `precision` - Positive Predictive Value (binary only)
- `recall` - True Positive Rate / sensitivity (binary only)
- `specificity` - True Negative Rate (binary only)
- `npv` - Negative Predictive Value (binary only)
- `fpr` - False Positive Rate (binary only)
- `f1` - F1 score; binary F1 for `0`/`1` labels (delta-method interval), micro-F1 for multi-class labels (Takahashi method) by default
- `precision_takahashi`, `recall_takahashi` - Precision and recall with the Takahashi method (binary and multi-class)
- `auc` - ROC AUC. `evaluate(metric='auc')` currently raises an error with every method, so call `roc_auc_score(y_true, y_score)` directly instead. It takes predicted scores or probabilities, not labels, and uses the DeLong method by default.
- `jaccard` - Jaccard index (intersection over union) of the positive class (binary only)

### Regression Metrics

- `mae` - Mean Absolute Error
- `mse` - Mean Squared Error
- `rmse` - Root Mean Squared Error
- `r2` - R² score
- `mape` - Mean Absolute Percentage Error
- `iou` - Intersection over Union
- `med_abs_err` - Median Absolute Error
- `mean_bia_dev` - Mean Bias Deviation
- `huber_loss` - Huber loss (pass `delta=...`)
- `exp_var_score` - Explained Variance Score
- `sym_mean_abs_per_error` - Symmetric Mean Absolute Percentage Error
- `rmse_log` - Root Mean Squared Logarithmic Error
- `adjusted_r2_score` - Adjusted R² (requires `num_features=...`)

!!! note "infer-ci 0.2.1 from PyPI"
    0.2.1 from PyPI has only the first six regression metrics (`mae` to `iou`) and no `jaccard`. Install the development version (`pip install git+https://github.com/humblebeeai/infer-ci.git`) to use the others.

### Detection Metrics

- `map` - mean Average Precision @0.5:0.95
- `map50` - mean Average Precision @0.5
- `precision` - Detection precision
- `recall` - Detection recall

## Available CI Methods

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()

for task in ['classification', 'regression', 'detection']:
    print(f"{task}: {evaluator.get_available_methods(task)}")
```

**Output:**
```
classification: ['wilson', 'normal', 'agresti_coull', 'beta', 'jeffreys', 'binom_test', 'bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
regression: ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic', 'jackknife']
detection: ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
```

### For Classification

**Analytical methods** (same result every run):

- `wilson` - Wilson score interval (recommended for proportions such as accuracy, precision and recall)
- `normal` - Normal approximation (Wald)
- `agresti_coull` - Agresti-Coull interval
- `beta` - Clopper-Pearson (exact) interval
- `jeffreys` - Jeffreys interval
- `binom_test` - Interval based on the binomial test

**Bootstrap methods** (resample the data; set `random_state` to reproduce):

- `bootstrap_bca` - Bias-corrected and accelerated (default of `evaluate()`)
- `bootstrap_percentile` - Percentile
- `bootstrap_basic` - Basic

!!! note
    - For `f1`, analytical method names are not used. With `0`/`1` labels, the interval uses the delta method and a `UserWarning` says the method is ignored; with multi-class labels, every analytical method name gives the same Takahashi interval. Bootstrap methods work for both.
    - In 0.2.1 from PyPI, the same applies to `precision_takahashi` and `recall_takahashi`, and they raise an error with bootstrap methods in `evaluate()`.
    - `jackknife` and `takahashi` are not accepted as `method` for classification in `evaluate()`.

### For Regression

- `bootstrap_bca` - Bootstrap BCa (default)
- `bootstrap_percentile` - Bootstrap percentile
- `bootstrap_basic` - Bootstrap basic
- `jackknife` - Jackknife resampling (same result every run)

All regression metrics work with all four methods.

## Real-World Example

### Evaluating a Scikit-Learn Model

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from infer_ci import MetricEvaluator
import numpy as np

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Binary classification (class 0 vs rest)
y_binary = (y == 0).astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.3, random_state=42
)

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluate with confidence intervals
evaluator = MetricEvaluator()

for metric in ['accuracy', 'precision', 'recall', 'f1']:
    value, ci = evaluator.evaluate(
        y_true=y_test,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
Accuracy    : 1.000 [0.921, 1.000]
Precision   : 1.000 [0.832, 1.000]
Recall      : 1.000 [0.832, 1.000]
F1          : 1.000 [1.000, 1.000]
```

The model classifies all 45 test samples correctly. Even so, the Wilson intervals show that with 45 samples the true accuracy could be as low as about 0.92. The F1 interval has zero width because its delta-method interval cannot show uncertainty when there are no errors. This example also prints the `UserWarning` for `method='wilson'` with F1 (see [Evaluating Multiple Metrics](#1-evaluating-multiple-metrics)).

## Next Steps

- [Examples](examples.md)
- [Object Detection Guide](../object-detection-metrics-usage.md)
- [MetricEvaluator API](../api-docs/MetricEvaluator.md)
- [API Reference](../api-docs/index.md)

## Common Parameters

`MetricEvaluator.evaluate()` and the metric functions accept these parameters (see [Main options](#main-options) for details):

- `method` - CI calculation method. `evaluate()` uses `'bootstrap_bca'` by default. Metric functions called directly have their own defaults; for example, `accuracy_score()` uses `'wilson'` and `mae()` uses `'bootstrap_bca'`.
- `confidence_level` - Confidence level (default: 0.95)
- `n_resamples` - Number of bootstrap resamples (default: 9999, bootstrap methods only)
- `random_state` - Random seed for bootstrap methods (default: None)
- `compute_ci` - Whether to compute CI (default: True)
- `plot` - Save a histogram of the bootstrap results to a `results/` folder (default: False, bootstrap methods only)

## Tips

1. **Wilson method** is recommended for binary classification metrics
2. **Bootstrap BCa** is the default method of `evaluate()` and works well for most cases
3. Use `random_state` for reproducible results
4. The default `n_resamples=9999` gives stable CIs; use a smaller value (e.g., 2000) for faster runs
5. Use `plot=True` with bootstrap methods to visualize the distribution
6. If every prediction is correct, bootstrap methods cannot show any uncertainty: `bootstrap_percentile` returns a zero-width CI such as `[1.000, 1.000]`, and `bootstrap_bca` returns `nan` bounds with a SciPy `DegenerateDataWarning`. Use an analytical method such as `wilson` in that case.

## Getting Help

- 📖 [Full Documentation](https://humblebeeai.github.io/infer-ci/)
- 🌐 [Project website and online demo](https://infer.humblebee.ai)
- 🐛 [Questions and bug reports (GitHub Issues)](https://github.com/humblebeeai/infer-ci/issues)
