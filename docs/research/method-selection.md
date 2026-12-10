---
title: Method selection
---

# 🧭 Choosing a confidence-interval method

infer-ci does **not** choose a confidence-interval method for you based on your
data. Each function has a fixed default method, and you pick another one with the
`method` argument. This page lists the defaults as they are in the code, explains
when each method fits, and shows what to do for small samples, class imbalance and
repeated observations.

## Default method per metric

The default depends on **how you call the metric**. `MetricEvaluator.evaluate()`
uses one default for every metric; the metric functions each have their own.

!!! warning "`evaluate()` always defaults to `bootstrap_bca`"
    `MetricEvaluator.evaluate()` uses `method='bootstrap_bca'` with
    `n_resamples=9999` for every classification and regression metric, unless you
    pass `method`. It does not switch to Wilson, Takahashi or DeLong on its own.

    `evaluate()` also accepts only the proportion methods and the bootstrap methods
    for classification. `method='takahashi'` and `method='delong'` raise a
    `ValueError` there. To get a Takahashi or DeLong interval, call the metric
    function directly (table below).

| Metric | Function | Default `method` | Other choices |
|---|---|---|---|
| accuracy, precision, recall, specificity, NPV, FPR, Jaccard | `accuracy_score`, `ppv_score`, `tpr_score`, `tnr_score`, `npv_score`, `fpr_score`, `jaccard_score` | `wilson` | `normal`, `agresti_coull`, `beta` (Clopper-Pearson), `jeffreys`, `binom_test`, bootstrap |
| F1 | `f1_score` | `takahashi` | bootstrap |
| precision, recall (macro/micro) | `precision_score`, `recall_score` | `takahashi` | bootstrap |
| ROC AUC | `roc_auc_score` | `delong` | bootstrap |
| All regression metrics | `mae`, `rmse`, `r2_score`, … | `bootstrap_bca` | `bootstrap_percentile`, `bootstrap_basic`, `jackknife` |
| Detection (mAP, mAP50, precision, recall) | `map`, `map50`, `precision`, `recall` | `bootstrap_percentile` | other bootstrap methods |
| Binary metrics with `groups=` | `bootstrap_binary_metrics`, `binary_metric_ci` | percentile bootstrap (only) | — |
| Difference between two models | `compare_models` | paired percentile bootstrap (only) | — |
| FMR / FNMR | `verification_rate_ci` | person-level percentile bootstrap (only) | — |

Two defaults change with the data:

- **Binary precision and recall.** With 0/1 labels, `precision_score` and
  `recall_score` compute a single proportion, and `method='takahashi'` is replaced
  by `wilson`. The delta method would give the normal (Wald) interval, which covers
  badly for small samples and values near 0 or 1.
- **Binary F1.** With 0/1 labels, `f1_score` uses a delta-method interval. A method
  other than `takahashi` or a bootstrap method is ignored with a warning.

Labels are treated as binary only when they contain nothing but 0 and 1. Labels
such as `{1, 2}` or `"yes"/"no"` use micro averaging, unless you pass
`average=`, or pass `pos_label=` to `MetricEvaluator.evaluate()`, which maps the
positive class to 1 first.

All bootstrap functions use `n_resamples=9999` by default.

## When to use each method

| Method | What it is | Use it when | Avoid it when |
|---|---|---|---|
| **Wilson** (`wilson`) | Closed-form interval for one proportion (successes / trials) | The metric is a single proportion: accuracy, precision, recall, specificity, NPV, FPR, Jaccard. Good default, also for small samples and values near 0 or 1 [1] | The rows are not independent (see [repeated observations](#repeated-observations-groups)) |
| **Clopper-Pearson** (`beta`) | "Exact" interval from the binomial distribution | You need the coverage to be **at least** the nominal level, for example for a safety claim | You want the shortest interval: it is conservative and usually wider than Wilson [1] |
| **Takahashi** (`takahashi`) | Delta-method interval for F1, precision and recall with micro or macro averaging over several classes [2] | Multi-class F1/precision/recall and a fast, closed-form interval is enough | Very small samples or rare classes: a delta-method interval is symmetric and can be poor there; prefer bootstrap |
| **DeLong** (`delong`) | Closed-form variance of the ROC AUC [3] | ROC AUC with independent rows; fast even for large data | Repeated observations, or AUC very close to 1 with few positives |
| **Bootstrap** (`bootstrap_bca`, `bootstrap_percentile`, `bootstrap_basic`) | Resamples the data many times and reads the interval off the resampled values [4] | Metrics with no closed form (regression, detection, F1 differences between models); grouped data with `groups=` | Very small samples: the resamples can only reuse the few rows you have, and many resamples may leave the metric undefined |
| **Jackknife** (`jackknife`, regression only) | Leave-one-out estimate of the standard error | A quick check of a regression metric | As the main interval for non-smooth metrics such as the median absolute error |

The proportion methods (`normal`, `agresti_coull`, `jeffreys`, `binom_test`) are
also available. `normal` is the Wald interval, which is known to cover badly for
small samples and values near 0 or 1 [1]; it is kept for comparison only.

**Rule of thumb**

1. Is the metric a single proportion, and are the rows independent? → Wilson
   (Clopper-Pearson if you need a guaranteed minimum coverage).
2. Is it ROC AUC with independent rows? → DeLong.
3. Is it multi-class F1, precision or recall? → Takahashi, or bootstrap for small
   samples.
4. Do several rows come from the same person, patient or camera? → a function with
   `groups=` (see [repeated observations](#repeated-observations-groups)).
5. Anything else (regression, detection, model comparison) → bootstrap.

## Worked examples

### Small samples

### Class imbalance

### Repeated observations (`groups=`)

## Limitations

## Warning codes

## References

1. L. D. Brown, T. T. Cai and A. DasGupta (2001). Interval estimation for a
   binomial proportion. *Statistical Science* 16(2), 101–133.
2. K. Takahashi, K. Yamamoto, A. Kuchiba and T. Koyama (2022). Confidence interval
   for micro-averaged F1 and macro-averaged F1 scores. *Applied Intelligence* 52,
   4961–4972.
3. E. R. DeLong, D. M. DeLong and D. L. Clarke-Pearson (1988). Comparing the areas
   under two or more correlated receiver operating characteristic curves: a
   nonparametric approach. *Biometrics* 44(3), 837–845.
4. B. Efron and R. J. Tibshirani (1993). *An Introduction to the Bootstrap*.
   Chapman & Hall.
