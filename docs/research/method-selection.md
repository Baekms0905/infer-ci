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

## Worked examples

### Small samples

### Class imbalance

### Repeated observations (`groups=`)

## Limitations

## Warning codes
