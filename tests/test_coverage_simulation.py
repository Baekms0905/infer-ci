"""Checks for benchmarks/coverage_simulation.py (INF-86).

The data generators must produce the pre-registered true values, otherwise the
coverage results mean nothing. The script must also give the same results when
it is run again with the same arguments.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "coverage_simulation.py"
spec = importlib.util.spec_from_file_location("coverage_simulation", SCRIPT)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


def test_true_values_match_the_pre_registration():
    assert sim.TRUE_F1 == pytest.approx(0.7869, abs=5e-5)
    assert sim.FMR_THRESHOLD == pytest.approx(2.0145, abs=5e-5)


def test_f1_generator_gives_the_true_f1_on_a_large_sample():
    y_true, y_pred = sim.f1_sample(2_000_000, np.random.default_rng(0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    assert 2 * tp / (2 * tp + fp + fn) == pytest.approx(sim.TRUE_F1, abs=2e-3)


def test_fmr_generator_gives_the_true_fmr_on_many_persons():
    # Many small samples, so that the person effects average out.
    rng = np.random.default_rng(0)
    errors = total = 0
    for _ in range(40):
        pairs = sim.fmr_sample(200, rng)
        impostor = ~pairs["same_person"].to_numpy()
        errors += np.sum(pairs["score"].to_numpy()[impostor] >= sim.FMR_THRESHOLD)
        total += impostor.sum()
    assert errors / total == pytest.approx(sim.TRUE_FMR, abs=3e-3)


def test_run_once_is_reproducible():
    for index, condition in enumerate(sim.CONDITIONS):
        first = sim.run_once(condition, run=3, cond_index=index, n_resamples=199)
        second = sim.run_once(condition, run=3, cond_index=index, n_resamples=199)
        assert first == second
        assert first["covered"] in (True, False)


def test_summary_has_the_estimate_distribution_columns():
    # Every number on the Benchmarks page must come from summary.csv.
    import pandas as pd
    estimates = [0.1, 0.2, 0.3, 0.4, 1.0]
    runs = pd.DataFrame([
        {"condition": c.name, "run": i, "estimate": e, "covered": True, "null": False,
         "true_below": False, "true_above": False, "width": 0.1, "warnings": ""}
        for c in sim.CONDITIONS for i, e in enumerate(estimates)
    ])
    row = sim.summarize(runs).iloc[0]
    series = pd.Series(estimates)
    assert row["mean estimate"] == pytest.approx(series.mean())
    assert row["median estimate"] == pytest.approx(0.3)
    assert row["estimate skewness"] == pytest.approx(series.skew())
    assert row["estimate 2.5-97.5% range"] == pytest.approx(
        series.quantile(0.975) - series.quantile(0.025))
