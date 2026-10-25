"""Tests for Phase 8-10 modules: robustness, cross-dataset, ablation, efficiency."""
from __future__ import annotations

import numpy as np
import pytest

from trust_def.cross_dataset import SchemaMismatchError, assert_schema_compatible
from trust_def.efficiency import _time_calls
from trust_def.robustness import _perturb


# ---- robustness perturbations ---------------------------------------------

def _xy():
    rng = np.random.default_rng(0)
    X = rng.gamma(2.0, 2.0, size=(500, 6))
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return X, std, rng


def test_missing_sets_nan_on_targeted_columns():
    X, std, rng = _xy()
    Xp = _perturb(X, "missing", 1.0, [0, 2], std, rng)
    assert np.isnan(Xp[:, 0]).all() and np.isnan(Xp[:, 2]).all()
    assert not np.isnan(Xp[:, 1]).any()  # untouched column


def test_zeroing_sets_zero_on_targeted_columns():
    X, std, rng = _xy()
    Xp = _perturb(X, "zeroing", 1.0, [1], std, rng)
    assert (Xp[:, 1] == 0).all()
    assert not (Xp[:, 0] == 0).all()


def test_scaling_multiplies_targeted_columns():
    X, std, rng = _xy()
    Xp = _perturb(X, "scaling", 2.0, [0], std, rng)
    assert np.allclose(Xp[:, 0], X[:, 0] * 2.0)
    assert np.allclose(Xp[:, 1], X[:, 1])


def test_gaussian_noise_changes_values_but_preserves_shape():
    X, std, rng = _xy()
    Xp = _perturb(X, "gaussian_noise", 1.0, [0, 1, 2], std, rng)
    assert Xp.shape == X.shape
    assert not np.allclose(Xp[:, 0], X[:, 0])        # noise applied
    assert np.allclose(Xp[:, 3], X[:, 3])            # untouched


def test_zero_magnitude_noise_is_identity():
    X, std, rng = _xy()
    Xp = _perturb(X, "gaussian_noise", 0.0, [0, 1], std, rng)
    assert np.allclose(Xp, X)


def test_unknown_perturbation_raises():
    X, std, rng = _xy()
    with pytest.raises(ValueError):
        _perturb(X, "teleport", 1.0, [0], std, rng)


# ---- cross-dataset schema guard -------------------------------------------

def test_schema_guard_passes_when_all_features_present(config):
    cols = list(config.all_features) + [config.binary_label_col, config.multiclass_label_col]
    assert_schema_compatible(config, {}, cols)  # should not raise


def test_schema_guard_fails_on_missing_feature(config):
    cols = [c for c in config.all_features if c != config.model_features[0]]
    cols += [config.binary_label_col]
    with pytest.raises(SchemaMismatchError):
        assert_schema_compatible(config, {}, cols)


def test_schema_guard_fails_on_missing_label(config):
    cols = list(config.all_features)  # no Label column
    with pytest.raises(SchemaMismatchError):
        assert_schema_compatible(config, {}, cols)


# ---- efficiency timing helper ---------------------------------------------

def test_time_calls_returns_mean_std_nonnegative():
    mean, std = _time_calls(lambda: sum(range(1000)), n_repeat=3)
    assert mean >= 0.0 and std >= 0.0


# ---- ablation aggregation (pure logic) ------------------------------------

def test_ablation_indexes_runs_by_key():
    from trust_def.ablation import _index_by_key
    models = [
        {"model": "rf", "task": "binary", "seed": 1, "v": 1},
        {"model": "rf", "task": "binary", "seed": 2, "v": 2},
    ]
    idx = _index_by_key(models)
    assert idx[("rf", "binary", 1)]["v"] == 1
    assert idx[("rf", "binary", 2)]["v"] == 2
