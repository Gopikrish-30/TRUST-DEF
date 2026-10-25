"""Preprocessing fit-on-train-only tests."""
from __future__ import annotations

import numpy as np

from trust_def.preprocessing import build_pipeline, fit_transform_train, transform


def test_pipeline_outputs_correct_width(config, synthetic_df):
    pipe, Xt = fit_transform_train(config, synthetic_df)
    assert Xt.shape[1] == len(config.model_features)
    assert Xt.shape[0] == len(synthetic_df)


def test_no_nan_or_inf_after_transform(config, synthetic_df):
    pipe, Xt = fit_transform_train(config, synthetic_df)
    assert np.isfinite(Xt).all()


def test_fit_on_train_only_params_depend_on_train(config, synthetic_df):
    """Scaler statistics must come from the fitted train data, not re-fit on new data."""
    train = synthetic_df.iloc[:2000]
    other = synthetic_df.iloc[2000:]
    pipe, _ = fit_transform_train(config, train)
    # transform must NOT refit: transforming 'other' uses train's parameters.
    Xt_other = transform(config, pipe, other)
    # Standard-scaled train data should be ~zero-mean; 'other' generally is not.
    Xt_train = transform(config, pipe, train)
    assert abs(float(Xt_train.mean())) < abs(float(Xt_other.mean())) + 1e-6


def test_standard_scaler_train_is_approx_zero_mean(config, synthetic_df):
    if config["preprocessing"]["scaler"] != "standard":
        return
    pipe, Xt = fit_transform_train(config, synthetic_df)
    assert abs(float(Xt.mean())) < 0.1


def test_transform_is_deterministic(config, synthetic_df):
    pipe, _ = fit_transform_train(config, synthetic_df)
    a = transform(config, pipe, synthetic_df)
    b = transform(config, pipe, synthetic_df)
    assert np.allclose(a, b)
