"""Config + schema integrity tests."""
from __future__ import annotations


def test_schema_has_43_features(config):
    assert len(config.all_features) == 43


def test_identifiers_and_leakage_dropped_from_model_features(config):
    mf = set(config.model_features)
    for f in config.identifier_features:
        assert f not in mf, f"identifier {f} leaked into model features"
    for f in config.leakage_features:
        assert f not in mf, f"leakage feature {f} leaked into model features"


def test_model_features_subset_of_all(config):
    assert set(config.model_features).issubset(set(config.all_features))


def test_ttl_features_flagged_as_leakage(config):
    # Sarhan et al. 2022: TTL features are extremely correlated with the label.
    assert "MIN_TTL" in config.leakage_features
    assert "MAX_TTL" in config.leakage_features


def test_split_fractions_sum_to_one(config):
    fr = config["split"]["fractions"]
    assert abs(sum(fr.values()) - 1.0) < 1e-9


def test_held_out_classes_are_valid(config):
    classes = set(config["dataset"]["classes"].keys())
    for c in config["unknown_attack"]["held_out_classes"]:
        assert c in classes
        assert c != config.benign_class_name  # never hold out benign
