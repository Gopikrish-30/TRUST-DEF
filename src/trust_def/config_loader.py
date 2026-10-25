"""Configuration loading and access.

A thin typed wrapper around the YAML config. Centralises the single most
important derived quantity: ``model_features`` = all_features minus identifier
and leakage features. Everything downstream reads features from here so the
leakage policy is applied in exactly one place.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Dict-backed config with convenient typed accessors."""

    def __init__(self, data: dict[str, Any], source_path: Path | None = None):
        self._d = data
        self.source_path = source_path

    # ----- loading -------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        with path.open("r") as fh:
            data = yaml.safe_load(fh)
        return cls(data, source_path=path)

    # ----- raw access ----------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)

    @property
    def raw(self) -> dict[str, Any]:
        return self._d

    # ----- derived schema accessors --------------------------------------
    @property
    def all_features(self) -> list[str]:
        return list(self._d["schema"]["all_features"])

    @property
    def identifier_features(self) -> list[str]:
        return list(self._d["schema"].get("identifier_features", []))

    @property
    def leakage_features(self) -> list[str]:
        return list(self._d["schema"].get("leakage_features", []))

    @property
    def group_key_features(self) -> list[str]:
        return list(self._d["schema"].get("group_key_features", []))

    @property
    def model_features(self) -> list[str]:
        """Features fed to models: all minus identifiers minus leakage.

        Order is preserved from ``all_features`` for deterministic column order.
        """
        drop = set(self.identifier_features) | set(self.leakage_features)
        return [f for f in self.all_features if f not in drop]

    # ----- common label accessors ----------------------------------------
    @property
    def binary_label_col(self) -> str:
        return self._d["dataset"]["binary_label_col"]

    @property
    def multiclass_label_col(self) -> str:
        return self._d["dataset"]["multiclass_label_col"]

    @property
    def benign_class_name(self) -> str:
        return self._d["dataset"]["benign_class_name"]

    @property
    def primary_seed(self) -> int:
        return int(self._d["seeds"]["primary"])

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self._d["seeds"]["values"]]

    # ----- path helpers ---------------------------------------------------
    def path(self, key: str) -> Path:
        """Resolve a path from the ``paths`` block relative to the repo root.

        Paths in the config are relative to the repository root (the parent of
        ``configs/``); resolve against the config file location.
        """
        base = self._repo_root()
        return base / self._d["paths"][key]

    def raw_csv_path(self) -> Path:
        return self._repo_root() / self._d["dataset"]["raw_csv"]

    def _repo_root(self) -> Path:
        if self.source_path is not None:
            # configs/<file>.yaml -> repo root is parent of configs/
            return self.source_path.resolve().parent.parent
        return Path.cwd()


@dataclasses.dataclass
class RunContext:
    """Lightweight provenance record attached to every run."""

    config_name: str
    seed: int
    git_commit: str | None = None
    library_versions: dict[str, str] | None = None
