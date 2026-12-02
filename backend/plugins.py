"""
plugins.py
----------

Phase 10 (v7.0) Extensible Plugin Hook Registry:
Allows quantitative researchers to register custom regime classifiers and
custom portfolio allocators without modifying core engine modules.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np


ClassifierFn = Callable[[np.ndarray, np.ndarray], List[str]]
AllocatorFn = Callable[[np.ndarray, int], np.ndarray]


class PluginRegistry:
    def __init__(self) -> None:
        self._classifiers: Dict[str, Dict[str, Any]] = {}
        self._allocators: Dict[str, Dict[str, Any]] = {}
        self._register_builtin_examples()

    def _register_builtin_examples(self) -> None:
        def zscore_momentum_3(returns: np.ndarray, rolling_vol: np.ndarray) -> List[str]:
            daily_vol = np.maximum(rolling_vol / np.sqrt(252.0), 1e-4)
            z = returns / daily_vol
            return ["Bear" if v < -0.75 else ("Bull" if v > 0.75 else "Sideways") for v in z]

        def min_variance_allocator(ret_slice: np.ndarray, n_assets: int) -> np.ndarray:
            if ret_slice.shape[0] < n_assets + 2:
                return np.full(n_assets, 1.0 / n_assets)
            cov = np.cov(ret_slice, rowvar=False) + np.eye(n_assets) * 1e-4
            w = np.linalg.solve(cov, np.ones(n_assets))
            w = np.maximum(w, 0.0)
            return w / max(w.sum(), 1e-9)

        self.register_classifier(
            "vol_normalized_zscore_3",
            zscore_momentum_3,
            description="Built-in plugin: classifies daily returns by ±0.75σ vol-adjusted z-score.",
        )
        self.register_allocator(
            "shrinkage_min_variance",
            min_variance_allocator,
            description="Built-in plugin: long-only regularized minimum-variance allocator.",
        )

    def register_classifier(self, name: str, fn: ClassifierFn, description: str = "") -> None:
        self._classifiers[name] = {"name": name, "fn": fn, "description": description}

    def register_allocator(self, name: str, fn: AllocatorFn, description: str = "") -> None:
        self._allocators[name] = {"name": name, "fn": fn, "description": description}

    def run_classifier(self, name: str, returns: np.ndarray, rolling_vol: np.ndarray) -> List[str]:
        if name not in self._classifiers:
            raise ValueError(f"Unknown classifier plugin '{name}'.")
        return self._classifiers[name]["fn"](returns, rolling_vol)

    def run_allocator(self, name: str, ret_slice: np.ndarray) -> np.ndarray:
        if name not in self._allocators:
            raise ValueError(f"Unknown allocator plugin '{name}'.")
        return self._allocators[name]["fn"](ret_slice, ret_slice.shape[1])

    def list_plugins(self) -> Dict[str, List[Dict[str, str]]]:
        return {
            "classifiers": [
                {"name": v["name"], "description": v["description"]} for v in self._classifiers.values()
            ],
            "allocators": [
                {"name": v["name"], "description": v["description"]} for v in self._allocators.values()
            ],
        }


PLUGINS = PluginRegistry()
