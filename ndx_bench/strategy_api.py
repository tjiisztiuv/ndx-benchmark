"""User strategy loader, contract validation, and causal look-ahead check."""

from __future__ import annotations

import importlib.util
import inspect
import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

SignalOutput = Union[pd.Series, pd.DataFrame]


class BaseStrategy:
    """Optional OOP base class for user strategies."""

    name: str = "custom_strategy"
    description: str = ""
    required_columns: List[str] = ["close"]

    def generate_target_leverage(self, df: pd.DataFrame) -> SignalOutput:
        raise NotImplementedError("Subclasses must implement generate_target_leverage(df) or generate_target_weights(df).")


@dataclass
class LoadedStrategy:
    name: str
    description: str
    required_columns: List[str]
    fn: Callable[[pd.DataFrame], SignalOutput]
    source_path: Optional[str] = None


def load_strategy_from_file(path: str) -> LoadedStrategy:
    """Load a user Python strategy file.

    Supported entrypoints:
    - Module-level ``generate_target_leverage(df) -> pd.Series``
    - Or a subclass of ``BaseStrategy`` (or any class with ``generate_target_leverage``)
    Optional module constants: ``NAME``, ``DESCRIPTION``, ``REQUIRED_COLUMNS``.
    """
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Strategy file not found: {abs_path}")
    if abs_path.endswith(".md"):
        raise ValueError(
            f"{os.path.basename(abs_path)} is a Markdown strategy specification (.md). "
            "Follow STRATEGY_SPEC.md (or ask your AI agent) to translate it into a .py strategy file first."
        )

    mod_name = f"user_strat_{os.path.splitext(os.path.basename(abs_path))[0]}"
    spec = importlib.util.spec_from_file_location(mod_name, abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import strategy module from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    default_name = os.path.splitext(os.path.basename(abs_path))[0]

    for fn_name in ("generate_target_weights", "generate_target_leverage"):
        if hasattr(mod, fn_name) and callable(getattr(mod, fn_name)):
            fn = getattr(mod, fn_name)
            name = str(getattr(mod, "NAME", default_name))
            desc = str(getattr(mod, "DESCRIPTION", (mod.__doc__ or "").strip()))
            req = list(getattr(mod, "REQUIRED_COLUMNS", ["close"]))
            return LoadedStrategy(name=name, description=desc, required_columns=req, fn=fn, source_path=abs_path)

    # Fallback: look for BaseStrategy subclass or class with generate_target_weights / generate_target_leverage
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if obj is BaseStrategy or obj.__module__ != mod.__name__:
            continue
        if issubclass(obj, BaseStrategy) or hasattr(obj, "generate_target_weights") or hasattr(obj, "generate_target_leverage"):
            inst = obj()
            fn = inst.generate_target_weights if hasattr(inst, "generate_target_weights") and callable(inst.generate_target_weights) else inst.generate_target_leverage
            name = str(getattr(inst, "name", getattr(mod, "NAME", default_name)))
            desc = str(getattr(inst, "description", getattr(mod, "DESCRIPTION", "")))
            req = list(getattr(inst, "required_columns", getattr(mod, "REQUIRED_COLUMNS", ["close"])))
            return LoadedStrategy(
                name=name,
                description=desc,
                required_columns=req,
                fn=fn,
                source_path=abs_path,
            )

    raise AttributeError(
        f"Strategy {abs_path} must define `generate_target_leverage(df)`, `generate_target_weights(df)`, or a `BaseStrategy` subclass."
    )


def validate_strategy_columns(strategy: LoadedStrategy, master_df: pd.DataFrame) -> List[str]:
    """Return list of missing required columns (empty if all present)."""
    return [c for c in strategy.required_columns if c not in master_df.columns]


def check_lookahead_bias(
    fn: Callable[[pd.DataFrame], SignalOutput],
    master_df: pd.DataFrame,
    *,
    split_ratio: float = 0.75,
    tail_check_bars: int = 500,
) -> Tuple[bool, str]:
    """Verify strategy outputs (Series or multi-asset DataFrame) on truncated history match full history up to split."""
    n = len(master_df)
    split_idx = int(n * split_ratio)
    if split_idx < 300:
        return True, "Skipped (dataset too short)"

    full_sig = fn(master_df).reindex(master_df.index).astype(float)
    trunc_df = master_df.iloc[:split_idx]
    trunc_sig = fn(trunc_df).reindex(trunc_df.index).astype(float)

    check_start = max(0, split_idx - tail_check_bars)
    if isinstance(full_sig, pd.DataFrame) and isinstance(trunc_sig, pd.DataFrame):
        cols = sorted(set(full_sig.columns) | set(trunc_sig.columns))
        a = full_sig.reindex(columns=cols).iloc[check_start:split_idx].fillna(0.0).to_numpy()
        b = trunc_sig.reindex(columns=cols).iloc[check_start:split_idx].fillna(0.0).to_numpy()
    else:
        a = full_sig.iloc[check_start:split_idx].fillna(0.0).to_numpy()
        b = trunc_sig.iloc[check_start:split_idx].fillna(0.0).to_numpy()
    max_diff = float(np.max(np.abs(a - b))) if a.size > 0 else 0.0

    if max_diff > 1e-8:
        split_dt = master_df.index[split_idx - 1].strftime("%Y-%m-%d")
        return False, f"FAIL (max_diff={max_diff:.6f} before {split_dt}; possible future data leak)"
    return True, "PASS (causal up to split)"
