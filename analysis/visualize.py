"""
Phase 4 — Analysis and visualization.

Provides:
  - Enhancement factor heatmaps (F_xc over s, alpha plane)
  - MAE trajectory plot
  - SymPy expression analysis
"""

from __future__ import annotations
import json
import os
from typing import Callable, Optional

import numpy as np
import sympy as sp

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# Grid for heatmaps
_S_VALS     = np.linspace(0.0, 3.0, 100)
_ALPHA_VALS = np.linspace(0.0, 5.0, 100)
_S_2D, _ALPHA_2D = np.meshgrid(_S_VALS, _ALPHA_VALS)
_RHO_2D = np.ones_like(_S_2D) * 0.1


def _pbe_enhancement(s):
    """PBE exchange enhancement factor."""
    kappa = 0.804
    mu    = 0.21951
    return 1.0 + kappa - kappa / (1.0 + mu * s**2 / kappa)


def plot_enhancement_heatmap(
    F_xc: Callable,
    title: str = "Proposed F_xc",
    output_path: Optional[str] = None,
):
    """
    Plot F_xc(s, alpha) as a heatmap over the physically relevant domain,
    compared to PBE.
    """
    if not HAS_MPL:
        print("matplotlib not available — skipping heatmap")
        return

    F_proposed = F_xc(_S_2D, _ALPHA_2D, _RHO_2D)
    F_pbe_1d   = _pbe_enhancement(_S_VALS)
    F_pbe_2d   = np.broadcast_to(F_pbe_1d[np.newaxis, :], _S_2D.shape)

    vmin = 0.0
    vmax = 2.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].pcolormesh(_S_VALS, _ALPHA_VALS, F_proposed, vmin=vmin, vmax=vmax, cmap="RdBu_r")
    axes[0].set_title(title)
    axes[0].set_xlabel("s (reduced gradient)")
    axes[0].set_ylabel("α (iso-orbital indicator)")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(_S_VALS, _ALPHA_VALS, F_pbe_2d, vmin=vmin, vmax=vmax, cmap="RdBu_r")
    axes[1].set_title("PBE F_x(s) [reference]")
    axes[1].set_xlabel("s (reduced gradient)")
    axes[1].set_ylabel("α (iso-orbital indicator)")
    plt.colorbar(im1, ax=axes[1])

    diff = F_proposed - F_pbe_2d
    lim = max(abs(diff.min()), abs(diff.max()), 0.1)
    im2 = axes[2].pcolormesh(_S_VALS, _ALPHA_VALS, diff, vmin=-lim, vmax=lim, cmap="PiYG")
    axes[2].set_title("Proposed − PBE")
    axes[2].set_xlabel("s (reduced gradient)")
    axes[2].set_ylabel("α (iso-orbital indicator)")
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Heatmap saved to {output_path}")
    else:
        plt.show()
    plt.close()


def plot_trajectory(log_file: str, output_path: Optional[str] = None):
    """Plot frozen-density MAE over iterations from a JSONL log file."""
    if not HAS_MPL:
        print("matplotlib not available — skipping trajectory plot")
        return

    iterations = []
    maes = []
    best_maes = []
    pbe_mae = None

    with open(log_file) as f:
        for line in f:
            record = json.loads(line)
            if "holdout_check" in record:
                continue
            it = record.get("iteration")
            fb = record.get("feedback")
            if fb is None or it is None:
                continue
            mae = fb.get("frozen_mae_kcal")
            if mae is not None and np.isfinite(mae):
                iterations.append(it)
                maes.append(mae)
                if pbe_mae is None:
                    pbe_mae = fb.get("pbe_frozen_mae")
            best = record.get("best_so_far")
            if best and best.get("frozen_mae_kcal") is not None:
                best_maes.append(best["frozen_mae_kcal"])
            else:
                best_maes.append(maes[-1] if maes else float("nan"))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iterations, maes,      "o-", alpha=0.5, label="Proposed MAE")
    ax.plot(iterations, best_maes, "s-", lw=2,      label="Running best MAE")
    if pbe_mae is not None:
        ax.axhline(pbe_mae, color="red", ls="--", label=f"PBE MAE ({pbe_mae:.2f})")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Frozen-density MAE (kcal/mol)")
    ax.set_title("XC Functional Discovery Trajectory")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.semilogy()
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Trajectory saved to {output_path}")
    else:
        plt.show()
    plt.close()


def analyze_expression(expr_str: str) -> dict:
    """
    Use SymPy to analyze a proposed expression:
    - Limiting behaviors
    - Reductions to known functionals
    - Derivative computation
    """
    from harness.parser import _S, _ALPHA, _RHO, _ALLOWED_LOCALS

    try:
        expr = sp.sympify(expr_str, locals=_ALLOWED_LOCALS)
    except Exception as e:
        return {"error": str(e)}

    results = {}

    # Limiting values
    limits = {
        "s→0, α=1 (UEG)":       expr.subs([(_S, 0), (_ALPHA, 1)]),
        "s→0, α=0 (covalent)":  expr.subs([(_S, 0), (_ALPHA, 0)]),
        "s→0, α→∞ (vdW)":       sp.limit(expr.subs(_S, 0), _ALPHA, sp.oo),
        "s→∞, α=1":             sp.limit(expr.subs(_ALPHA, 1), _S, sp.oo),
        "s=1, α=1 (midrange)":  expr.subs([(_S, 1), (_ALPHA, 1)]),
    }
    results["limits"] = {k: str(v.evalf() if hasattr(v, 'evalf') else v) for k, v in limits.items()}

    # First derivatives
    try:
        dF_ds    = sp.diff(expr, _S)
        dF_dalph = sp.diff(expr, _ALPHA)
        results["dF/ds"] = str(dF_ds)
        results["dF/dalpha"] = str(dF_dalph)
    except Exception:
        pass

    # Simplified form
    try:
        results["simplified"] = str(sp.simplify(expr))
    except Exception:
        pass

    # Check similarity to PBE
    kappa, mu = sp.Rational(804, 1000), sp.Rational(21951, 100000)
    pbe_expr = 1 + kappa - kappa / (1 + mu * _S**2 / kappa)
    diff_from_pbe = sp.simplify(expr - pbe_expr)
    results["diff_from_pbe"] = str(diff_from_pbe)

    return results


def load_best_from_log(log_file: str) -> Optional[dict]:
    """Return the best result record from a JSONL log file."""
    best = None
    best_mae = float("inf")

    with open(log_file) as f:
        for line in f:
            record = json.loads(line)
            b = record.get("best_so_far")
            if b and b.get("frozen_mae_kcal") is not None:
                if b["frozen_mae_kcal"] < best_mae:
                    best_mae = b["frozen_mae_kcal"]
                    best = b

    return best
