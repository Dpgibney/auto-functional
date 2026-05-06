"""
Nelder-Mead parameter optimizer for parameterized F_xc functional forms.

The LLM proposes a functional *form* with free scalar parameters (any symbol
that is not s, alpha, rho, pi, or E), e.g.:

    1 + a*(1-exp(-b*s**2)) * (1 - c*exp(-d/(alpha+e)**2))

This module detects those free parameters, preloads density grids, and uses
scipy's Nelder-Mead to minimize the frozen-density MAE over the training set.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import sympy as sp

# Variables that are NOT free parameters — they are function arguments or constants
_RESERVED_NAMES = {"s", "alpha", "rho", "zeta", "pi", "E"}

_S     = sp.Symbol("s",     nonnegative=True)
_ALPHA = sp.Symbol("alpha", nonnegative=True)
_RHO   = sp.Symbol("rho",   positive=True)
_ZETA  = sp.Symbol("zeta",  real=True)

_ALLOWED_LOCALS = {
    "s": _S, "alpha": _ALPHA, "rho": _RHO, "zeta": _ZETA,
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
    "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh,
    "Abs": sp.Abs, "sign": sp.sign,
    "pi": sp.pi, "E": sp.E,
}

HARTREE_TO_KCAL = 627.509474


@dataclass
class OptimizationResult:
    success: bool
    form_str: str
    free_params: List[str]
    initial_params: Dict[str, float]
    optimal_params: Optional[Dict[str, float]]
    optimized_expression: Optional[str]   # form with optimal values substituted
    optimal_mae_kcal: Optional[float]
    callable_fn: Optional[Callable]
    n_function_evals: int
    error_message: Optional[str] = None


def detect_free_params(expr_str: str) -> Optional[List[str]]:
    """
    Return sorted list of free parameter names in expr_str (symbols that are
    not s, alpha, rho, pi, E).  Returns None if the expression cannot be parsed.
    """
    try:
        expr = sp.sympify(expr_str, locals=_ALLOWED_LOCALS, evaluate=True)
    except Exception:
        return None
    return sorted(
        [str(sym) for sym in expr.free_symbols if str(sym) not in _RESERVED_NAMES]
    )


def _format_optimized_expr(form_str: str, params: Dict[str, float]) -> str:
    """
    Substitute parameter values into form_str using regex word-boundary replacement.
    Sorts by descending length to avoid partial matches (e.g. 'a' inside 'alpha').
    """
    result = form_str
    for name in sorted(params, key=len, reverse=True):
        val = params[name]
        result = re.sub(r"\b" + re.escape(name) + r"\b", f"{val:.6g}", result)
    return result


def optimize_expression(
    form_str: str,
    molecule_names: List[str],
    initial_params: Optional[Dict[str, float]] = None,
    max_iter: int = 2000,
) -> OptimizationResult:
    """
    Optimize free scalar parameters in a parameterized F_xc expression to
    minimize the frozen-density MAE.

    Parameters
    ----------
    form_str : str
        Expression template, e.g. ``1 + a*(1-exp(-b*s**2))``
    molecule_names : list[str]
        Training molecule names; their HDF5 grids are preloaded before optimization.
    initial_params : dict, optional
        Initial guesses for free parameters.  Unknown params default to 1.0.
    max_iter : int
        Maximum Nelder-Mead iterations (default 2000).

    Returns
    -------
    OptimizationResult
    """
    from .frozen_density import _load_grid  # local import to avoid circular

    # --- Parse template -------------------------------------------------
    try:
        sympy_expr = sp.sympify(form_str, locals=_ALLOWED_LOCALS, evaluate=True)
    except Exception as e:
        return OptimizationResult(
            success=False, form_str=form_str, free_params=[], initial_params={},
            optimal_params=None, optimized_expression=None, optimal_mae_kcal=None,
            callable_fn=None, n_function_evals=0,
            error_message=f"SymPy parse failed: {e}",
        )

    free_syms = sorted(
        [sym for sym in sympy_expr.free_symbols if str(sym) not in _RESERVED_NAMES],
        key=str,
    )
    param_names = [str(s) for s in free_syms]

    if not param_names:
        return OptimizationResult(
            success=False, form_str=form_str, free_params=[], initial_params={},
            optimal_params={}, optimized_expression=form_str, optimal_mae_kcal=None,
            callable_fn=None, n_function_evals=0,
            error_message="No free parameters found — use the standard evaluation path.",
        )

    # --- Lambdify: f(a, b, ..., s, alpha, rho, zeta) --------------------
    all_syms = free_syms + [_S, _ALPHA, _RHO, _ZETA]
    try:
        raw_fn = sp.lambdify(all_syms, sympy_expr, modules="numpy")
    except Exception as e:
        return OptimizationResult(
            success=False, form_str=form_str, free_params=param_names, initial_params={},
            optimal_params=None, optimized_expression=None, optimal_mae_kcal=None,
            callable_fn=None, n_function_evals=0,
            error_message=f"Lambdify failed: {e}",
        )

    def make_fn(params_array: np.ndarray) -> Callable:
        """Bind params and return F_xc(s, alpha, rho, zeta)."""
        pvals = list(params_array)
        def fn(s, alpha, rho, zeta=None):
            if zeta is None:
                zeta = np.zeros_like(np.asarray(s, dtype=float))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                out = raw_fn(*pvals, s, alpha, rho, zeta)
            if np.isscalar(out):
                out = np.full_like(s, float(out), dtype=float)
            out = np.asarray(out, dtype=float)
            return np.where(np.isfinite(out), out, 0.0)
        return fn

    # --- Preload density grids ------------------------------------------
    grids = {}
    for name in molecule_names:
        g = _load_grid(name)
        if g is not None:
            grids[name] = g

    if not grids:
        return OptimizationResult(
            success=False, form_str=form_str, free_params=param_names, initial_params={},
            optimal_params=None, optimized_expression=None, optimal_mae_kcal=None,
            callable_fn=None, n_function_evals=0,
            error_message="No HDF5 grid data found for training molecules.",
        )

    # --- Fast objective (no file I/O inside loop) ------------------------
    if initial_params is None:
        initial_params = {}
    x0 = np.array([initial_params.get(p, 1.0) for p in param_names], dtype=float)
    init_dict = dict(zip(param_names, x0))

    eval_count = [0]
    best_mae   = [float("inf")]
    best_x     = [x0.copy()]

    def objective(x: np.ndarray) -> float:
        eval_count[0] += 1
        fn = make_fn(x)
        abs_errors = []
        for g in grids.values():
            F_vals    = fn(g["s"], g["alpha"], g["rho"])
            integrand = g["weights"] * g["rho"] * g["eps_xc_lda"] * F_vals
            E_prop    = float(np.sum(integrand))
            abs_errors.append(abs((E_prop - g["E_xc_ref"]) * HARTREE_TO_KCAL))
        if not abs_errors:
            return 1e6
        mae = float(np.mean(abs_errors))
        if not np.isfinite(mae):
            return 1e6
        if mae < best_mae[0]:
            best_mae[0] = mae
            best_x[0]   = x.copy()
        return mae

    # --- Run Nelder-Mead -------------------------------------------------
    from scipy.optimize import minimize
    try:
        minimize(
            objective, x0, method="Nelder-Mead",
            options={
                "maxiter": max_iter,
                "xatol": 1e-5,
                "fatol": 1e-5,
                "adaptive": True,
            },
        )
    except Exception as e:
        return OptimizationResult(
            success=False, form_str=form_str, free_params=param_names,
            initial_params=init_dict,
            optimal_params=None, optimized_expression=None, optimal_mae_kcal=None,
            callable_fn=None, n_function_evals=eval_count[0],
            error_message=f"Nelder-Mead raised: {e}",
        )

    final_x      = best_x[0]
    optimal_dict = dict(zip(param_names, final_x))
    opt_expr_str = _format_optimized_expr(form_str, optimal_dict)
    final_fn     = make_fn(final_x)

    return OptimizationResult(
        success=True,
        form_str=form_str,
        free_params=param_names,
        initial_params=init_dict,
        optimal_params=optimal_dict,
        optimized_expression=opt_expr_str,
        optimal_mae_kcal=best_mae[0],
        callable_fn=final_fn,
        n_function_evals=eval_count[0],
    )
