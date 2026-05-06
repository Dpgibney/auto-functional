"""
Phase 1.1 — Expression parser and validator.

Takes a string expression in terms of s, alpha, rho and returns either:
  - A compiled NumPy callable F_xc(s, alpha, rho)
  - A structured error dict
"""

from __future__ import annotations
import warnings
from typing import Callable, Optional, Union

import numpy as np
import sympy as sp

# Allowed symbols in expressions
_S     = sp.Symbol("s",     nonnegative=True)
_ALPHA = sp.Symbol("alpha", nonnegative=True)
_RHO   = sp.Symbol("rho",   positive=True)
_ZETA  = sp.Symbol("zeta",  real=True)   # spin polarization (ρ_α - ρ_β)/ρ, in [-1,1]

# Allowed functions (sympy names → numpy equivalents)
_ALLOWED_LOCALS = {
    "s": _S, "alpha": _ALPHA, "rho": _RHO, "zeta": _ZETA,
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
    "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh,
    "Abs": sp.Abs, "sign": sp.sign,
    "pi": sp.pi, "E": sp.E,
}

# Small test grid used for safety checks
_TEST_S     = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0])
_TEST_ALPHA = np.array([0.0, 0.5, 1.0, 2.0, 5.0,  1.0,  1.0])
_TEST_RHO   = np.ones(7) * 0.1
_TEST_ZETA  = np.array([0.0, 0.3, 0.0, -0.5, 0.8,  0.0,  1.0])


class ParseResult:
    def __init__(
        self,
        success: bool,
        expr_str: str,
        sympy_expr=None,
        callable_fn: Optional[Callable] = None,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
    ):
        self.success = success
        self.expr_str = expr_str
        self.sympy_expr = sympy_expr
        self.callable_fn = callable_fn
        self.error_type = error_type
        self.error_message = error_message

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "expr_str": self.expr_str,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


def parse_expression(expr_str: str) -> ParseResult:
    """
    Parse and compile a string expression for F_xc(s, alpha, rho).

    Returns a ParseResult with .callable_fn set if successful.
    """
    expr_str = expr_str.strip()

    # Step 1: SymPy parse
    try:
        sympy_expr = sp.sympify(expr_str, locals=_ALLOWED_LOCALS, evaluate=True)
    except Exception as e:
        return ParseResult(
            success=False, expr_str=expr_str,
            error_type="parse_failure",
            error_message=f"SymPy could not parse expression: {e}",
        )

    # Step 2: Check for disallowed symbols (e.g. undefined variables)
    free_syms = sympy_expr.free_symbols
    allowed_syms = {_S, _ALPHA, _RHO, _ZETA}
    extra = free_syms - allowed_syms
    if extra:
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="unknown_symbol",
            error_message=f"Unknown symbols in expression: {extra}. Allowed: s, alpha, rho, zeta",
        )

    # Step 3: Lambdify to numpy
    try:
        fn = sp.lambdify([_S, _ALPHA, _RHO, _ZETA], sympy_expr, modules="numpy")
    except Exception as e:
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="compile_failure",
            error_message=f"Failed to compile to numpy callable: {e}",
        )

    # Step 4: Safety check on test grid
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = fn(_TEST_S, _TEST_ALPHA, _TEST_RHO, _TEST_ZETA)
        result = np.asarray(result, dtype=complex)
    except Exception as e:
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="eval_failure",
            error_message=f"Expression crashed on test grid: {e}",
        )

    if np.any(np.imag(result) != 0):
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="complex_output",
            error_message="Expression produces complex (non-real) values on test grid",
        )

    result = np.real(result)
    if np.any(np.isnan(result)):
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="nan_output",
            error_message="Expression produces NaN on test grid",
        )

    if np.any(np.isinf(result)):
        return ParseResult(
            success=False, expr_str=expr_str,
            sympy_expr=sympy_expr,
            error_type="inf_output",
            error_message="Expression produces Inf on test grid (possible divergence)",
        )

    # Wrap in a safe evaluator
    def safe_fn(s_arr, alpha_arr, rho_arr, zeta_arr=None):
        if zeta_arr is None:
            zeta_arr = np.zeros_like(np.asarray(s_arr, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = fn(s_arr, alpha_arr, rho_arr, zeta_arr)
        return np.where(np.isfinite(out), out, 0.0)

    return ParseResult(
        success=True,
        expr_str=expr_str,
        sympy_expr=sympy_expr,
        callable_fn=safe_fn,
    )
