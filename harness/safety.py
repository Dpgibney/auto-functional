"""
Phase 3.1 — Numerical safety utilities.

Pre-screening expressions for pathological growth behavior using SymPy
order-of-growth analysis before committing to full numerical evaluation.
"""

from __future__ import annotations
from typing import Optional

import sympy as sp

from .parser import _S, _ALPHA, _RHO, _ALLOWED_LOCALS

# Expressions whose large-s growth is super-exponential are screened out
_GROWTH_THRESHOLD = 1e10


def check_growth_rate(expr_str: str) -> tuple[bool, str]:
    """
    Use SymPy to check whether the expression grows pathologically fast.

    Returns (is_safe, reason_string).
    """
    try:
        expr = sp.sympify(expr_str, locals=_ALLOWED_LOCALS)
    except Exception:
        return True, "parse error (handled elsewhere)"

    # Check growth as s → ∞ with alpha fixed to 1
    try:
        expr_alpha1 = expr.subs(_ALPHA, 1)
        order = sp.Order(expr_alpha1, (_S, sp.oo))
        # If the order is not a polynomial or slower, flag it
        leading = sp.limit(expr_alpha1 / sp.exp(_S), _S, sp.oo)
        if leading == sp.oo or leading == -sp.oo:
            return False, "Expression grows faster than exp(s) as s→∞, which is unphysical"
    except Exception:
        pass

    # Spot-check: evaluate at very large s
    try:
        fn = sp.lambdify([_S, _ALPHA], expr, modules="numpy")
        import numpy as np
        val = fn(100.0, 1.0)
        if not (isinstance(val, (int, float)) or (hasattr(val, '__float__'))):
            return False, "Expression returns non-scalar at s=100"
        val = float(val)
        if abs(val) > _GROWTH_THRESHOLD:
            return False, f"Expression value at s=100, alpha=1 is {val:.2e}, which is too large"
    except Exception as e:
        return False, f"Expression evaluation failed at s=100: {e}"

    return True, "OK"
