"""
Phase 1.2 — Symbolic constraint checker.

Evaluates physical exact conditions on a proposed F_xc(s, alpha, rho).
Returns a list of ConstraintResult objects.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Callable

import numpy as np
import sympy as sp

from .parser import ParseResult, _S, _ALPHA, _RHO, _ZETA


@dataclass
class ConstraintResult:
    name: str
    passed: bool
    value_at_worst: Optional[float]
    worst_point: Optional[dict]
    description: str
    method: str  # "symbolic" or "grid_sample"


# Dense grid for constraint sampling: s in [0,3], alpha in [0,5]
_N = 60
_S_GRID, _ALPHA_GRID = np.meshgrid(
    np.linspace(0.0, 3.0, _N),
    np.linspace(0.0, 5.0, _N),
)
_S_FLAT     = _S_GRID.ravel()
_ALPHA_FLAT = _ALPHA_GRID.ravel()
_RHO_FLAT   = np.ones_like(_S_FLAT) * 0.1  # rho doesn't affect s or alpha dependence
_ZETA_FLAT  = np.zeros_like(_S_FLAT)       # unpolarized default for existing checks

# Upper bound for total effective XC enhancement F_xc = eps_xc / eps_xc_lda.
# This is softer than the Lieb-Oxford exchange bound (1.804) because correlation
# reduces the total XC energy relative to exchange alone.
_FXC_UPPER_BOUND = 1.20
# Strict Lieb-Oxford exchange-only ceiling.
_LIEB_OXFORD_STRICT = 1.804


def check_ueg_limit(parse_result: ParseResult) -> ConstraintResult:
    """F_xc(s=0, alpha=1, rho, zeta=0) = 1 (uniform electron gas limit)."""
    expr = parse_result.sympy_expr
    name = "UEG limit"

    try:
        val_sym = expr.subs([(_S, 0), (_ALPHA, 1), (_ZETA, 0)])
        val = float(val_sym.evalf())
        passed = abs(val - 1.0) < 1e-6
        return ConstraintResult(
            name=name, passed=passed, value_at_worst=val,
            worst_point={"s": 0, "alpha": 1},
            description=f"F_xc(s=0, alpha=1) = {val:.6f}, expected 1.0 (error: {abs(val-1.0):.2e})",
            method="symbolic",
        )
    except Exception as e:
        return ConstraintResult(
            name=name, passed=False, value_at_worst=None,
            worst_point=None,
            description=f"Could not evaluate symbolically: {e}",
            method="symbolic",
        )


def check_lieb_oxford(parse_result: ParseResult) -> ConstraintResult:
    """F_xc(s, alpha) <= 1.20 everywhere (effective total XC enhancement upper bound)."""
    fn = parse_result.callable_fn
    name = "F_xc upper bound"

    vals = fn(_S_FLAT, _ALPHA_FLAT, _RHO_FLAT)
    max_val = float(np.max(vals))
    idx = int(np.argmax(vals))
    passed = max_val <= _FXC_UPPER_BOUND

    return ConstraintResult(
        name=name, passed=passed, value_at_worst=max_val,
        worst_point={"s": float(_S_FLAT[idx]), "alpha": float(_ALPHA_FLAT[idx])},
        description=f"max(F_xc) = {max_val:.4f}, bound = {_FXC_UPPER_BOUND} ({'OK' if passed else 'VIOLATED'})",
        method="grid_sample",
    )


def check_non_negativity(parse_result: ParseResult) -> ConstraintResult:
    """F_xc(s, alpha) >= 0 everywhere."""
    fn = parse_result.callable_fn
    name = "Non-negativity"

    vals = fn(_S_FLAT, _ALPHA_FLAT, _RHO_FLAT)
    min_val = float(np.min(vals))
    idx = int(np.argmin(vals))
    passed = min_val >= 0.0

    return ConstraintResult(
        name=name, passed=passed, value_at_worst=min_val,
        worst_point={"s": float(_S_FLAT[idx]), "alpha": float(_ALPHA_FLAT[idx])},
        description=f"min(F_xc) = {min_val:.4f} ({'OK' if passed else 'VIOLATED: F_xc is negative'})",
        method="grid_sample",
    )


def check_large_s_convergence(parse_result: ParseResult) -> ConstraintResult:
    """F_xc should not diverge as s -> inf."""
    fn = parse_result.callable_fn
    name = "Large-s convergence"

    s_vals = np.array([5.0, 10.0, 50.0, 100.0])
    alpha_vals = np.ones_like(s_vals)
    rho_vals   = np.ones_like(s_vals) * 0.1

    f_vals = fn(s_vals, alpha_vals, rho_vals)
    passed = bool(np.all(np.isfinite(f_vals)) and np.max(np.abs(f_vals)) < 1e6)

    return ConstraintResult(
        name=name, passed=passed,
        value_at_worst=float(f_vals[-1]) if np.isfinite(f_vals[-1]) else float("inf"),
        worst_point={"s": 100.0, "alpha": 1.0},
        description=f"F_xc at s=5,10,50,100: {[f'{v:.3f}' for v in f_vals]}",
        method="grid_sample",
    )


def check_spin_scaling(parse_result: ParseResult) -> ConstraintResult:
    """
    Soft check: F_xc should be close to 1 in the uniform limit and vary
    smoothly. We check that F_xc(0.1, 1, rho) is within [0.8, 1.2]
    (near-UEG regime should not deviate wildly).
    """
    fn = parse_result.callable_fn
    name = "Near-UEG smoothness"

    # Small s, alpha near 1 — should be close to 1
    s_small   = np.linspace(0.0, 0.3, 20)
    alpha_one = np.ones(20)
    rho_arr   = np.ones(20) * 0.1

    vals = fn(s_small, alpha_one, rho_arr)
    max_dev = float(np.max(np.abs(vals - 1.0)))
    passed = max_dev < 0.15  # total F_xc should stay within 15% of UEG in low-s

    return ConstraintResult(
        name=name, passed=passed, value_at_worst=max_dev,
        worst_point=None,
        description=f"Max deviation from 1.0 in s∈[0,0.3], alpha=1: {max_dev:.4f}",
        method="grid_sample",
    )


def check_gradient_expansion(parse_result: ParseResult) -> ConstraintResult:
    """
    Second-order gradient-expansion coefficient mu.
    For F_xc(s, alpha=1) = 1 + mu*s**2 + O(s**4), mu = (1/2) d²F/ds² at s=0.
    Must be nonnegative (gradient corrections add to LDA) and bounded above
    to catch runaway-steep enhancements near the origin.
    """
    expr = parse_result.sympy_expr
    name = "Gradient expansion (mu)"
    try:
        d2 = sp.diff(expr, _S, 2)
        mu_sym = d2.subs([(_S, 0), (_ALPHA, 1), (_RHO, 0.1), (_ZETA, 0)]) / 2
        mu = float(sp.N(mu_sym))
        if not np.isfinite(mu):
            raise ValueError(f"non-finite mu = {mu}")
        passed = bool(0.0 <= mu <= 0.8)
        return ConstraintResult(
            name=name, passed=passed, value_at_worst=mu,
            worst_point={"s": 0, "alpha": 1},
            description=f"mu = (1/2) d²F/ds² at s=0, alpha=1 = {mu:.4f}, target [0, 0.8]",
            method="symbolic",
        )
    except Exception as e:
        return ConstraintResult(
            name=name, passed=False, value_at_worst=None,
            worst_point=None,
            description=f"Could not compute gradient-expansion coefficient: {e}",
            method="symbolic",
        )


def check_large_alpha_lda_limit(parse_result: ParseResult) -> ConstraintResult:
    """
    Soft preference (informational): in the weak-overlap / noncovalent regime
    (large alpha), gradient corrections are often damped toward LDA. This is a
    SCAN-style design heuristic, not a theorem — PBE has no alpha-dependence
    and SCAN itself does not exactly recover F=1 as alpha→∞. Always passes;
    the reported deviation is a hint for the optimizer about noncovalent
    behavior, not a constraint to satisfy.
    """
    fn = parse_result.callable_fn
    name = "Large-alpha softening (soft pref.)"

    s_vals     = np.linspace(0.0, 2.0, 40)
    alpha_vals = np.ones_like(s_vals) * 20.0
    rho_arr    = np.ones_like(s_vals) * 0.1
    vals = fn(s_vals, alpha_vals, rho_arr)
    dev = np.abs(vals - 1.0)
    max_dev = float(np.max(dev))
    idx = int(np.argmax(dev))
    return ConstraintResult(
        name=name, passed=True, value_at_worst=float(vals[idx]),
        worst_point={"s": float(s_vals[idx]), "alpha": 20.0},
        description=f"info-only: max|F_xc(s, alpha=20) - 1| = {max_dev:.4f} "
                    f"(smaller ⇒ more LDA-like at large α; not enforced)",
        method="grid_sample",
    )


def check_lieb_oxford_strict(parse_result: ParseResult) -> ConstraintResult:
    """Strict exchange Lieb-Oxford ceiling F_xc <= 1.804 (hard physical bound)."""
    fn = parse_result.callable_fn
    name = "Lieb-Oxford strict bound"

    vals = fn(_S_FLAT, _ALPHA_FLAT, _RHO_FLAT)
    max_val = float(np.max(vals))
    idx = int(np.argmax(vals))
    passed = max_val <= _LIEB_OXFORD_STRICT
    return ConstraintResult(
        name=name, passed=passed, value_at_worst=max_val,
        worst_point={"s": float(_S_FLAT[idx]), "alpha": float(_ALPHA_FLAT[idx])},
        description=f"max(F_xc) = {max_val:.4f}, strict LO bound = {_LIEB_OXFORD_STRICT} "
                    f"({'OK' if passed else 'VIOLATED'})",
        method="grid_sample",
    )


def check_derivative_smoothness(parse_result: ParseResult) -> ConstraintResult:
    """
    |∂F/∂s| and |∂F/∂alpha| bounded over the physical grid. Catches
    oscillatory / pathological forms that pass value-based checks.
    """
    fn = parse_result.callable_fn
    name = "Derivative smoothness"

    F_grid = fn(_S_FLAT, _ALPHA_FLAT, _RHO_FLAT).reshape(_N, _N)
    # axis 0 = alpha, axis 1 = s (see meshgrid above)
    ds = 3.0 / (_N - 1)
    da = 5.0 / (_N - 1)
    dF_da, dF_ds = np.gradient(F_grid, da, ds)
    # Drop boundary row/col to avoid forward/backward-difference artifacts.
    interior_ds = dF_ds[1:-1, 1:-1]
    interior_da = dF_da[1:-1, 1:-1]
    max_ds = float(np.max(np.abs(interior_ds)))
    max_da = float(np.max(np.abs(interior_da)))
    BOUND = 5.0
    passed = (max_ds <= BOUND) and (max_da <= BOUND)
    return ConstraintResult(
        name=name, passed=passed, value_at_worst=max(max_ds, max_da),
        worst_point=None,
        description=f"max|dF/ds| = {max_ds:.3f}, max|dF/dalpha| = {max_da:.3f}, bound = {BOUND}",
        method="grid_sample",
    )


def check_zeta_symmetry(parse_result: ParseResult) -> ConstraintResult:
    """
    F_xc must be even in the spin polarization ζ: F(s,α,ρ,ζ) = F(s,α,ρ,-ζ).
    Physical reason: swapping α ↔ β spins cannot change the XC energy.
    Checked symbolically when zeta appears in the expression; trivially
    satisfied when zeta does not appear.
    """
    expr = parse_result.sympy_expr
    name = "Zeta symmetry"
    try:
        if _ZETA not in expr.free_symbols:
            return ConstraintResult(
                name=name, passed=True, value_at_worst=0.0,
                worst_point=None,
                description="expression has no zeta dependence (trivially symmetric)",
                method="symbolic",
            )
        diff = sp.simplify(expr.subs(_ZETA, -_ZETA) - expr)
        if diff == 0:
            return ConstraintResult(
                name=name, passed=True, value_at_worst=0.0,
                worst_point=None,
                description="F(s,α,ρ,ζ) = F(s,α,ρ,-ζ) symbolically",
                method="symbolic",
            )
        # Fall back to numerical test on a small grid
        fn = parse_result.callable_fn
        s = np.array([0.0, 0.5, 1.0]); a = np.array([0.5, 1.0, 2.0])
        r = np.ones(3) * 0.1;          z = np.array([0.2, 0.5, 0.8])
        pos = fn(s, a, r, z); neg = fn(s, a, r, -z)
        max_diff = float(np.max(np.abs(pos - neg)))
        passed = max_diff < 1e-8
        return ConstraintResult(
            name=name, passed=passed, value_at_worst=max_diff,
            worst_point=None,
            description=f"max |F(ζ) - F(-ζ)| on test grid = {max_diff:.3e} (need < 1e-8)",
            method="grid_sample",
        )
    except Exception as e:
        return ConstraintResult(
            name=name, passed=False, value_at_worst=None,
            worst_point=None,
            description=f"Could not check zeta symmetry: {e}",
            method="symbolic",
        )


def check_fully_polarized_finiteness(parse_result: ParseResult) -> ConstraintResult:
    """
    F_xc must remain finite and non-negative at the fully-polarized limit ζ=±1.
    Relevant for atoms with open shells and for radical systems.
    """
    fn = parse_result.callable_fn
    name = "Fully-polarized limit"

    s_vals     = np.linspace(0.0, 2.0, 20)
    alpha_vals = np.linspace(0.1, 5.0, 20)
    rho_arr    = np.ones_like(s_vals) * 0.1
    zeta_plus  = np.ones_like(s_vals)
    zeta_minus = -np.ones_like(s_vals)

    vals_p = fn(s_vals, alpha_vals, rho_arr, zeta_plus)
    vals_m = fn(s_vals, alpha_vals, rho_arr, zeta_minus)
    all_vals = np.concatenate([vals_p, vals_m])

    finite = bool(np.all(np.isfinite(all_vals)))
    nonneg = bool(np.all(all_vals >= -1e-8))
    bounded = bool(np.max(np.abs(all_vals)) < _LIEB_OXFORD_STRICT)
    passed = finite and nonneg and bounded
    worst = float(np.max(np.abs(all_vals))) if finite else float("inf")
    return ConstraintResult(
        name=name, passed=passed, value_at_worst=worst,
        worst_point=None,
        description=f"F at ζ=±1: finite={finite}, nonneg={nonneg}, |F|≤{_LIEB_OXFORD_STRICT}={bounded}, max|F|={worst:.3f}",
        method="grid_sample",
    )


ALL_CONSTRAINT_CHECKS = [
    check_ueg_limit,
    check_lieb_oxford,
    check_non_negativity,
    check_large_s_convergence,
    check_spin_scaling,
    check_gradient_expansion,
    check_large_alpha_lda_limit,
    check_lieb_oxford_strict,
    check_derivative_smoothness,
    check_zeta_symmetry,
    check_fully_polarized_finiteness,
]


def run_constraint_checks(parse_result: ParseResult) -> List[ConstraintResult]:
    """Run all constraint checks on a successfully parsed expression."""
    if not parse_result.success:
        return []
    results = []
    for check_fn in ALL_CONSTRAINT_CHECKS:
        try:
            results.append(check_fn(parse_result))
        except Exception as e:
            results.append(ConstraintResult(
                name=check_fn.__name__, passed=False,
                value_at_worst=None, worst_point=None,
                description=f"Constraint check crashed: {e}",
                method="error",
            ))
    return results
