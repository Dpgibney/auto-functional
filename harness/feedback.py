"""
Phase 1.5 — Feedback object and top-level evaluation entry point.

FeedbackObject holds all results from parsing through SCF evaluation,
plus a programmatically generated plain-language summary.
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import numpy as np

from .parser import parse_expression, ParseResult
from .constraints import run_constraint_checks, ConstraintResult
from .frozen_density import evaluate_frozen_density, load_baselines, MoleculeResult
from .optimizer import detect_free_params, optimize_expression, OptimizationResult
from .scf_evaluator import evaluate_scf


@dataclass
class FeedbackObject:
    # Meta
    proposed_expression: str
    evaluation_time_seconds: float

    # Layer 0: parse/compile
    parse_success: bool
    parse_error: Optional[str]

    # Layer 1: constraints
    constraints: List[dict]
    all_constraints_passed: bool

    # Layer 2: frozen-density
    frozen_mae_kcal: Optional[float]
    frozen_errors_by_region: Optional[Dict[str, float]]
    frozen_errors_by_gradient: Optional[Dict[str, float]]
    frozen_worst_molecule: Optional[str]

    # Layer 3: self-consistent (None if not run)
    sc_mae_kcal: Optional[float]
    density_relaxation_penalty: Optional[float]
    sc_worst_molecule: Optional[str]

    # Parameter optimization (populated when expression has free params a, b, c, ...)
    no_free_params: bool   # True when LLM forgot to use free parameters
    optimized_params: Optional[Dict[str, float]]
    optimized_expression: Optional[str]
    n_optimization_evals: Optional[int]

    # Comparison
    pbe_frozen_mae: float
    scan_frozen_mae: float
    relative_to_pbe: Optional[float]

    # Summary
    summary: str

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def to_prompt_text(self) -> str:
        """
        Format the feedback as text to append to the LLM conversation.
        """
        lines = [
            "=== EVALUATION FEEDBACK ===",
            f"Expression: {self.proposed_expression}",
            f"Time: {self.evaluation_time_seconds:.2f}s",
            "",
            "--- Parse ---",
            f"Parse success: {self.parse_success}",
        ]
        if not self.parse_success:
            lines.append(f"Parse error: {self.parse_error}")
            lines.append("")
            lines.append(self.summary)
            return "\n".join(lines)

        if self.no_free_params:
            lines += [
                "",
                "*** ERROR: NO FREE PARAMETERS DETECTED ***",
                "Your expression contains no free scalar parameters (a, b, c, ...).",
                "You must use named parameters so that Nelder-Mead can optimise them.",
                "Example: use `1 + a*(1-exp(-b*s**2))` instead of `1 + 0.074*(1-exp(-6*s**2))`.",
                "Please rewrite your expression with free parameters and provide <initial_params>.",
            ]

        if self.optimized_params is not None:
            lines += ["", "--- Parameter Optimization ---"]
            param_str = ", ".join(f"{k}={v:.6g}" for k, v in sorted(self.optimized_params.items()))
            lines.append(f"  Optimized values: {param_str}")
            lines.append(f"  Optimized expression: {self.optimized_expression}")
            lines.append(f"  Optimization evaluations: {self.n_optimization_evals}")
            lines.append("  (constraints and MAE are evaluated at these optimal values)")

        lines += ["", "--- Constraints ---"]
        for c in self.constraints:
            status = "PASS" if c["passed"] else "FAIL"
            lines.append(f"  [{status}] {c['name']}: {c['description']}")

        if self.frozen_mae_kcal is not None:
            lines += [
                "",
                "--- Frozen-Density Errors ---",
                f"  MAE: {self.frozen_mae_kcal:.3f} kcal/mol",
                f"  PBE MAE: {self.pbe_frozen_mae:.3f} kcal/mol",
                f"  SCAN MAE: {self.scan_frozen_mae:.3f} kcal/mol",
                f"  Relative to PBE: {self.relative_to_pbe:.3f}" if self.relative_to_pbe is not None else "",
                f"  Worst molecule: {self.frozen_worst_molecule}",
                "",
                "  By chemical region (alpha-based):",
            ]
            if self.frozen_errors_by_region:
                for region, err in self.frozen_errors_by_region.items():
                    lines.append(f"    {region}: {err:+.3f} kcal/mol")
            lines += ["", "  By gradient regime (s-based):"]
            if self.frozen_errors_by_gradient:
                for grad, err in self.frozen_errors_by_gradient.items():
                    lines.append(f"    {grad}: {err:+.3f} kcal/mol")

        if self.sc_mae_kcal is not None:
            lines += [
                "",
                "--- Self-Consistent Errors ---",
                f"  SC MAE: {self.sc_mae_kcal:.3f} kcal/mol",
                f"  Density relaxation penalty: {self.density_relaxation_penalty:.3f} kcal/mol",
                f"  SC worst molecule: {self.sc_worst_molecule}",
            ]

        lines += ["", "--- Summary ---", self.summary]
        return "\n".join(lines)


def _generate_summary(fb: FeedbackObject) -> str:
    """Programmatically generate a 3–5 sentence plain-language summary."""
    parts = []

    if not fb.parse_success:
        return f"The expression could not be parsed. Error: {fb.parse_error}. Please revise the syntax."

    if fb.optimized_params is not None:
        param_str = ", ".join(f"{k}={v:.4g}" for k, v in sorted(fb.optimized_params.items()))
        parts.append(
            f"Parameter optimisation converged to [{param_str}] "
            f"in {fb.n_optimization_evals} evaluations."
        )

    failed = [c["name"] for c in fb.constraints if not c["passed"]]
    if failed:
        parts.append(
            f"Your functional violates {len(failed)} exact constraint(s): {', '.join(failed)}."
        )
        if "UEG limit" in failed:
            parts.append(
                "The most critical failure is the uniform electron gas limit — F_xc(s=0, alpha=1, ρ, ζ=0) must equal 1.0 exactly."
            )
        if "Zeta symmetry" in failed:
            parts.append(
                "F_xc must be even in ζ — use ζ² or ζ⁴, never odd powers, since α↔β spin swap can't change XC."
            )
    else:
        parts.append("Your functional passes all exact constraints.")

    if fb.frozen_mae_kcal is not None:
        if fb.relative_to_pbe is not None:
            better_worse = "better than" if fb.relative_to_pbe < 1.0 else "worse than"
            parts.append(
                f"The frozen-density MAE is {fb.frozen_mae_kcal:.2f} kcal/mol, "
                f"{abs(1.0 - fb.relative_to_pbe)*100:.0f}% {better_worse} PBE ({fb.pbe_frozen_mae:.2f} kcal/mol)."
            )

        # Find dominant error region
        if fb.frozen_errors_by_region:
            dominant_region = max(fb.frozen_errors_by_region, key=lambda k: abs(fb.frozen_errors_by_region[k]))
            dominant_val = fb.frozen_errors_by_region[dominant_region]
            sign = "overbinding" if dominant_val < 0 else "underbinding"
            parts.append(
                f"The primary source of error is in the {dominant_region} region "
                f"(alpha-based), contributing {dominant_val:+.2f} kcal/mol of {sign}."
            )

        if fb.frozen_errors_by_gradient:
            dominant_grad = max(fb.frozen_errors_by_gradient, key=lambda k: abs(fb.frozen_errors_by_gradient[k]))
            dominant_gval = fb.frozen_errors_by_gradient[dominant_grad]
            parts.append(
                f"By gradient regime, the {dominant_grad.replace('_', ' ')} range dominates "
                f"with {dominant_gval:+.2f} kcal/mol."
            )

    if fb.sc_mae_kcal is not None:
        parts.append(
            f"Self-consistent MAE is {fb.sc_mae_kcal:.2f} kcal/mol "
            f"(density relaxation penalty: {fb.density_relaxation_penalty:.2f} kcal/mol)."
        )

    return " ".join(parts) if parts else "No summary available."


def evaluate(
    expression: str,
    training_molecules: List[str],
    run_scf_layer: bool = False,
    frozen_mae_threshold_factor: float = 2.0,
    basis: str = "aug-cc-pVDZ",
    initial_params: Optional[Dict[str, float]] = None,
) -> FeedbackObject:
    """
    Top-level evaluation entry point.

    If *expression* contains free scalar parameters (symbols other than s,
    alpha, rho), Nelder-Mead is used to optimise those parameters to minimise
    frozen-density MAE before running constraint and accuracy checks.

    Runs all layers and returns a fully populated FeedbackObject.
    SCF (Layer 3) is gated: only runs if Layer 1 passes and Layer 2 MAE
    is below frozen_mae_threshold_factor × PBE baseline.
    """
    t0 = time.time()
    baselines = load_baselines()
    pbe_mae  = baselines.get("pbe_frozen_mae_kcal", float("nan"))
    scan_mae = baselines.get("scan_frozen_mae_kcal", float("nan"))

    # --- Layer 0a: Detect free parameters and optimise if present --------
    opt_result: Optional[OptimizationResult] = None
    free_params = detect_free_params(expression)
    callable_fn = None

    if free_params:
        print(f"  Free params detected: {free_params} — running Nelder-Mead optimisation...")
        opt_result = optimize_expression(expression, training_molecules, initial_params)
        if opt_result.success:
            print(f"  Optimisation done: {opt_result.n_function_evals} evals, "
                  f"MAE={opt_result.optimal_mae_kcal:.3f} kcal/mol")
            print(f"  Params: " +
                  ", ".join(f"{k}={v:.6g}" for k, v in sorted(opt_result.optimal_params.items())))
            callable_fn = opt_result.callable_fn
        else:
            print(f"  Optimisation failed: {opt_result.error_message}")

    # --- Layer 0b: Parse (for constraint checks, or if no free params) ---
    # We need a ParseResult for constraint checks regardless.
    # If optimisation succeeded, also parse the substituted expression.
    expr_to_parse = (opt_result.optimized_expression
                     if (opt_result and opt_result.success and opt_result.optimized_expression)
                     else expression)
    parse_result = parse_expression(expr_to_parse)

    # If optimisation gave us a callable, use it (avoids double lambdify).
    if callable_fn is None and parse_result.success:
        callable_fn = parse_result.callable_fn

    if not parse_result.success:
        elapsed = time.time() - t0
        opt_params = opt_result.optimal_params if (opt_result and opt_result.success) else None
        opt_expr   = opt_result.optimized_expression if (opt_result and opt_result.success) else None
        n_evals    = opt_result.n_function_evals if opt_result else None
        fb = FeedbackObject(
            proposed_expression=expression,
            evaluation_time_seconds=elapsed,
            parse_success=False,
            parse_error=parse_result.error_message,
            constraints=[], all_constraints_passed=False,
            frozen_mae_kcal=None, frozen_errors_by_region=None,
            frozen_errors_by_gradient=None, frozen_worst_molecule=None,
            sc_mae_kcal=None, density_relaxation_penalty=None, sc_worst_molecule=None,
            no_free_params=not bool(free_params),
            optimized_params=opt_params, optimized_expression=opt_expr,
            n_optimization_evals=n_evals,
            pbe_frozen_mae=pbe_mae, scan_frozen_mae=scan_mae,
            relative_to_pbe=None,
            summary="",
        )
        fb.summary = _generate_summary(fb)
        return fb

    # --- Layer 1: Constraints ---
    constraint_results = run_constraint_checks(parse_result)
    all_passed = all(c.passed for c in constraint_results)
    constraints_dicts = [
        {
            "name": c.name,
            "passed": c.passed,
            "value_at_worst": c.value_at_worst,
            "worst_point": c.worst_point,
            "description": c.description,
        }
        for c in constraint_results
    ]

    # --- Layer 2: Frozen-density ---
    frozen_mae = None
    frozen_errors_by_region = None
    frozen_errors_by_gradient = None
    frozen_worst = None
    relative_to_pbe = None

    # If optimisation already computed the MAE, reuse it to avoid a second pass.
    if opt_result and opt_result.success and opt_result.optimal_mae_kcal is not None:
        frozen_mae = opt_result.optimal_mae_kcal
        _, mol_results, frozen_worst = evaluate_frozen_density(callable_fn, training_molecules)
    else:
        frozen_mae, mol_results, frozen_worst = evaluate_frozen_density(
            callable_fn, training_molecules
        )

    # Aggregate region/gradient errors across all molecules
    if mol_results:
        frozen_errors_by_region = {}
        frozen_errors_by_gradient = {}
        for mol_r in mol_results:
            for k, v in mol_r.region_errors.items():
                frozen_errors_by_region[k] = frozen_errors_by_region.get(k, 0.0) + v
            for k, v in mol_r.gradient_errors.items():
                frozen_errors_by_gradient[k] = frozen_errors_by_gradient.get(k, 0.0) + v

    if frozen_mae is not None and np.isfinite(frozen_mae) and np.isfinite(pbe_mae) and pbe_mae > 0:
        relative_to_pbe = frozen_mae / pbe_mae

    # --- Layer 3: SCF (gated) ---
    sc_mae = None
    density_relaxation_penalty = None
    sc_worst = None

    should_run_scf = (
        run_scf_layer
        and all_passed
        and frozen_mae is not None
        and np.isfinite(frozen_mae)
        and np.isfinite(pbe_mae)
        and frozen_mae < frozen_mae_threshold_factor * pbe_mae
    )

    if should_run_scf:
        scf_data = evaluate_scf(
            parse_result.callable_fn, training_molecules,
            frozen_mae_kcal=frozen_mae, basis=basis,
        )
        sc_mae = scf_data["sc_mae_kcal"]
        density_relaxation_penalty = scf_data["density_relaxation_penalty"]
        sc_worst = scf_data["sc_worst_molecule"]

    elapsed = time.time() - t0

    opt_params = opt_result.optimal_params if (opt_result and opt_result.success) else None
    opt_expr   = opt_result.optimized_expression if (opt_result and opt_result.success) else None
    n_evals    = opt_result.n_function_evals if opt_result else None

    fb = FeedbackObject(
        proposed_expression=expression,
        evaluation_time_seconds=elapsed,
        parse_success=True,
        parse_error=None,
        constraints=constraints_dicts,
        all_constraints_passed=all_passed,
        frozen_mae_kcal=frozen_mae,
        frozen_errors_by_region=frozen_errors_by_region,
        frozen_errors_by_gradient=frozen_errors_by_gradient,
        frozen_worst_molecule=frozen_worst,
        sc_mae_kcal=sc_mae,
        density_relaxation_penalty=density_relaxation_penalty,
        sc_worst_molecule=sc_worst,
        no_free_params=not bool(free_params),
        optimized_params=opt_params,
        optimized_expression=opt_expr,
        n_optimization_evals=n_evals,
        pbe_frozen_mae=pbe_mae,
        scan_frozen_mae=scan_mae,
        relative_to_pbe=relative_to_pbe,
        summary="",
    )
    fb.summary = _generate_summary(fb)
    return fb
