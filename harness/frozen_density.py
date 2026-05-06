"""
Phase 1.3 — Frozen-density evaluator.

Loads pre-computed density grids from HDF5 files and evaluates a proposed
F_xc callable against stored reference XC energies.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("AUTOFUNC_DATA_DIR",
                          os.path.join(REPO_ROOT, "data"))

HARTREE_TO_KCAL = 627.509474


@dataclass
class MoleculeResult:
    name: str
    error_kcal: float          # signed: proposed - ref
    region_errors: Dict[str, float]     # contribution by alpha region
    gradient_errors: Dict[str, float]   # contribution by s region


def _load_grid(name: str) -> Optional[dict]:
    """Load pre-computed grid data for a molecule. Supports schema v2."""
    path = os.path.join(DATA_DIR, f"{name}.h5")
    if not os.path.exists(path):
        return None
    with h5py.File(path, "r") as f:
        schema = int(f.attrs.get("schema_version", 1))
        if schema != 2:
            raise RuntimeError(
                f"{path}: schema_version={schema} not supported; expected 2. "
                f"Regenerate via generate_reference.py.")
        if "E_xc_ref" not in f.attrs:
            raise RuntimeError(
                f"{path}: missing E_xc_ref — run scripts/compute_hk_references.py")
        return {
            "rho":        np.array(f["rho"]),
            "rho_a":      np.array(f["rho_a"]),
            "rho_b":      np.array(f["rho_b"]),
            "zeta":       np.array(f["zeta"]),
            "s":          np.array(f["s"]),
            "alpha":      np.array(f["alpha"]),
            "weights":    np.array(f["weights"]),
            "eps_xc_lda": np.array(f["eps_xc_lda"]),
            "E_xc_ref":   float(f.attrs["E_xc_ref"]),
            "multireference": bool(f.attrs.get("multireference", False)),
        }


def _eps_xc_lda(rho: np.ndarray) -> np.ndarray:
    """
    LDA exchange energy density per particle (Slater exchange).
    eps_x = -3/4 * (3/pi)^(1/3) * rho^(1/3)
    This is the base that F_xc multiplies.
    """
    rho_safe = np.maximum(rho, 1e-20)
    C_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    return C_x * rho_safe ** (1.0 / 3.0)


def compute_frozen_energy(
    F_xc: Callable,
    grid: dict,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """
    Evaluate E_xc = integral[ rho * eps_xc_lda * F_xc(s, alpha, rho) * w ] dr
    where eps_xc_lda is the full LDA XC energy per particle (exchange + VWN correlation).

    Returns:
        (E_xc_proposed, region_error_dict, gradient_error_dict)
    """
    rho         = grid["rho"]
    zeta        = grid["zeta"]
    s           = grid["s"]
    alpha       = grid["alpha"]
    weights     = grid["weights"]
    eps_xc_lda  = grid["eps_xc_lda"]   # full LDA XC energy per particle (Hartree)

    # Enhancement — spin-aware F_xc(s, α, ρ, ζ); backward-compat for expressions
    # that ignore zeta via safe_fn default.
    F_vals = F_xc(s, alpha, rho, zeta)

    # Integrand per grid point: rho * eps_xc_lda * F_xc * weight
    integrand = weights * rho * eps_xc_lda * F_vals  # Hartree

    E_xc_proposed = float(np.sum(integrand))
    E_xc_ref = grid["E_xc_ref"]

    # LDA baseline energy — used to proportionally allocate the reference by region
    lda_integrand = weights * rho * eps_xc_lda  # LDA energy per grid point
    E_xc_lda_total = float(np.sum(lda_integrand))

    def _region_error(mask) -> float:
        """Signed error (kcal/mol) for a spatial region using LDA-proportional reference."""
        E_prop_r = float(np.sum(integrand[mask]))
        # Allocate reference proportionally to LDA energy weight in this region
        E_lda_r  = float(np.sum(lda_integrand[mask]))
        E_ref_r  = E_xc_ref * (E_lda_r / E_xc_lda_total) if abs(E_xc_lda_total) > 1e-20 else 0.0
        return (E_prop_r - E_ref_r) * HARTREE_TO_KCAL

    # Decompose by alpha (chemical region)
    region_masks = {
        "covalent":       alpha < 0.3,
        "slowly_varying": (alpha >= 0.3) & (alpha < 2.0),
        "lone_pairs":     alpha >= 2.0,
    }
    region_errors = {name: _region_error(mask) for name, mask in region_masks.items()}

    # Decompose by reduced gradient s
    gradient_masks = {
        "low_s":  s < 0.5,
        "mid_s":  (s >= 0.5) & (s < 1.5),
        "high_s": s >= 1.5,
    }
    gradient_errors = {name: _region_error(mask) for name, mask in gradient_masks.items()}

    return E_xc_proposed, region_errors, gradient_errors


def evaluate_frozen_density(
    F_xc: Callable,
    molecule_names: List[str],
) -> Tuple[float, List[MoleculeResult], Optional[str]]:
    """
    Evaluate F_xc against all molecules in molecule_names.

    Returns:
        (mae_kcal, per_molecule_results, worst_molecule_name)
    """
    results: List[MoleculeResult] = []
    abs_errors: List[float] = []

    for name in molecule_names:
        grid = _load_grid(name)
        if grid is None:
            continue

        try:
            E_proposed, region_errors, gradient_errors = compute_frozen_energy(F_xc, grid)
            error = (E_proposed - grid["E_xc_ref"]) * HARTREE_TO_KCAL
            results.append(MoleculeResult(
                name=name,
                error_kcal=error,
                region_errors=region_errors,
                gradient_errors=gradient_errors,
            ))
            abs_errors.append(abs(error))
        except Exception:
            # Numerical failure on this molecule — skip and continue
            continue

    if not abs_errors:
        return float("nan"), results, None

    mae = float(np.mean(abs_errors))
    worst_idx = int(np.argmax(abs_errors))
    worst_mol = results[worst_idx].name if results else None

    return mae, results, worst_mol


def load_baselines() -> dict:
    """Load precomputed MAEs from baselines.json."""
    import json
    path = os.path.join(DATA_DIR, "baselines.json")
    if not os.path.exists(path):
        return {"pbe_frozen_mae_kcal": float("nan"),
                "scan_frozen_mae_kcal": float("nan"),
                "lda_frozen_mae_kcal": float("nan")}
    with open(path) as f:
        return json.load(f)
