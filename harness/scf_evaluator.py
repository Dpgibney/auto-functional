"""
Phase 1.4 — Self-consistent (SCF) evaluator.

Runs full DFT calculations with a custom XC kernel injected into PySCF.
Only called when Layer 1+2 pass (gated evaluation).
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from pyscf import dft, gto
from pyscf.dft import numint

from molecules import build_mol, MOLECULES

HARTREE_TO_KCAL = 627.509474


@dataclass
class SCFResult:
    name: str
    converged: bool
    total_energy: float       # Hartree
    error_kcal: float         # vs stored CCSD(T) reference (or PBE if unavailable)
    scf_time: float


class CustomNumInt(numint.NumInt):
    """
    PySCF NumInt subclass that injects a custom F_xc enhancement factor.

    The enhancement is applied on top of the LDA exchange baseline:
      eps_xc = eps_x_lda * F_xc(s, alpha, rho)

    This is a simplified interface — a production version would also need
    XC potential derivatives for forces/geometry optimization.
    """

    def __init__(self, F_xc: Callable):
        super().__init__()
        self._F_xc = F_xc

    def eval_xc(self, xc_code, rho_input, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
        """
        Custom XC evaluator called by PySCF during SCF iterations.

        rho_input: (6, N) for meta-GGA — [rho, drho/dx, drho/dy, drho/dz, laplacian, tau]
        Returns: (exc, vxc, fxc, kxc) — we only implement exc and vxc(rho part).
        """
        if spin == 0:
            rho_data = rho_input
        else:
            # Spin-polarized: sum alpha+beta densities
            rho_data = rho_input[0] + rho_input[1]

        rho   = np.maximum(rho_data[0], 1e-20)
        drho  = rho_data[1:4]
        # with_lapl=False → (5,N): [rho,dx,dy,dz,tau]
        # with_lapl=True  → (6,N): [rho,dx,dy,dz,lapl,tau]
        if rho_data.shape[0] >= 6:
            tau = rho_data[5]
        elif rho_data.shape[0] == 5:
            tau = rho_data[4]
        else:
            tau = np.zeros_like(rho)

        sigma = np.sum(drho**2, axis=0)

        # Reduced gradient
        kF = (3.0 * np.pi**2 * rho) ** (1.0 / 3.0)
        s  = np.sqrt(sigma) / (2.0 * kF * rho)

        # Alpha (iso-orbital indicator)
        tau_W   = sigma / (8.0 * rho)
        tau_UEG = (3.0 / 10.0) * (3.0 * np.pi**2) ** (2.0 / 3.0) * rho ** (5.0 / 3.0)
        alpha   = np.maximum((tau - tau_W) / np.maximum(tau_UEG, 1e-20), 0.0)

        # LDA exchange energy density per particle
        C_x   = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
        eps_x = C_x * rho ** (1.0 / 3.0)

        # Enhancement
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            F_vals = self._F_xc(s, alpha, rho)
        F_vals = np.where(np.isfinite(F_vals), F_vals, 1.0)

        exc = eps_x * F_vals  # energy per particle

        # First-order potential: vxc ≈ d(rho*exc)/drho (simplified, finite difference)
        # For a minimal working implementation we use the local approximation
        vrho = (4.0 / 3.0) * eps_x * F_vals  # LDA-like approximation

        # Return format expected by PySCF: (exc, vxc, fxc, kxc)
        # vxc = (vrho, vsigma, vlapl, vtau)
        vsigma = np.zeros_like(rho)
        vlapl  = np.zeros_like(rho)
        vtau   = np.zeros_like(rho)

        vxc = (vrho, vsigma, vlapl, vtau)
        return exc, vxc, None, None


def run_scf(
    name: str,
    F_xc: Callable,
    basis: str = "aug-cc-pVDZ",
    max_cycle: int = 100,
    conv_tol: float = 1e-8,
    timeout_seconds: float = 120.0,
) -> SCFResult:
    """Run a self-consistent DFT calculation with the custom F_xc."""
    mol = build_mol(name, basis=basis)
    spec = MOLECULES[name]

    t0 = time.time()

    try:
        if spec["spin"] == 0:
            mf = dft.RKS(mol)
        else:
            mf = dft.ROKS(mol)

        mf.verbose = 0
        mf.max_cycle = max_cycle
        mf.conv_tol  = conv_tol
        mf._numint   = CustomNumInt(F_xc)
        # Use meta-GGA grid (needed for tau)
        mf.grids.level = 3
        mf.xc = "custom"  # marker — CustomNumInt overrides eval_xc

        energy = mf.kernel()
        converged = mf.converged
        scf_time = time.time() - t0

        return SCFResult(
            name=name,
            converged=converged,
            total_energy=float(energy),
            error_kcal=float("nan"),  # filled by caller
            scf_time=scf_time,
        )

    except Exception as e:
        return SCFResult(
            name=name,
            converged=False,
            total_energy=float("nan"),
            error_kcal=float("nan"),
            scf_time=time.time() - t0,
        )


def evaluate_scf(
    F_xc: Callable,
    molecule_names: List[str],
    frozen_mae_kcal: float,
    basis: str = "aug-cc-pVDZ",
    pbe_reference_energies: Optional[Dict[str, float]] = None,
) -> dict:
    """
    Run SCF for all molecules and return aggregate results.

    Uses PBE total energies as reference if CCSD(T) not available.
    """
    import os, json
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    ref_path = os.path.join(data_dir, "scf_references.json")
    references = {}
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            references = json.load(f)

    scf_results: List[SCFResult] = []
    abs_errors: List[float] = []
    n_failed = 0

    for name in molecule_names:
        result = run_scf(name, F_xc, basis=basis)
        if not result.converged or not np.isfinite(result.total_energy):
            n_failed += 1
            continue

        # Compare vs reference
        ref_e = references.get(name, float("nan"))
        if np.isfinite(ref_e):
            result.error_kcal = (result.total_energy - ref_e) * HARTREE_TO_KCAL
            abs_errors.append(abs(result.error_kcal))

        scf_results.append(result)

    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    worst = None
    if scf_results and abs_errors:
        worst_idx = int(np.argmax(abs_errors))
        worst = scf_results[worst_idx].name

    density_relaxation_penalty = abs(mae - frozen_mae_kcal) if np.isfinite(mae) else float("nan")

    return {
        "sc_mae_kcal": mae,
        "density_relaxation_penalty": density_relaxation_penalty,
        "sc_worst_molecule": worst,
        "n_converged": len(scf_results),
        "n_failed": n_failed,
    }
