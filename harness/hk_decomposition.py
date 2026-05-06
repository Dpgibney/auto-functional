"""
Hohenberg-Kohn decomposition: E_xc[ρ] = E_total - T_s[ρ] - V_ext[ρ] - J[ρ].

V_ext and J come from trivial PySCF integrals over the spin-summed DM.
T_s comes from KS inversion via the n2v package (Wu-Yang method).
E_xc_ref is the residual — by construction the identity holds to machine
precision if inversion succeeds; in practice the density residual tells us
how trustworthy T_s (and thus E_xc_ref) is.

Public API:
    decompose(mol, dm_a, dm_b, E_total, *, pbs='cc-pvdz', reg=1e-4,
              gtol=3e-5, tol=1e-10, max_iter=300, guide='fermi_amaldi') -> dict
"""
from __future__ import annotations

import warnings
import numpy as np
from pyscf import scf, dft
from pyscf.dft import numint

import n2v


def compute_V_ext(mol, dm_total):
    """
    External potential energy: electron-nuclear attraction + nuclear-nuclear
    repulsion. Both are rho-dependent in form (V_nn is a constant at fixed
    geometry, but it's a component of E_total).
    """
    h_nuc = mol.intor("int1e_nuc")
    V_ne = float(np.einsum("ij,ji->", dm_total, h_nuc))
    V_nn = float(mol.energy_nuc())
    return V_ne + V_nn


def compute_J(mol, dm_total):
    vj, _ = scf.hf.get_jk(mol, dm_total)
    return 0.5 * float(np.einsum("ij,ji->", dm_total, vj))


def _dm_residual(inv):
    """Max AO-DM element difference. Non-zero for non-idempotent targets."""
    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    return float(max(np.max(np.abs(Da_ks - inv.Dt[0])),
                     np.max(np.abs(Db_ks - inv.Dt[1]))))


def _grid_density_residual(mol, inv, grid_level: int = 5):
    """
    Integrate |rho_KS(r) - rho_target(r)| dr on a PySCF grid.
    This is the physically meaningful inversion quality metric.
    Returns (integrated_abs_diff, max_pointwise_diff, N_electrons_ks, N_electrons_target).
    """
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    ni = numint.NumInt()

    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    dm_ks = Da_ks + Db_ks
    dm_target = np.asarray(inv.Dt[0]) + np.asarray(inv.Dt[1])

    rho_ks = ni.get_rho(mol, dm_ks, grids)
    rho_target = ni.get_rho(mol, dm_target, grids)
    diff = rho_ks - rho_target
    integrated = float(np.sum(np.abs(diff) * grids.weights))
    max_point = float(np.max(np.abs(diff)))
    n_ks = float(np.sum(rho_ks * grids.weights))
    n_target = float(np.sum(rho_target * grids.weights))
    return integrated, max_point, n_ks, n_target


def _build_hf_guess_coeffs(mol, ref):
    """HF occupied orbital coefficients for n2v initial guess."""
    if ref == 1:
        mf = scf.RHF(mol)
    else:
        mf = scf.UHF(mol)
    mf.verbose = 0
    mf.kernel()
    if ref == 1:
        n_occ_a = mol.nelec[0]
        n_occ_b = mol.nelec[1]
        return mf.mo_coeff[:, :n_occ_a], mf.mo_coeff[:, :n_occ_b]
    else:
        n_occ_a = mol.nelec[0]
        n_occ_b = mol.nelec[1]
        return mf.mo_coeff[0][:, :n_occ_a], mf.mo_coeff[1][:, :n_occ_b]


def _single_inversion(mol, dm_a, dm_b, basis_str, pbs, reg, gtol, tol,
                       max_iter, guide, opt_method):
    """One inversion attempt. Returns (inv_object, converged_flag, message)."""
    ref = 1 if mol.spin == 0 else 2
    inv = n2v.Inverter(engine="pyscf")
    inv.set_system(mol, basis_str, ref=ref, pbs=pbs)
    inv.Dt = [np.asarray(dm_a), np.asarray(dm_b)]
    inv.ct = list(_build_hf_guess_coeffs(mol, ref))
    converged = True
    message = "ok"
    kwargs = dict(guide_components=guide, opt_max_iter=max_iter,
                  gtol=gtol, tol=tol, reg=reg)
    if opt_method is not None:
        kwargs["opt_method"] = opt_method
    try:
        inv.invert("wuyang", **kwargs)
    except ValueError as e:
        converged = False
        message = str(e)[:200]
        if hasattr(inv, "opt_info"):
            inv._diagonalize_with_potential_pbs(inv.opt_info.x)
    return inv, converged, message


def _result_from_inv(mol, inv, converged, message):
    T_mat = inv.T
    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    T_s = float(np.einsum("ij,ji->", Da_ks + Db_ks, T_mat))
    dm_residual = _dm_residual(inv)
    grid_resid, grid_max, n_ks, n_tgt = _grid_density_residual(mol, inv)
    n_iter = int(getattr(inv, "opt_info", type("_", (), {"nit": 0})).nit) \
        if hasattr(inv, "opt_info") else -1
    return {
        "T_s": T_s,
        "dm_residual": dm_residual,
        "grid_density_residual": grid_resid,
        "grid_density_max_diff": grid_max,
        "n_electrons_ks": n_ks,
        "n_electrons_target": n_tgt,
        "converged": converged,
        "n_iter": n_iter,
        "message": message,
    }


def invert_Ts(mol, dm_a, dm_b, basis_str, *,
              pbs: str = "aug-cc-pvdz",
              reg: float = 1e-4,
              gtol: float = 3e-5,
              tol: float = 1e-10,
              max_iter: int = 300,
              guide: str = "fermi_amaldi",
              grid_resid_tol: float = 0.1) -> dict:
    """
    Invert the spin-polarized density to obtain T_s via n2v Wu-Yang.

    Wu-Yang has multiple local minima; scipy trust-krylov can settle in a
    poor one with a large density residual. We run up to 4 attempts (different
    optimizer / regularizer / guide) and keep the result with the smallest
    grid-density residual. `grid_resid_tol` is used only to short-circuit on
    a good solution; final quality is *always* reported honestly.

    Never raises — on total failure, returns converged=False for the best
    attempt found.
    """
    attempts = [
        dict(opt_method=None,           reg=reg),       # default trust-krylov
        dict(opt_method="bfgs",         reg=reg),       # BFGS fallback
        dict(opt_method=None,           reg=reg * 10),  # heavier regularization
        dict(opt_method="l-bfgs-b",     reg=reg),       # L-BFGS-B fallback
    ]

    best = None
    best_inv = None
    attempts_log = []
    for i, cfg in enumerate(attempts):
        try:
            inv, conv, msg = _single_inversion(
                mol, dm_a, dm_b, basis_str, pbs,
                cfg["reg"], gtol, tol, max_iter, guide, cfg["opt_method"])
            res = _result_from_inv(mol, inv, conv, msg)
        except Exception as e:
            inv = None
            res = {"T_s": float("nan"), "dm_residual": float("inf"),
                   "grid_density_residual": float("inf"),
                   "grid_density_max_diff": float("inf"),
                   "n_electrons_ks": 0.0, "n_electrons_target": 0.0,
                   "converged": False, "n_iter": -1,
                   "message": f"attempt {i+1} crashed: {str(e)[:150]}"}
        attempts_log.append((cfg, res["grid_density_residual"], res["converged"]))
        if best is None or res["grid_density_residual"] < best["grid_density_residual"]:
            best = res
            best_inv = inv
        if res["converged"] and res["grid_density_residual"] < grid_resid_tol:
            break   # good enough, stop trying

    best["n_attempts"] = len(attempts_log)
    best["attempts_log"] = attempts_log
    best["inverter"] = best_inv  # so callers (switch_to_ks_tau) can extract KS orbitals
    return best


def decompose(mol, dm_a, dm_b, E_total, *,
              pbs: str = "aug-cc-pvdz",
              reg: float = 1e-4,
              gtol: float = 3e-5,
              tol: float = 1e-10,
              max_iter: int = 300,
              guide: str = "fermi_amaldi") -> dict:
    """
    Full HK decomposition for one molecule.

    Returns dict with: T_s, V_ext, J, E_xc_ref, hk_residual (~0 by construction),
    density_residual, converged, n_iter, message, pbs, reg, gtol.
    """
    dm_total = np.asarray(dm_a) + np.asarray(dm_b)
    V_ext = compute_V_ext(mol, dm_total)
    J = compute_J(mol, dm_total)

    # The orbital basis string is inferred from mol.basis
    basis_str = mol.basis if isinstance(mol.basis, str) else "custom"

    inv_result = invert_Ts(mol, dm_a, dm_b, basis_str,
                           pbs=pbs, reg=reg, gtol=gtol, tol=tol,
                           max_iter=max_iter, guide=guide)
    T_s = inv_result["T_s"]
    E_xc_ref = float(E_total - T_s - V_ext - J)

    # Identity residual (trivially 0 by construction, but record to be explicit)
    hk_residual = float(E_total - (T_s + V_ext + J + E_xc_ref))

    return {
        "T_s": T_s,
        "V_ext": V_ext,
        "J": J,
        "E_xc_ref": E_xc_ref,
        "hk_residual": hk_residual,
        "dm_residual": inv_result["dm_residual"],
        "grid_density_residual": inv_result["grid_density_residual"],
        "grid_density_max_diff": inv_result["grid_density_max_diff"],
        "n_electrons_ks": inv_result["n_electrons_ks"],
        "n_electrons_target": inv_result["n_electrons_target"],
        "inversion_converged": inv_result["converged"],
        "inversion_n_iter": inv_result["n_iter"],
        "inversion_message": inv_result["message"],
        "inversion_pbs": pbs,
        "inversion_reg": reg,
        "inversion_gtol": gtol,
        "inversion_guide": guide,
    }
