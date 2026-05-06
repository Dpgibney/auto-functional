"""
CCSD(T) relaxed-density + total-energy driver.

Public API:
  run_ccsd_t_reference(mol) -> dict with keys:
    dm_a, dm_b     : AO-basis spin-resolved density matrices (symmetrized, float64)
    E_total        : CCSD(T) total energy (Ha)
    E_hf           : HF total energy (Ha)
    E_corr         : CCSD correlation energy (Ha)
    E_t            : (T) perturbative correction (Ha)
    T1_diagnostic  : T1 amplitude diagnostic (>=0.02 warns, >=0.05 flags MR)
    ccsd_converged : bool
    method         : "RCCSD(T)" or "UCCSD(T)"
    multireference : bool (True if T1 >= 0.05)

Closed-shell path uses pyscf.cc.ccsd_t_lambda_slow + ccsd_t_rdm_slow.
Open-shell path uses pyscf.cc.uccsd_t_lambda + uccsd_t_rdm.
"""
from __future__ import annotations

import numpy as np
from pyscf import scf, cc
from pyscf.cc import ccsd_t_lambda_slow, ccsd_t_rdm_slow
from pyscf.cc import uccsd_t_lambda, uccsd_t_rdm


_T1_WARN_THRESHOLD = 0.02
_T1_FAIL_THRESHOLD = 0.05


def _symmetrize(M):
    return 0.5 * (M + M.T)


def _uccsd_t1_diagnostic(ccsd):
    t1a, t1b = ccsd.t1
    nocc_a = t1a.shape[0]
    nocc_b = t1b.shape[0]
    norm_sq = float(np.linalg.norm(t1a) ** 2 + np.linalg.norm(t1b) ** 2)
    return float(np.sqrt(norm_sq / (nocc_a + nocc_b)))


def _run_rccsd_t(mol):
    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.kernel()
    ccsd = cc.CCSD(mf)
    ccsd.verbose = 0
    ccsd.kernel()
    t1_diag = ccsd.get_t1_diagnostic()
    e_t = ccsd.ccsd_t()
    eris = ccsd.ao2mo()
    _, l1, l2 = ccsd_t_lambda_slow.kernel(ccsd, eris, ccsd.t1, ccsd.t2, verbose=0)
    dm1_mo = ccsd_t_rdm_slow.make_rdm1(ccsd, ccsd.t1, ccsd.t2, l1, l2, eris=eris)
    mo = mf.mo_coeff
    dm_ao_total = _symmetrize(mo @ dm1_mo @ mo.T)
    # Closed-shell: split evenly
    dm_a = 0.5 * dm_ao_total
    dm_b = dm_a.copy()
    return {
        "dm_a": dm_a, "dm_b": dm_b,
        "E_total": float(mf.e_tot + ccsd.e_corr + e_t),
        "E_hf": float(mf.e_tot),
        "E_corr": float(ccsd.e_corr),
        "E_t": float(e_t),
        "T1_diagnostic": float(t1_diag),
        "ccsd_converged": bool(ccsd.converged),
        "method": "RCCSD(T)",
        "multireference": bool(t1_diag >= _T1_FAIL_THRESHOLD),
    }


def _run_uccsd_t(mol):
    mf = scf.UHF(mol)
    mf.verbose = 0
    mf.kernel()
    ccsd = cc.UCCSD(mf)
    ccsd.verbose = 0
    ccsd.kernel()
    t1_diag = _uccsd_t1_diagnostic(ccsd)
    e_t = ccsd.ccsd_t()
    eris = ccsd.ao2mo()
    _, l1, l2 = uccsd_t_lambda.kernel(ccsd, eris, ccsd.t1, ccsd.t2, verbose=0)
    dm_a_mo, dm_b_mo = uccsd_t_rdm.make_rdm1(ccsd, ccsd.t1, ccsd.t2, l1, l2, eris=eris)
    mo_a, mo_b = mf.mo_coeff
    dm_a = _symmetrize(mo_a @ dm_a_mo @ mo_a.T)
    dm_b = _symmetrize(mo_b @ dm_b_mo @ mo_b.T)
    return {
        "dm_a": dm_a, "dm_b": dm_b,
        "E_total": float(mf.e_tot + ccsd.e_corr + e_t),
        "E_hf": float(mf.e_tot),
        "E_corr": float(ccsd.e_corr),
        "E_t": float(e_t),
        "T1_diagnostic": float(t1_diag),
        "ccsd_converged": bool(ccsd.converged),
        "method": "UCCSD(T)",
        "multireference": bool(t1_diag >= _T1_FAIL_THRESHOLD),
    }


def run_ccsd_t_reference(mol) -> dict:
    """Run CCSD(T) with relaxed 1-RDM. Dispatches on mol.spin."""
    if mol.spin == 0:
        return _run_rccsd_t(mol)
    return _run_uccsd_t(mol)
