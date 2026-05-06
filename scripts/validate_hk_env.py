"""
Phase 0 validator: end-to-end HK decomposition on H and He.

Exits:
- H atom (1 electron, spin=1/2): exact T_s = 0.5 Ha for the exact density.
  The CCSD density equals HF density here (1 electron, no correlation).
  Exchange-correlation = -J[rho] (1e SIE cancels the full fictitious J).
- He atom (2 electrons, singlet): reference T_s ≈ 2.867 Ha from literature
  (near HF limit); E_xc ≈ -1.068 Ha at the HF density.

Success criterion: HK identity residual E_total - (T_s + V_ext + J + E_xc_ref)
should be < 1 mHa once T_s is inverted. E_xc_ref itself is *defined* as the
residual, so the interesting diagnostic is T_s vs the known value.
"""
from __future__ import annotations

import numpy as np
from pyscf import gto, scf, cc
from pyscf.cc import ccsd_t_lambda_slow, ccsd_t_rdm_slow
from pyscf.cc import uccsd_t_lambda, uccsd_t_rdm

import n2v


def build_mol(atom: str, spin: int, basis: str = "aug-cc-pvdz"):
    mol = gto.Mole()
    mol.atom = atom
    mol.spin = spin
    mol.basis = basis
    mol.verbose = 0
    mol.build()
    return mol


def run_ccsd_t_restricted(mol):
    """Closed-shell CCSD(T) with relaxed 1-RDM."""
    mf = scf.RHF(mol).run(verbose=0)
    ccsd = cc.CCSD(mf).run(verbose=0)
    e_t = ccsd.ccsd_t()
    eris = ccsd.ao2mo()
    l1, l2 = ccsd_t_lambda_slow.kernel(ccsd, eris, ccsd.t1, ccsd.t2, verbose=0)[1:]
    dm1_mo = ccsd_t_rdm_slow.make_rdm1(ccsd, ccsd.t1, ccsd.t2, l1, l2, eris=eris)
    # Transform MO -> AO
    mo = mf.mo_coeff
    dm1_ao = mo @ dm1_mo @ mo.T
    # Symmetrize
    dm1_ao = 0.5 * (dm1_ao + dm1_ao.T)
    E_total = mf.e_tot + ccsd.e_corr + e_t
    return mf, ccsd, dm1_ao, E_total


def run_ccsd_t_unrestricted(mol):
    """Open-shell UCCSD(T) with relaxed 1-RDM (returns (dm_a, dm_b) in AO)."""
    mf = scf.UHF(mol).run(verbose=0)
    ccsd = cc.UCCSD(mf).run(verbose=0)
    e_t = ccsd.ccsd_t()
    eris = ccsd.ao2mo()
    l1, l2 = uccsd_t_lambda.kernel(ccsd, eris, ccsd.t1, ccsd.t2, verbose=0)[1:]
    dm1_mo = uccsd_t_rdm.make_rdm1(ccsd, ccsd.t1, ccsd.t2, l1, l2, eris=eris)
    # dm1_mo is (dm_a_mo, dm_b_mo)
    mo_a, mo_b = mf.mo_coeff
    dm_a = mo_a @ dm1_mo[0] @ mo_a.T
    dm_b = mo_b @ dm1_mo[1] @ mo_b.T
    dm_a = 0.5 * (dm_a + dm_a.T)
    dm_b = 0.5 * (dm_b + dm_b.T)
    E_total = mf.e_tot + ccsd.e_corr + e_t
    return mf, ccsd, (dm_a, dm_b), E_total


def compute_J(mol, dm_total):
    """J[rho] = (1/2) Tr(dm * vj). vj is the Coulomb matrix at dm."""
    vj, _ = scf.hf.get_jk(mol, dm_total)
    return 0.5 * np.einsum("ij,ji->", dm_total, vj)


def compute_Vext(mol, dm_total):
    """V_ext[rho] = Tr(dm * h_nuc)."""
    h_nuc = mol.intor("int1e_nuc")
    return np.einsum("ij,ji->", dm_total, h_nuc)


def _density_residual(inv):
    """Max |D_KS - D_target| element for sanity-checking inversion."""
    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    return max(np.max(np.abs(Da_ks - inv.Dt[0])),
               np.max(np.abs(Db_ks - inv.Dt[1])))


def invert_Ts_restricted(mol, dm_total, basis_str):
    """Invert closed-shell density (spin-summed) -> T_s."""
    inv = n2v.Inverter(engine="pyscf")
    inv.set_system(mol, basis_str, ref=1, pbs="cc-pvdz")
    Da = 0.5 * dm_total
    Db = Da.copy()
    inv.Dt = [Da, Db]
    mf = scf.RHF(mol).run(verbose=0)
    inv.ct = [mf.mo_coeff[:, :inv.nalpha], mf.mo_coeff[:, :inv.nbeta]]
    inv.invert("wuyang", guide_components="fermi_amaldi",
               opt_max_iter=300, gtol=3e-5, tol=1e-10, reg=1e-4)
    T_mat = inv.T
    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    T_s = np.einsum("ij,ji->", Da_ks + Db_ks, T_mat)
    return T_s, inv


def invert_Ts_unrestricted(mol, dm_a, dm_b, basis_str):
    """Invert spin-polarized density -> T_s (spin-summed)."""
    inv = n2v.Inverter(engine="pyscf")
    inv.set_system(mol, basis_str, ref=2, pbs="cc-pvdz")
    inv.Dt = [dm_a, dm_b]
    mf = scf.UHF(mol).run(verbose=0)
    inv.ct = [mf.mo_coeff[0][:, :inv.nalpha], mf.mo_coeff[1][:, :inv.nbeta]]
    inv.invert("wuyang", guide_components="fermi_amaldi",
               opt_max_iter=300, gtol=3e-5, tol=1e-10, reg=1e-4)
    T_mat = inv.T
    Da_ks = inv.Coca @ inv.Coca.T
    Db_ks = inv.Cocb @ inv.Cocb.T
    T_s = np.einsum("ij,ji->", Da_ks + Db_ks, T_mat)
    return T_s, inv


def hk_decompose_restricted(mol, basis_str):
    print(f"\n=== Restricted CCSD(T)/{basis_str} on {mol.atom} ===")
    mf, ccsd, dm_ao, E_total = run_ccsd_t_restricted(mol)
    print(f"  E_HF    = {mf.e_tot:.8f}")
    print(f"  E_corr  = {ccsd.e_corr:.8f}")
    print(f"  E_total = {E_total:.8f}")
    V_ext = compute_Vext(mol, dm_ao)
    J = compute_J(mol, dm_ao)
    print(f"  V_ext   = {V_ext:.8f}")
    print(f"  J       = {J:.8f}")
    T_s, inv = invert_Ts_restricted(mol, dm_ao, basis_str)
    dens_resid = _density_residual(inv)
    print(f"  T_s (n2v) = {T_s:.8f}  (density residual: {dens_resid:.2e})")
    E_xc = E_total - T_s - V_ext - J
    print(f"  E_xc    = {E_xc:.8f}")
    T_HF = np.einsum("ij,ji->", dm_ao, mol.intor("int1e_kin"))
    print(f"  T_HF(CCSD dm) = {T_HF:.8f}   (upper bound for T_s on CCSD density)")
    return {"E_total": E_total, "T_s": T_s, "V_ext": V_ext, "J": J, "E_xc": E_xc, "T_HF": T_HF,
            "density_residual": dens_resid}


def hk_decompose_unrestricted(mol, basis_str):
    print(f"\n=== Unrestricted CCSD(T)/{basis_str} on {mol.atom} (spin={mol.spin}) ===")
    mf, ccsd, (dm_a, dm_b), E_total = run_ccsd_t_unrestricted(mol)
    dm_total = dm_a + dm_b
    print(f"  E_HF    = {mf.e_tot:.8f}")
    print(f"  E_corr  = {ccsd.e_corr:.8f}")
    print(f"  E_total = {E_total:.8f}")
    V_ext = compute_Vext(mol, dm_total)
    J = compute_J(mol, dm_total)
    print(f"  V_ext   = {V_ext:.8f}")
    print(f"  J       = {J:.8f}")
    T_s, inv = invert_Ts_unrestricted(mol, dm_a, dm_b, basis_str)
    dens_resid = _density_residual(inv)
    print(f"  T_s (n2v) = {T_s:.8f}  (density residual: {dens_resid:.2e})")
    E_xc = E_total - T_s - V_ext - J
    print(f"  E_xc    = {E_xc:.8f}")
    T_HF = np.einsum("ij,ji->", dm_total, mol.intor("int1e_kin"))
    print(f"  T_HF(CCSD dm) = {T_HF:.8f}")
    return {"E_total": E_total, "T_s": T_s, "V_ext": V_ext, "J": J, "E_xc": E_xc, "T_HF": T_HF,
            "density_residual": dens_resid}


if __name__ == "__main__":
    basis = "aug-cc-pvdz"

    # --- H atom (1 electron, open-shell) ---
    mol_H = build_mol("H 0 0 0", spin=1, basis=basis)
    res_H = hk_decompose_unrestricted(mol_H, basis)
    print("\n  Expected for H atom:")
    print("    T_s(exact) = 0.5 Ha; E_xc + J = 0 (1e self-interaction cancellation)")
    print(f"    T_s error: {res_H['T_s'] - 0.5:+.5f} Ha")
    print(f"    |E_xc + J|: {abs(res_H['E_xc'] + res_H['J']):.2e} Ha (should be ~0)")

    # --- He atom (2 electrons, closed-shell) ---
    mol_He = build_mol("He 0 0 0", spin=0, basis=basis)
    res_He = hk_decompose_restricted(mol_He, basis)
    print("\n  Reference for He (HF-level):")
    print("    T_s ≈ 2.8617, E_xc ≈ -1.0683 Ha (HF / near-basis-limit literature)")
    print(f"    T_s deviation: {res_He['T_s'] - 2.8617:+.4f} Ha")
    print(f"    E_xc deviation: {res_He['E_xc'] - (-1.0683):+.4f} Ha")

    print("\n=== Phase 0 validator complete ===")
