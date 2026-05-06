"""
Switch from natural-orbital τ (from CCSD relaxed 1-RDM) to KS τ (from
n2v-inverted KS orbitals), and re-express all grid quantities self-consistently
in the KS representation.

For each .h5 file in data/:
  1. Rebuild mol and run n2v Wu-Yang inversion (same settings as Phase 3).
  2. Build the idempotent KS density matrices D_KS^σ = C_occ^σ · (C_occ^σ)^T.
  3. Evaluate grid quantities from D_KS: rho_a, rho_b, sigma_{aa,ab,bb},
     tau_a, tau_b. Derive rho, zeta, s, alpha.
  4. Evaluate spin-polarized LDA eps_xc on the KS density.
  5. Recompute V_ext[KS] and J[KS] from D_KS (small change from CCSD values).
  6. Recompute E_xc_ref = E_total − T_s − V_ext − J (HK identity preserved).
  7. Store dm_a_ks, dm_b_ks. Overwrite the grid datasets. Update attrs.

The CCSD 1-RDM (dm_a, dm_b) is preserved for provenance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import h5py
import numpy as np
from pyscf import dft, scf
from pyscf.dft import numint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from molecules import build_mol
from harness.hk_decomposition import invert_Ts, compute_V_ext, compute_J

DATA_DIR = os.path.join(REPO_ROOT, "data")


def grid_quantities_from_ks(mol, dm_a_ks, dm_b_ks, grids):
    """Spin-polarized grid quantities from the idempotent KS DMs."""
    ni = numint.NumInt()
    ngrids = grids.coords.shape[0]
    rho_a_buf = np.zeros((5, ngrids))
    rho_b_buf = np.zeros((5, ngrids))

    i0 = 0
    for ao, mask, weight, coords in ni.block_loop(mol, grids, mol.nao, deriv=1):
        rb_a = numint.eval_rho(mol, ao, dm_a_ks, xctype="MGGA", with_lapl=False)
        rb_b = numint.eval_rho(mol, ao, dm_b_ks, xctype="MGGA", with_lapl=False)
        n = rb_a.shape[1]
        rho_a_buf[:, i0:i0 + n] = rb_a
        rho_b_buf[:, i0:i0 + n] = rb_b
        i0 += n

    rho_a = rho_a_buf[0]
    rho_b = rho_b_buf[0]
    drho_a = rho_a_buf[1:4]
    drho_b = rho_b_buf[1:4]
    tau_a = rho_a_buf[4]   # KS τ: ½ Σᵢ |∇φᵢ|² (correct for idempotent DM)
    tau_b = rho_b_buf[4]

    sigma_aa = np.sum(drho_a * drho_a, axis=0)
    sigma_bb = np.sum(drho_b * drho_b, axis=0)
    sigma_ab = np.sum(drho_a * drho_b, axis=0)

    rho = rho_a + rho_b
    rho_safe = np.maximum(rho, 1e-20)
    zeta = np.clip((rho_a - rho_b) / rho_safe, -1.0, 1.0)

    tau_total = tau_a + tau_b
    sigma_total = sigma_aa + 2.0 * sigma_ab + sigma_bb
    kF = (3.0 * np.pi ** 2 * rho_safe) ** (1.0 / 3.0)
    s = np.sqrt(np.maximum(sigma_total, 0.0)) / (2.0 * kF * rho_safe)

    tau_W = sigma_total / (8.0 * rho_safe)
    tau_UEG = (3.0 / 10.0) * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * rho_safe ** (5.0 / 3.0)
    alpha = np.maximum((tau_total - tau_W) / np.maximum(tau_UEG, 1e-20), 0.0)

    rho_tuple = (rho_a, rho_b)
    eps_xc_lda, _, _, _ = ni.eval_xc("LDA,VWN", rho_tuple, spin=1, deriv=0)

    return {
        "rho_a": rho_a, "rho_b": rho_b,
        "sigma_aa": sigma_aa, "sigma_ab": sigma_ab, "sigma_bb": sigma_bb,
        "tau_a": tau_a, "tau_b": tau_b,
        "rho": rho, "zeta": zeta,
        "s": s, "alpha": alpha,
        "weights": grids.weights,
        "eps_xc_lda": np.asarray(eps_xc_lda),
    }


def process_one(h5_path: str) -> dict:
    name = os.path.basename(h5_path).replace(".h5", "")
    t0 = time.time()

    with h5py.File(h5_path, "r") as f:
        basis = str(f.attrs["basis"])
        grid_level = int(f.attrs["grid_level"])
        E_total = float(f.attrs["E_total"])
        dm_a_ccsd = f["dm_a"][:]
        dm_b_ccsd = f["dm_b"][:]
        pbs = str(f.attrs.get("inversion_pbs", "aug-cc-pvdz"))
        reg = float(f.attrs.get("inversion_reg", 1e-4))
        gtol = float(f.attrs.get("inversion_gtol", 3e-5))

    try:
        mol = build_mol(name, basis=basis)

        # 1. Re-invert with retry-enabled invert_Ts (tries multiple optimizers
        #    and picks the best-grid-residual minimum).
        from harness.hk_decomposition import invert_Ts
        inv_result = invert_Ts(mol, dm_a_ccsd, dm_b_ccsd, basis,
                                pbs=pbs, reg=reg, gtol=gtol, max_iter=300)
        T_s = inv_result["T_s"]
        converged = inv_result["converged"]
        inv = inv_result["inverter"]
        if inv is None:
            raise RuntimeError("all inversion attempts crashed")

        # 2. Build idempotent KS DMs from the best Inverter
        dm_a_ks = inv.Coca @ inv.Coca.T
        dm_b_ks = inv.Cocb @ inv.Cocb.T

        # 3. Grid quantities from KS DM
        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.build()
        grid_data = grid_quantities_from_ks(mol, dm_a_ks, dm_b_ks, grids)

        # 4. KS-consistent V_ext, J
        dm_total_ks = dm_a_ks + dm_b_ks
        V_ext_ks = compute_V_ext(mol, dm_total_ks)
        J_ks = compute_J(mol, dm_total_ks)
        E_xc_ref_ks = float(E_total - T_s - V_ext_ks - J_ks)

        # Diagnostic: ∫|ρ_KS − ρ_CCSD|dr — compute ρ_CCSD fresh from the
        # stored CCSD DMs on the same grid (NOT from the stored rho, which
        # may already have been overwritten in a prior KS-switch pass).
        ni = numint.NumInt()
        rho_ccsd_grid = ni.get_rho(mol, dm_a_ccsd + dm_b_ccsd, grids)
        rho_ks = grid_data["rho"]
        ks_vs_ccsd_rho_resid = float(np.sum(np.abs(rho_ks - rho_ccsd_grid) * grids.weights))

        elapsed = time.time() - t0

        # 5. Overwrite HDF5
        with h5py.File(h5_path, "a") as f:
            # Overwrite grid datasets
            for k, arr in grid_data.items():
                if k in f:
                    del f[k]
                f.create_dataset(k, data=arr.astype(np.float64), compression="gzip")
            # Add KS DM datasets
            for k, arr in (("dm_a_ks", dm_a_ks), ("dm_b_ks", dm_b_ks)):
                if k in f:
                    del f[k]
                f.create_dataset(k, data=arr.astype(np.float64), compression="gzip")
            # Update HK attrs
            f.attrs["T_s"] = T_s
            f.attrs["V_ext"] = V_ext_ks
            f.attrs["J"] = J_ks
            f.attrs["E_xc_ref"] = E_xc_ref_ks
            f.attrs["hk_residual"] = float(E_total - (T_s + V_ext_ks + J_ks + E_xc_ref_ks))
            f.attrs["inversion_converged"] = bool(converged)
            f.attrs["ks_vs_ccsd_rho_residual"] = ks_vs_ccsd_rho_resid
            f.attrs["tau_representation"] = "KS"   # tag; was implicitly "natural_orbital"
            f.attrs["ks_tau_elapsed_seconds"] = elapsed

        print(f"  {name:16s}: T_s={T_s:10.4f}  E_xc={E_xc_ref_ks:9.4f}  "
              f"|ρ_KS-ρ_CCSD|={ks_vs_ccsd_rho_resid:.3e} e  "
              f"[{'ok' if converged else 'WARN'}]  ({elapsed:.1f}s)")
        return {"molecule": name, "status": "ok" if converged else "warn",
                "T_s": T_s, "V_ext": V_ext_ks, "J": J_ks,
                "E_xc_ref": E_xc_ref_ks,
                "ks_vs_ccsd_rho_residual": ks_vs_ccsd_rho_resid,
                "elapsed": elapsed}

    except Exception as e:
        elapsed = time.time() - t0
        print(f"  {name:16s}: FAILED ({elapsed:.1f}s): {e}")
        return {"molecule": name, "status": "failed",
                "error": str(e), "traceback": traceback.format_exc(),
                "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecules", nargs="+", default=None)
    args = parser.parse_args()

    if args.molecules:
        paths = [os.path.join(DATA_DIR, f"{m}.h5") for m in args.molecules]
    else:
        paths = sorted(
            os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR)
            if f.endswith(".h5"))

    print(f"Switching to KS τ on {len(paths)} file(s)\n")
    results = [process_one(p) for p in paths]

    out = os.path.join(DATA_DIR, "ks_tau_switch_summary.json")
    with open(out, "w") as f:
        json.dump({"per_molecule": results}, f, indent=2, default=float)
    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_warn = sum(1 for r in results if r["status"] == "warn")
    n_fail = sum(1 for r in results if r["status"] == "failed")
    print(f"\nSummary: {n_ok} ok, {n_warn} warn, {n_fail} failed")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
