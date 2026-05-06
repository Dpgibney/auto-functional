"""
Reference data generation (schema v2: CCSD(T) + spin-polarized).

For each molecule in the training/holdout set:
  1. Run CCSD(T) to get relaxed spin-resolved density matrices (dm_a, dm_b)
     and total energy.
  2. Build the DFT integration grid (level 5 by default).
  3. Evaluate spin-polarized density-dependent quantities on the grid:
     rho_a, rho_b, sigma_{aa,ab,bb}, tau_a, tau_b, plus derived
     rho, zeta, s, alpha.
  4. Compute the LDA (Slater + VWN) XC energy per particle on the grid in
     spin-polarized mode.
  5. Save to data/v2_staging/<name>.h5 with schema_version = 2.

T_s, V_ext, J, and E_xc_ref (HK decomposition) are filled in by Phase 3.

Usage:
    python generate_reference.py --basis aug-cc-pvtz --grid-level 5
    python generate_reference.py --molecules H2 He --force
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import h5py
import numpy as np
from pyscf import dft
from pyscf.dft import numint

from molecules import MOLECULES, TRAINING_SET, HOLDOUT_SET, build_mol
from harness.ccsd_t_reference import run_ccsd_t_reference

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO_ROOT, "data")
SCHEMA_VERSION = 2


def compute_grid_quantities(mol, dm_a, dm_b, grids):
    """
    Spin-polarized grid evaluation.

    Returns a dict of np.float64 arrays of shape (ngrids,) unless stated.
      rho_a, rho_b           : spin densities
      sigma_aa, sigma_ab, sigma_bb : gradient overlaps
      tau_a, tau_b           : kinetic energy densities per spin
      rho, zeta              : total density, spin polarization
      s, alpha               : meta-GGA indicators (from total rho, total tau)
      weights                : integration weights
      eps_xc_lda             : LDA(Slater+VWN) per-particle energy, spin-polarized
    """
    ni = numint.NumInt()
    ngrids = grids.coords.shape[0]

    # eval_rho with xctype='MGGA', with_lapl=False -> shape (5, N): [rho, dx, dy, dz, tau]
    rho_a_buf = np.zeros((5, ngrids))
    rho_b_buf = np.zeros((5, ngrids))

    i0 = 0
    for ao, mask, weight, coords in ni.block_loop(mol, grids, mol.nao, deriv=1):
        rb_a = numint.eval_rho(mol, ao, dm_a, xctype="MGGA", with_lapl=False)
        rb_b = numint.eval_rho(mol, ao, dm_b, xctype="MGGA", with_lapl=False)
        n = rb_a.shape[1]
        rho_a_buf[:, i0:i0 + n] = rb_a
        rho_b_buf[:, i0:i0 + n] = rb_b
        i0 += n

    rho_a = rho_a_buf[0]
    rho_b = rho_b_buf[0]
    drho_a = rho_a_buf[1:4]
    drho_b = rho_b_buf[1:4]
    tau_a = rho_a_buf[4]
    tau_b = rho_b_buf[4]

    sigma_aa = np.sum(drho_a * drho_a, axis=0)
    sigma_bb = np.sum(drho_b * drho_b, axis=0)
    sigma_ab = np.sum(drho_a * drho_b, axis=0)

    rho = rho_a + rho_b
    rho_safe = np.maximum(rho, 1e-20)
    zeta = np.clip((rho_a - rho_b) / rho_safe, -1.0, 1.0)

    # Total-density meta-GGA indicators
    tau_total = tau_a + tau_b
    sigma_total = sigma_aa + 2.0 * sigma_ab + sigma_bb  # |nabla rho|^2
    kF = (3.0 * np.pi ** 2 * rho_safe) ** (1.0 / 3.0)
    s = np.sqrt(np.maximum(sigma_total, 0.0)) / (2.0 * kF * rho_safe)

    tau_W = sigma_total / (8.0 * rho_safe)
    tau_UEG = (3.0 / 10.0) * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * rho_safe ** (5.0 / 3.0)
    alpha = np.maximum((tau_total - tau_W) / np.maximum(tau_UEG, 1e-20), 0.0)

    # Spin-polarized LDA (Slater + VWN)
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


def generate_molecule_data(name: str, basis: str, grid_level: int,
                           out_dir: str, force: bool = False) -> dict:
    """Produce data/v2_staging/<name>.h5 for one molecule. Returns status dict."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.h5")
    status = {"molecule": name, "path": out_path}

    if os.path.exists(out_path) and not force:
        status["status"] = "skipped"
        return status

    t0 = time.time()
    print(f"  {name}: CCSD(T)/{basis} ...", end=" ", flush=True)

    try:
        mol = build_mol(name, basis=basis)
        cc_out = run_ccsd_t_reference(mol)

        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.build()

        grid_data = compute_grid_quantities(mol, cc_out["dm_a"], cc_out["dm_b"], grids)

        elapsed = time.time() - t0
        print(f"done ({elapsed:.1f}s, T1={cc_out['T1_diagnostic']:.4f}"
              + (", MULTIREF" if cc_out["multireference"] else "") + ")")

        with h5py.File(out_path, "w") as f:
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["molecule"] = name
            f.attrs["basis"] = basis
            f.attrs["grid_level"] = grid_level
            f.attrs["method"] = cc_out["method"]
            f.attrs["E_total"] = cc_out["E_total"]
            f.attrs["E_hf"] = cc_out["E_hf"]
            f.attrs["E_corr"] = cc_out["E_corr"]
            f.attrs["E_t"] = cc_out["E_t"]
            f.attrs["T1_diagnostic"] = cc_out["T1_diagnostic"]
            f.attrs["ccsd_converged"] = cc_out["ccsd_converged"]
            f.attrs["multireference"] = cc_out["multireference"]
            f.attrs["elapsed_seconds"] = elapsed
            # Density matrices (needed for Phase 3 HK decomposition)
            f.create_dataset("dm_a", data=cc_out["dm_a"].astype(np.float64),
                             compression="gzip")
            f.create_dataset("dm_b", data=cc_out["dm_b"].astype(np.float64),
                             compression="gzip")
            # Grid quantities
            for key, arr in grid_data.items():
                f.create_dataset(key, data=arr.astype(np.float64), compression="gzip")

        status.update({
            "status": "ok",
            "elapsed": elapsed,
            "T1": cc_out["T1_diagnostic"],
            "multireference": cc_out["multireference"],
            "E_total": cc_out["E_total"],
        })
        return status

    except Exception as e:
        elapsed = time.time() - t0
        print(f"FAILED ({elapsed:.1f}s): {e}")
        status.update({
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "elapsed": elapsed,
        })
        return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basis", default="aug-cc-pvdz")
    parser.add_argument("--grid-level", type=int, default=5)
    parser.add_argument("--force", action="store_true",
                        help="Recompute even if file exists")
    parser.add_argument("--out-dir", default=DATA_DIR,
                        help="Output directory (default: data/)")
    parser.add_argument("--molecules", nargs="+", default=None,
                        help="Subset of molecule names; default = all")
    args = parser.parse_args()

    if args.molecules:
        names = args.molecules
    else:
        names = sorted(TRAINING_SET | HOLDOUT_SET)

    print(f"Generating v2 reference data for {len(names)} molecules")
    print(f"  basis={args.basis}, grid_level={args.grid_level}, out={args.out_dir}")
    print()

    results = []
    for name in names:
        results.append(generate_molecule_data(
            name, args.basis, args.grid_level, args.out_dir, force=args.force))

    summary = {
        "schema_version": SCHEMA_VERSION,
        "basis": args.basis,
        "grid_level": args.grid_level,
        "n_molecules": len(names),
        "n_ok": sum(1 for r in results if r.get("status") == "ok"),
        "n_skipped": sum(1 for r in results if r.get("status") == "skipped"),
        "n_failed": sum(1 for r in results if r.get("status") == "failed"),
        "multireference": [r["molecule"] for r in results
                           if r.get("multireference")],
        "failures": [{"molecule": r["molecule"], "error": r.get("error")}
                     for r in results if r.get("status") == "failed"],
    }
    summary_path = os.path.join(args.out_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary: {summary['n_ok']} ok, {summary['n_skipped']} skipped, "
          f"{summary['n_failed']} failed")
    if summary["multireference"]:
        print(f"Multireference flagged (T1 >= 0.05): {summary['multireference']}")
    if summary["failures"]:
        print("Failures:")
        for f in summary["failures"]:
            print(f"  {f['molecule']}: {f['error']}")
    print(f"\nDetails: {summary_path}")


if __name__ == "__main__":
    main()
