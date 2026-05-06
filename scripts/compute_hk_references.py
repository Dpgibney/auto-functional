"""
Phase 3 driver: augment each v2_staging/*.h5 with HK decomposition attrs.

Reads dm_a, dm_b, E_total from each file. Rebuilds mol from molecules.py.
Runs HK decomposition (V_ext, J, T_s via n2v, E_xc_ref). Writes results back
into the HDF5 attrs. Produces scripts/hk_summary.json with per-molecule
convergence and residual data.

Usage:
    python scripts/compute_hk_references.py
    python scripts/compute_hk_references.py --molecules H2 He OH  # subset
    python scripts/compute_hk_references.py --pbs cc-pvtz --reg 1e-3  # tune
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from molecules import build_mol
from harness.hk_decomposition import decompose

STAGING_DIR = os.path.join(REPO_ROOT, "data")


def process_one(h5_path: str, *, pbs: str, reg: float, gtol: float,
                max_iter: int, force: bool) -> dict:
    name = os.path.basename(h5_path).replace(".h5", "")

    with h5py.File(h5_path, "r") as f:
        if "E_xc_ref" in f.attrs and not force:
            return {"molecule": name, "status": "skipped (already has E_xc_ref)",
                    "E_xc_ref": float(f.attrs["E_xc_ref"])}
        basis = str(f.attrs["basis"])
        E_total = float(f.attrs["E_total"])
        dm_a = f["dm_a"][:]
        dm_b = f["dm_b"][:]

    t0 = time.time()
    try:
        mol = build_mol(name, basis=basis)
        result = decompose(mol, dm_a, dm_b, E_total,
                           pbs=pbs, reg=reg, gtol=gtol, max_iter=max_iter)
        elapsed = time.time() - t0

        with h5py.File(h5_path, "a") as f:
            # Drop obsolete v1 key
            if "density_residual" in f.attrs:
                del f.attrs["density_residual"]
            for k in ("T_s", "V_ext", "J", "E_xc_ref",
                      "hk_residual", "dm_residual",
                      "grid_density_residual", "grid_density_max_diff",
                      "n_electrons_ks", "n_electrons_target",
                      "inversion_converged", "inversion_n_iter",
                      "inversion_message", "inversion_pbs",
                      "inversion_reg", "inversion_gtol", "inversion_guide"):
                if k in f.attrs:
                    del f.attrs[k]
                f.attrs[k] = result[k]
            f.attrs["hk_elapsed_seconds"] = elapsed

        conv = "ok" if result["inversion_converged"] else "WARN (best-found)"
        print(f"  {name:16s}: T_s={result['T_s']:10.4f}  E_xc={result['E_xc_ref']:9.4f}  "
              f"grid_resid={result['grid_density_residual']:.3e} e-  "
              f"n_iter={result['inversion_n_iter']:3d}  [{conv}]  ({elapsed:.1f}s)")
        return {"molecule": name, "status": conv, "elapsed": elapsed,
                **{k: result[k] for k in
                   ("T_s", "V_ext", "J", "E_xc_ref",
                    "dm_residual", "grid_density_residual", "grid_density_max_diff",
                    "hk_residual",
                    "inversion_converged", "inversion_n_iter")}}

    except Exception as e:
        elapsed = time.time() - t0
        print(f"  {name:16s}: FAILED ({elapsed:.1f}s): {e}")
        return {"molecule": name, "status": "failed", "error": str(e),
                "traceback": traceback.format_exc(), "elapsed": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    parser.add_argument("--molecules", nargs="+", default=None)
    parser.add_argument("--pbs", default="aug-cc-pvdz")
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--gtol", type=float, default=3e-5)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.molecules:
        paths = [os.path.join(args.staging_dir, f"{m}.h5") for m in args.molecules]
    else:
        paths = sorted(
            os.path.join(args.staging_dir, f)
            for f in os.listdir(args.staging_dir) if f.endswith(".h5"))

    print(f"Phase 3 HK decomposition on {len(paths)} file(s)")
    print(f"  pbs={args.pbs}, reg={args.reg}, gtol={args.gtol}, max_iter={args.max_iter}")
    print()

    results = []
    for p in paths:
        results.append(process_one(p, pbs=args.pbs, reg=args.reg, gtol=args.gtol,
                                   max_iter=args.max_iter, force=args.force))

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_warn = sum(1 for r in results if r["status"].startswith("WARN"))
    n_fail = sum(1 for r in results if r["status"] == "failed")
    n_skip = sum(1 for r in results if r["status"].startswith("skipped"))

    summary = {
        "n_total": len(results),
        "n_ok": n_ok, "n_warn": n_warn, "n_failed": n_fail, "n_skipped": n_skip,
        "settings": {"pbs": args.pbs, "reg": args.reg, "gtol": args.gtol,
                     "max_iter": args.max_iter},
        "per_molecule": results,
    }
    summary_path = os.path.join(args.staging_dir, "hk_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nSummary: {n_ok} ok, {n_warn} warn, {n_fail} failed, {n_skip} skipped")
    print(f"Details: {summary_path}")


if __name__ == "__main__":
    main()
