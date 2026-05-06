"""
Compute frozen-density MAEs of common XC functionals against E_xc_ref
(the HK-decomposed CCSD(T) reference). Writes data/v2_staging/baselines.json.

For each molecule and each functional in {LDA (Slater+VWN), PBE, SCAN, B3LYP}:
  E_xc[func] = integrate eps_xc[rho_a, rho_b] on the reference grid
  error = E_xc[func] - E_xc_ref
  MAE over training set is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import h5py
import numpy as np
from pyscf import dft
from pyscf.dft import numint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from molecules import TRAINING_SET, build_mol

STAGING_DIR = os.path.join(REPO_ROOT, "data")
HARTREE_TO_KCAL = 627.509474


FUNCTIONALS = [
    ("lda",   "LDA,VWN"),
    ("pbe",   "PBE"),
    ("scan",  "SCAN"),
    # NOTE: hybrids (B3LYP etc.) need HF exchange added separately; not included
    # here. The semi-local-only comparison is consistent across the three above.
]


def eval_xc_energy(mol, dm_a, dm_b, xc_code: str, grid_level: int = 5) -> float:
    """Spin-polarized XC energy of functional xc_code on the frozen (dm_a, dm_b)."""
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    ni = numint.NumInt()
    # nr_uks returns (nelec, Exc, Vxc); we want Exc
    nelec, exc, vxc = ni.nr_uks(mol, grids, xc_code, np.array([dm_a, dm_b]))
    return float(np.asarray(exc).flat[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    parser.add_argument("--set", default="training",
                        choices=["training", "all"],
                        help="Which molecule set to use for MAE")
    args = parser.parse_args()

    if args.set == "training":
        names = sorted(TRAINING_SET)
    else:
        names = sorted(
            f.replace(".h5", "") for f in os.listdir(args.staging_dir)
            if f.endswith(".h5"))

    print(f"Computing baselines for {len(names)} molecules ({args.set} set)")
    errors = {key: [] for key, _ in FUNCTIONALS}
    per_mol = {}

    for name in names:
        h5 = os.path.join(args.staging_dir, f"{name}.h5")
        if not os.path.exists(h5):
            continue
        with h5py.File(h5, "r") as f:
            basis = str(f.attrs["basis"])
            grid_level = int(f.attrs["grid_level"])
            E_ref = float(f.attrs["E_xc_ref"])
            # Use KS DM for functional evaluation so meta-GGA τ matches the
            # HK-decomposition reference (KS τ). LDA/PBE are τ-free so the
            # difference is just the O(inversion-residual) shift in ρ.
            if "dm_a_ks" in f and "dm_b_ks" in f:
                dm_a = f["dm_a_ks"][:]
                dm_b = f["dm_b_ks"][:]
            else:
                dm_a = f["dm_a"][:]
                dm_b = f["dm_b"][:]
            multiref = bool(f.attrs.get("multireference", False))

        mol = build_mol(name, basis=basis)
        row = {"E_xc_ref": E_ref, "multireference": multiref}
        flags = []
        for key, xc in FUNCTIONALS:
            try:
                E = eval_xc_energy(mol, dm_a, dm_b, xc, grid_level=grid_level)
                err = (E - E_ref) * HARTREE_TO_KCAL
                row[f"E_xc_{key}"] = E
                row[f"err_{key}_kcal"] = err
                if not multiref:  # MAE over training set excludes MR molecules
                    errors[key].append(abs(err))
            except Exception as e:
                row[f"err_{key}_kcal"] = None
                flags.append(f"{key} failed: {str(e)[:60]}")
        per_mol[name] = row
        flagstr = f"  [MR]" if multiref else ""
        print(f"  {name:16s}{flagstr}  "
              + "  ".join(f"{k}: {row.get(f'err_{k}_kcal') or float('nan'):+8.2f}"
                          for k, _ in FUNCTIONALS))

    mae_dict = {k: float(np.mean(v)) if v else float("nan") for k, v in errors.items()}
    max_dict = {k: float(np.max(v)) if v else float("nan") for k, v in errors.items()}

    baselines = {
        "n_training": len(names),
        "n_used_for_mae": len(errors["lda"]),
        "basis": basis,
        "grid_level": grid_level,
        "reference_method": "CCSD(T) + HK decomposition",
        "mae_kcal": mae_dict,
        "max_kcal": max_dict,
        # Flat keys for agent/harness consumers expecting the old schema
        "lda_frozen_mae_kcal":  mae_dict.get("lda",  float("nan")),
        "pbe_frozen_mae_kcal":  mae_dict.get("pbe",  float("nan")),
        "scan_frozen_mae_kcal": mae_dict.get("scan", float("nan")),
        "per_molecule": per_mol,
    }

    out = os.path.join(args.staging_dir, "baselines.json")
    with open(out, "w") as f:
        json.dump(baselines, f, indent=2)

    print("\n== MAE (training set, multiref excluded) ==")
    for k, _ in FUNCTIONALS:
        print(f"  {k.upper():6s}  MAE = {baselines['mae_kcal'][k]:7.3f} kcal/mol  "
              f"(max = {baselines['max_kcal'][k]:7.3f})")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
