"""
Verify the Hohenberg-Kohn identity:
    E_total = T_s + V_ext + J + E_xc_ref
for every .h5 file in data/v2_staging/.

By construction E_xc_ref is defined as the residual, so the identity holds to
machine precision. This test therefore serves to:
  (a) confirm all attrs are populated,
  (b) catch files where HK decomposition was never run,
  (c) report inversion density-match quality side-by-side.

Usage:
    python scripts/test_hk_identity.py
"""
from __future__ import annotations

import os
import sys

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGING_DIR = os.path.join(REPO_ROOT, "data")

HARTREE_TO_KCAL = 627.509474


def check_file(path: str) -> dict:
    name = os.path.basename(path).replace(".h5", "")
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
    for k in ("E_total", "T_s", "V_ext", "J", "E_xc_ref"):
        if k not in attrs:
            return {"name": name, "ok": False, "reason": f"missing {k}"}
    lhs = float(attrs["E_total"])
    rhs = float(attrs["T_s"] + attrs["V_ext"] + attrs["J"] + attrs["E_xc_ref"])
    resid = lhs - rhs
    gr = float(attrs.get("grid_density_residual", float("nan")))
    ok = abs(resid) < 1e-9  # identity is exact by construction
    return {
        "name": name, "ok": ok,
        "E_total": lhs, "identity_residual_Ha": resid,
        "grid_density_residual_e": gr,
        "multireference": bool(attrs.get("multireference", False)),
        "inversion_converged": bool(attrs.get("inversion_converged", False)),
    }


def main():
    paths = sorted(
        os.path.join(STAGING_DIR, f)
        for f in os.listdir(STAGING_DIR) if f.endswith(".h5"))
    print(f"{'Molecule':16s}  {'E_total':>13s}  {'id. resid':>11s}  "
          f"{'∫|Δρ| (e)':>11s}  flags")
    print("-" * 72)
    n_fail = n_warn = n_multiref = 0
    for p in paths:
        r = check_file(p)
        if not r["ok"]:
            n_fail += 1
            print(f"  {r['name']:14s}  FAIL: {r.get('reason', '')}")
            continue
        flags = []
        if r["multireference"]:
            flags.append("MR")
            n_multiref += 1
        if not r["inversion_converged"]:
            flags.append("inv_WARN")
            n_warn += 1
        if r["grid_density_residual_e"] > 0.1:
            flags.append(f"high_resid={r['grid_density_residual_e']:.2f}")
        print(f"  {r['name']:14s}  {r['E_total']:13.6f}  {r['identity_residual_Ha']:+.2e}  "
              f"{r['grid_density_residual_e']:11.3e}  {','.join(flags) if flags else ''}")

    print(f"\n{len(paths)} files checked. failures={n_fail}, inversion warnings={n_warn}, "
          f"multireference flagged={n_multiref}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
