"""
Apply the patches needed to run n2v with PySCF-only (no psi4) on Python 3.12.

n2v upstream hard-imports psi4 in a few modules even when the PySCF engine
is selected, and its pbs Mole rebuild drops spin/charge. This script patches
the installed n2v package in-place, idempotently.

Run after each `pip install -U n2v` (or after editable reinstalls).

Usage:
    python scripts/patch_n2v.py
"""
from __future__ import annotations

import os
import re
import sys
import importlib.util


def find_n2v_root() -> str:
    spec = importlib.util.find_spec("n2v")
    if spec is None or spec.submodule_search_locations is None:
        print("ERROR: n2v not importable. pip install n2v first.", file=sys.stderr)
        sys.exit(1)
    return list(spec.submodule_search_locations)[0]


def patch_file(path: str, old: str, new: str, label: str) -> bool:
    """Apply a single-replacement patch if needed. Returns True if changed."""
    with open(path, "r") as f:
        text = f.read()
    if new in text:
        print(f"  [skip] {label}: already patched")
        return False
    if old not in text:
        print(f"  [warn] {label}: expected pattern missing — source changed upstream?")
        return False
    text = text.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(text)
    print(f"  [ok]   {label}")
    return True


def main():
    root = find_n2v_root()
    print(f"n2v installed at: {root}")

    # 1. inverter.py — guard psi4-dependent method imports
    inv = os.path.join(root, "inverter.py")
    patch_file(
        inv,
        "from .methods.zmp import ZMP\n"
        "from .methods.wuyang import WuYang\n"
        "from .methods.pdeco import PDECO\n"
        "from .methods.oucarter import OC\n"
        "from .methods.mrks import MRKS\n"
        "from .methods.direct import Direct",
        "from .methods.wuyang import WuYang\n"
        "from .methods.direct import Direct\n\n"
        "try:\n    from .methods.zmp import ZMP\nexcept ImportError:\n    class ZMP: pass\n\n"
        "try:\n    from .methods.pdeco import PDECO\nexcept ImportError:\n    class PDECO: pass\n\n"
        "try:\n    from .methods.oucarter import OC\nexcept ImportError:\n    class OC: pass\n\n"
        "try:\n    from .methods.mrks import MRKS\nexcept ImportError:\n    class MRKS: pass\n",
        "inverter.py: gate psi4-only methods",
    )

    # 2. zmp.py — lazy psi4 import + default opt_tol
    zmp = os.path.join(root, "methods", "zmp.py")
    patch_file(
        zmp,
        "import psi4\npsi4.core.be_quiet()\nimport numpy as np",
        "try:\n    import psi4\n    psi4.core.be_quiet()\n    _HAS_PSI4 = True\n"
        "except ImportError:\n    psi4 = None\n    _HAS_PSI4 = False\nimport numpy as np",
        "zmp.py: lazy psi4 import",
    )
    # zmp default opt_tol at class-def time
    patch_file(
        zmp,
        "    def zmp(self, \n"
        "            opt_max_iter=100, \n"
        "            opt_tol= psi4.core.get_option(\"SCF\", \"D_CONVERGENCE\"), \n"
        "            lambda_list=[70],\n"
        "            zmp_mixing = 1,\n"
        "            print_scf = False, \n"
        "            ):",
        "    def zmp(self,\n"
        "            opt_max_iter=100,\n"
        "            opt_tol=None,\n"
        "            lambda_list=[70],\n"
        "            zmp_mixing = 1,\n"
        "            print_scf = False,\n"
        "            ):\n"
        "        if opt_tol is None:\n"
        "            if not _HAS_PSI4:\n"
        "                raise RuntimeError(\"ZMP requires psi4; not installed.\")\n"
        "            opt_tol = psi4.core.get_option(\"SCF\", \"D_CONVERGENCE\")",
        "zmp.py: runtime psi4 check on default",
    )

    # 3. grid/basis_set_artifact_correction.py — lazy psi4
    bsac = os.path.join(root, "grid", "basis_set_artifact_correction.py")
    patch_file(
        bsac,
        "import numpy as np\nfrom warnings import warn\nimport psi4",
        "import numpy as np\nfrom warnings import warn\n"
        "try:\n    import psi4\nexcept ImportError:\n    psi4 = None",
        "basis_set_artifact_correction.py: lazy psi4",
    )

    # 4. engines/pyscf.py — pbs Mole must inherit spin/charge
    pyscf_eng = os.path.join(root, "engines", "pyscf.py")
    patch_file(
        pyscf_eng,
        "            if pbs != 'same': # Builds additional mole for secondary basis set\n"
        "                self.pbs = gto.Mole()\n"
        "                self.pbs.atom = self.mol.atom\n"
        "                self.pbs.basis = self.pbs_str\n"
        "                self.pbs.build()\n"
        "            else: \n"
        "                self.pbs = None",
        "            if pbs != 'same': # Builds additional mole for secondary basis set\n"
        "                self.pbs = gto.Mole()\n"
        "                self.pbs.atom = self.mol.atom\n"
        "                self.pbs.basis = self.pbs_str\n"
        "                self.pbs.spin = self.mol.spin\n"
        "                self.pbs.charge = self.mol.charge\n"
        "                self.pbs.build()\n"
        "            else:\n"
        "                self.pbs = None",
        "engines/pyscf.py: inherit spin+charge for pbs Mole",
    )

    print("\nDone. Verify with: python -W ignore -c 'import n2v; print(n2v.Inverter)'")


if __name__ == "__main__":
    main()
