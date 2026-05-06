"""
Curated 30-molecule set covering distinct chemical environments.
Each molecule is defined as an (atom_list, geometry) tuple suitable for PySCF.
"""

from pyscf import gto

# Molecular geometries in Angstrom
# Format: atom string for pyscf mol.atom
MOLECULES = {
    # --- Diatomics / small covalent ---
    "H2": {
        "atom": "H 0 0 0; H 0 0 0.741",
        "spin": 0, "charge": 0,
    },
    "N2": {
        "atom": "N 0 0 0; N 0 0 1.098",
        "spin": 0, "charge": 0,
    },
    "CO": {
        "atom": "C 0 0 0; O 0 0 1.128",
        "spin": 0, "charge": 0,
    },
    "HF": {
        "atom": "H 0 0 0; F 0 0 0.917",
        "spin": 0, "charge": 0,
    },
    "LiH": {
        "atom": "Li 0 0 0; H 0 0 1.595",
        "spin": 0, "charge": 0,
    },

    # --- Organic thermochemistry ---
    "CH4": {
        "atom": "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
        "spin": 0, "charge": 0,
    },
    "C2H4": {
        "atom": "C 0 0 0.667; C 0 0 -0.667; H 0.923 0 1.240; H -0.923 0 1.240; H 0.923 0 -1.240; H -0.923 0 -1.240",
        "spin": 0, "charge": 0,
    },
    "C2H2": {
        "atom": "C 0 0 0.605; C 0 0 -0.605; H 0 0 1.666; H 0 0 -1.666",
        "spin": 0, "charge": 0,
    },
    "CH3OH": {
        "atom": "C 0 0 0; O 0 0 1.430; H 1.028 0 -0.400; H -0.514 0.890 -0.400; H -0.514 -0.890 -0.400; H 0 0.945 1.760",
        "spin": 0, "charge": 0,
    },
    "NH3": {
        "atom": "N 0 0 0.116; H 0 0.939 -0.271; H 0.813 -0.470 -0.271; H -0.813 -0.470 -0.271",
        "spin": 0, "charge": 0,
    },
    "H2O": {
        "atom": "O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468",
        "spin": 0, "charge": 0,
    },

    # --- Reaction barriers (transition-state-like geometries) ---
    "H3_ts": {  # H + H2 → H2 + H linear TS
        "atom": "H 0 0 0; H 0 0 0.930; H 0 0 1.860",
        "spin": 1, "charge": 0,
    },
    "H2O2": {
        "atom": "O 0 0.734 -0.054; O 0 -0.734 -0.054; H 0.793 0.919 0.431; H -0.793 -0.919 0.431",
        "spin": 0, "charge": 0,
    },
    "HCN": {
        "atom": "H 0 0 0; C 0 0 1.065; N 0 0 2.277",
        "spin": 0, "charge": 0,
    },
    "HOF": {
        "atom": "H 0 0.945 0.396; O 0 0 -0.053; F 0 -0.879 0.396",
        "spin": 0, "charge": 0,
    },

    # --- Noncovalent complexes ---
    "water_dimer": {
        "atom": "O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586; O 0 0 2.912; H 0 0.757 3.498; H 0 -0.757 3.498",
        "spin": 0, "charge": 0,
    },
    "HF_dimer": {
        "atom": "F 0 0 0; H 0 0 0.917; F 0 0 2.730; H 0 0 1.817",
        "spin": 0, "charge": 0,
    },
    "Ne2": {
        "atom": "Ne 0 0 0; Ne 0 0 3.091",
        "spin": 0, "charge": 0,
    },
    "Ar2": {
        "atom": "Ar 0 0 0; Ar 0 0 3.762",
        "spin": 0, "charge": 0,
    },

    # --- Radical / open-shell ---
    "OH": {
        "atom": "O 0 0 0; H 0 0 0.970",
        "spin": 1, "charge": 0,
    },
    "CH3": {
        "atom": "C 0 0 0; H 1.079 0 0; H -0.540 0.935 0; H -0.540 -0.935 0",
        "spin": 1, "charge": 0,
    },
    "O2": {
        "atom": "O 0 0 0; O 0 0 1.208",
        "spin": 2, "charge": 0,
    },
    "NO": {
        "atom": "N 0 0 0; O 0 0 1.151",
        "spin": 1, "charge": 0,
    },

    # --- Stretched bonds ---
    "H2_stretched": {
        "atom": "H 0 0 0; H 0 0 1.482",  # 2x equilibrium
        "spin": 0, "charge": 0,
    },
    "N2_stretched": {
        "atom": "N 0 0 0; N 0 0 2.196",  # 2x equilibrium
        "spin": 0, "charge": 0,
    },
    "CO_stretched": {
        "atom": "C 0 0 0; O 0 0 2.256",  # 2x equilibrium
        "spin": 0, "charge": 0,
    },

    # --- Atoms ---
    "H_atom": {
        "atom": "H 0 0 0",
        "spin": 1, "charge": 0,
    },
    "C_atom": {
        "atom": "C 0 0 0",
        "spin": 2, "charge": 0,
    },
    "N_atom": {
        "atom": "N 0 0 0",
        "spin": 3, "charge": 0,
    },
    "O_atom": {
        "atom": "O 0 0 0",
        "spin": 2, "charge": 0,
    },
}

# Held-out set (5 molecules not used in training, for overfitting monitoring)
HOLDOUT_SET = {"H2O2", "HF_dimer", "Ne2", "N2_stretched", "C_atom"}

# Training set (all molecules not in holdout)
TRAINING_SET = {name for name in MOLECULES if name not in HOLDOUT_SET}


def build_mol(name: str, basis: str = "aug-cc-pVDZ") -> gto.Mole:
    """Build a PySCF Mole object for the given molecule name."""
    spec = MOLECULES[name]
    mol = gto.Mole()
    mol.atom = spec["atom"]
    mol.spin = spec["spin"]
    mol.charge = spec["charge"]
    mol.basis = basis
    mol.verbose = 0
    mol.build()
    return mol
