# SPDX-License-Identifier: MIT
"""Index small reference libraries by neutral mass and identify equivalent structures."""

from bisect import bisect_left, bisect_right
from functools import lru_cache
import math
import re
from statistics import median

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
           '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
PROTON = 1.007276
ADDUCT_SHIFT = dict(zip(ADDUCTS, [PROTON, 18.033823, PROTON - 18.010565, PROTON - 36.021129, 22.989218, 38.963158,
                                  -PROTON, -PROTON - 18.010565, 44.998201, 34.969402]))

ELEMENT_MASS = dict(H=1.00782503207, C=12.0, N=14.0030740048, O=15.99491461956, P=30.97376163, S=31.972071,
                    F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473, Na=22.9897692809, K=38.96370668,
                    Li=7.01600455, Ca=39.96259098, Mg=23.9850417, Fe=55.9349375)
ELECTRON = 0.00054858


def parse_adduct(label):
    """'[nM+X-Y]z+' -> (n, z, signed charge, summed group mass), or None if any part is unknown."""
    m = re.fullmatch(r"\[(\d*)M((?:[+-]\d*[A-Za-z0-9]+)*)\](\d*)([+-])", label.strip())
    if not m:
        return None
    shift = 0.0
    for sign, count, group in re.findall(r"([+-])(\d*)([A-Za-z0-9]+)", m.group(2)):
        parts = re.findall(r"([A-Z][a-z]?)(\d*)", group)
        if "".join(e + c for e, c in parts) != group or any(e not in ELEMENT_MASS for e, _ in parts):
            return None
        shift += (1 if sign == "+" else -1) * int(count or 1) * sum(ELEMENT_MASS[e] * int(c or 1) for e, c in parts)
    return int(m.group(1) or 1), int(m.group(3) or 1), 1 if m.group(4) == "+" else -1, shift


def neutral_mass(precursor, adduct):
    """Infer a neutral monomer mass in Da. Reject ambiguous adducts."""
    if adduct in ADDUCT_SHIFT:
        mass = precursor - ADDUCT_SHIFT[adduct]
    else:
        parsed = parse_adduct(adduct)
        if parsed is None or min(parsed[:2]) < 1:
            raise ValueError(f"Unknown adduct: {adduct}")
        n, z, sign, groups = parsed
        mass = (z * precursor - groups + sign * z * ELECTRON) / n
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Invalid neutral mass")
    return mass


@lru_cache(maxsize=8192)
def metric_key(smiles):
    """Score by connectivity after tautomer canonicalization."""
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        raise ValueError(f"Invalid structure: {smiles}")
    canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(canonical)
    if not key:
        raise ValueError(f"Could not compute an InChIKey for {smiles}")
    return key[:14]


class MassIndex:
    """A sorted index for repeated lookups against a user-supplied SMILES collection."""

    def __init__(self, structures):
        unique = {}
        for smiles in structures:
            if "." in smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"Invalid structure: {smiles}")
            name = Chem.MolToSmiles(mol, isomericSmiles=False)
            unique.setdefault(name, rdMolDescriptors.CalcExactMolWt(mol))
        self.smiles = sorted(unique, key=unique.get)
        self.masses = [unique[s] for s in self.smiles]

    def window(self, mass, ppm=10.0):
        if not math.isfinite(mass) or mass <= 0 or not math.isfinite(ppm) or ppm < 0:
            raise ValueError("Expected positive mass and nonnegative ppm")
        delta = mass * ppm * 1e-6
        lo = bisect_left(self.masses, mass - delta)
        hi = bisect_right(self.masses, mass + delta)
        return self.smiles[lo:hi]

    def retrieve(self, observations, ppm=10.0):
        """Pass one (precursor m/z, adduct) pair per acquisition of the same molecule."""
        return self.window(median(neutral_mass(*pair) for pair in observations), ppm)
