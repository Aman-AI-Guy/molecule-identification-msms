# SPDX-License-Identifier: MIT
"""Enumerate single edits and reject products whose exact mass disagrees with the rule."""

from collections import defaultdict
from math import log1p

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

# Exact monoisotopic mass shifts (product_mass - seed_mass)
MASS_H = 1.00782503223
MASS_C = 12.0
MASS_O = 15.99491461957

MASS_CH2 = MASS_C + 2 * MASS_H                     # 14.01565006446
MASS_O_ATOM = MASS_O                                # 15.99491461957
MASS_H2 = 2 * MASS_H                                # 2.01565006446
MASS_HEXOSE = 6 * MASS_C + 10 * MASS_H + 5 * MASS_O # 162.05282342015
MASS_DEOXYHEX = 6 * MASS_C + 10 * MASS_H + 4 * MASS_O # 146.05790880058
MASS_PENTOSE = 5 * MASS_C + 8 * MASS_H + 4 * MASS_O # 132.04225873612
MASS_ACETYL = 2 * MASS_C + 2 * MASS_H + MASS_O      # 42.01056468403
MASS_MALONYL = 3 * MASS_C + 2 * MASS_H + 3 * MASS_O # 86.00039392317
MASS_COUMAROYL = 9 * MASS_C + 6 * MASS_H + 2 * MASS_O # 146.03677943252
MASS_GALLOYL = 7 * MASS_C + 4 * MASS_H + 4 * MASS_O # 152.01095860720

EDIT_MASS_SHIFT = {
    "add_CH2_O": MASS_CH2,
    "rem_CH2_O": -MASS_CH2,
    "add_CH2_N": MASS_CH2,
    "rem_CH2_N": -MASS_CH2,
    "add_CH2_C": MASS_CH2,
    "rem_CH2_C": -MASS_CH2,
    "add_O_CH": MASS_O_ATOM,
    "rem_O_CH": -MASS_O_ATOM,
    "add_H2": MASS_H2,
    "rem_H2": -MASS_H2,
    "add_hexose": MASS_HEXOSE,
    "rem_hexose": -MASS_HEXOSE,
    "add_deoxyhexose": MASS_DEOXYHEX,
    "rem_deoxyhexose": -MASS_DEOXYHEX,
    "add_pentose": MASS_PENTOSE,
    "rem_pentose": -MASS_PENTOSE,
    "add_acetyl": MASS_ACETYL,
    "rem_acetyl": -MASS_ACETYL,
    "add_malonyl": MASS_MALONYL,
    "rem_malonyl": -MASS_MALONYL,
    "add_coumaroyl": MASS_COUMAROYL,
    "rem_coumaroyl": -MASS_COUMAROYL,
    "add_galloyl": MASS_GALLOYL,
    "rem_galloyl": -MASS_GALLOYL,
}

MASS_S = 31.9720711744

MASS_PRENYL = 5 * MASS_C + 8 * MASS_H                     # +68.062600258
MASS_SULFATE = MASS_S + 3 * MASS_O                        # +79.956815033
MASS_GLUCURONIDE = 6 * MASS_C + 8 * MASS_H + 6 * MASS_O   # +176.032087975
MASS_H2O = 2 * MASS_H + MASS_O                            # +18.010564684
MASS_OX_CH2_CO = MASS_O - 2 * MASS_H                      # +13.979264555
MASS_N_ACETYL = 2 * MASS_C + 2 * MASS_H + MASS_O          # +42.010564684
MASS_C_HEXOSE = 6 * MASS_C + 10 * MASS_H + 5 * MASS_O     # +162.052823420
MASS_CAFFEOYL = 9 * MASS_C + 6 * MASS_H + 3 * MASS_O      # +162.031694052
MASS_FERULOYL = 10 * MASS_C + 8 * MASS_H + 3 * MASS_O     # +176.047344117
MASS_BENZOYL = 7 * MASS_C + 4 * MASS_H + MASS_O           # +104.026214748
MASS_SINAPOYL = 11 * MASS_C + 10 * MASS_H + 4 * MASS_O    # +206.057908801
MASS_CO2 = MASS_C + 2 * MASS_O                            # +43.989829239
MASS_CH2O = MASS_C + 2 * MASS_H + MASS_O                  # +30.010564684

EDIT_MASS_SHIFT.update({
    "add_prenyl": MASS_PRENYL,
    "rem_prenyl": -MASS_PRENYL,
    "add_sulfate": MASS_SULFATE,
    "rem_sulfate": -MASS_SULFATE,
    "add_glucuronide": MASS_GLUCURONIDE,
    "rem_glucuronide": -MASS_GLUCURONIDE,
    "add_H2O": MASS_H2O,
    "rem_H2O": -MASS_H2O,
    "ox_CH2_to_CO": MASS_OX_CH2_CO,
    "red_CO_to_CH2": -MASS_OX_CH2_CO,
    "add_N_acetyl": MASS_N_ACETYL,
    "rem_N_acetyl": -MASS_N_ACETYL,
    "add_C_hexose": MASS_C_HEXOSE,
    "rem_C_hexose": -MASS_C_HEXOSE,
    "add_caffeoyl": MASS_CAFFEOYL,
    "rem_caffeoyl": -MASS_CAFFEOYL,
    "add_feruloyl": MASS_FERULOYL,
    "rem_feruloyl": -MASS_FERULOYL,
    "add_benzoyl": MASS_BENZOYL,
    "rem_benzoyl": -MASS_BENZOYL,
    "add_sinapoyl": MASS_SINAPOYL,
    "rem_sinapoyl": -MASS_SINAPOYL,
    "add_COOH": MASS_CO2,
    "rem_COOH": -MASS_CO2,
    "add_methoxy": MASS_CH2O,
    "rem_methoxy": -MASS_CH2O,
    "add_CH2OH": MASS_CH2O,
    "rem_CH2OH": -MASS_CH2O,
})

# SMIRKS-based reactions for additions and removals of functional groups
_RXN_SMIRKS = {
    "add_CH2_O": ["[#8;H1,H2:1]>>[#8:1]C"],
    "rem_CH2_O": ["[#8:1]-[CH3]>>[#8:1]"],
    "add_CH2_N": ["[#7;H1,H2,H3:1]>>[#7:1]C"],
    "rem_CH2_N": ["[#7;!a:1]-[CH3]>>[#7:1]", "[#7;a:1]-[CH3]>>[#7;a;H1:1]"],
    "add_CH2_C": ["[#6;H1,H2,H3:1]>>[#6:1]C"],
    "rem_CH2_C": ["[#6:1]-[CH3]>>[#6:1]"],
    "add_O_CH": ["[#6;H1,H2,H3:1]>>[#6:1]O"],
    "rem_O_CH": ["[#6:1]-[OX2H1]>>[#6:1]"],
    "add_hexose": [
        "[#8;H1:1]>>[#8:1]C1OC(CO)C(O)C(O)C1O",
    ],
    "rem_hexose": [
        "[#8;X2;H0:1]-[CH1]1-O-[CH1]([CH2]-[OX2H1])-[CH1]([OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[#8:1]",
    ],
    "add_deoxyhexose": [
        "[#8;H1:1]>>[#8:1]C1OC(C)C(O)C(O)C1O",
    ],
    "rem_deoxyhexose": [
        "[#8;X2;H0:1]-[CH1]1-O-[CH1]([CH3])-[CH1]([OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[#8:1]",
    ],
    "add_pentose": [
        "[#8;H1:1]>>[#8:1]C1OCC(O)C(O)C1O",
        "[#8;H1:1]>>[#8:1]C1OC(CO)C(O)C1O",
    ],
    "rem_pentose": [
        "[#8;X2;H0:1]-[CH1]1-O-[CH2]-[CH1]([OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[#8:1]",
        "[#8;X2;H0:1]-[CH1]1-O-[CH1]([CH2]-[OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[#8:1]",
    ],
    "add_acetyl": [
        "[#8;H1:1]>>[#8:1]C(=O)C",
    ],
    "rem_acetyl": [
        "[#8;X2;H0:1]-C(=O)-[CH3]>>[#8:1]",
    ],
    "add_malonyl": [
        "[#8;H1:1]>>[#8:1]C(=O)CC(=O)O",
    ],
    "rem_malonyl": [
        "[#8;X2;H0:1]-C(=O)-[CH2]-C(=O)-[OX2H1]>>[#8:1]",
    ],
    "add_coumaroyl": [
        "[#8;H1:1]>>[#8:1]C(=O)C=Cc1ccc(O)cc1",
    ],
    "rem_coumaroyl": [
        "[#8;X2;H0:1]-C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])cc1>>[#8:1]",
    ],
    "add_galloyl": [
        "[#8;H1:1]>>[#8:1]C(=O)c1cc(O)c(O)c(O)c1",
    ],
    "rem_galloyl": [
        "[#8;X2;H0:1]-C(=O)-c1cc([OX2H1])c([OX2H1])c([OX2H1])c1>>[#8:1]",
    ],
}

_EXTRA_SMIRKS = {
    "add_prenyl": [
        "[c,C,O,N;H1,H2:1]>>[*:1]CC=C(C)C",
    ],
    "rem_prenyl": [
        "[c,C,O;!a:1]-[CH2]-[CH1]=[C]([CH3])-[CH3]>>[*:1]",
        "[c:1]-[CH2]-[CH1]=[C]([CH3])-[CH3]>>[c:1]",
        "[#7;!a:1]-[CH2]-[CH1]=[C]([CH3])-[CH3]>>[#7:1]",
        "[#7;a:1]-[CH2]-[CH1]=[C]([CH3])-[CH3]>>[#7;a;H1:1]",
    ],
    "add_sulfate": [
        "[#8;H1:1]>>[#8:1]S(=O)(=O)O",
    ],
    "rem_sulfate": [
        "[#8;X2;H0:1]-S(=O)(=O)-[OX2H1]>>[#8:1]",
    ],
    "add_glucuronide": [
        "[#8;H1:1]>>[#8:1]C1OC(C(=O)O)C(O)C(O)C1O",
    ],
    "rem_glucuronide": [
        "[#8;X2;H0:1]-[CH1]1-O-[CH1](C(=O)[OX2H1])-[CH1]([OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[#8:1]",
    ],
    "add_H2O": [
        "[#6;!a:1]=[#6;!a:2]>>[#6:1](O)-[#6:2]",
        "[#6;!a:1]=[#6;!a:2]>>[#6:1]-[#6:2](O)",
    ],
    "rem_H2O": [
        "[#6;!a:1]([OX2H1])-[#6;!a;H1,H2,H3:2]>>[#6:1]=[#6:2]",
    ],
    "ox_CH2_to_CO": [
        "[CH2:1]>>[C:1]=O",
    ],
    "red_CO_to_CH2": [
        "[CX3:1](=[OX1])>>[CH2:1]",
    ],
    "add_N_acetyl": [
        "[#7;H1,H2:1]>>[#7:1]C(=O)C",
    ],
    "rem_N_acetyl": [
        "[#7;!a:1]-C(=O)-[CH3]>>[#7:1]",
        "[#7;a:1]-C(=O)-[CH3]>>[#7;a;H1:1]",
    ],
    "add_C_hexose": [
        "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
    ],
    "rem_C_hexose": [
        "[c:1]-[CH1]1-O-[CH1]([CH2]-[OX2H1])-[CH1]([OX2H1])-[CH1]([OX2H1])-[CH1]1-[OX2H1]>>[c:1]",
    ],
    "add_caffeoyl": [
        "[#8;H1:1]>>[#8:1]C(=O)C=Cc1ccc(O)c(O)c1",
    ],
    "rem_caffeoyl": [
        "[#8;X2;H0:1]-C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])c([OX2H1])c1>>[#8:1]",
    ],
    "add_feruloyl": [
        "[#8;H1:1]>>[#8:1]C(=O)C=Cc1ccc(O)c(OC)c1",
    ],
    "rem_feruloyl": [
        "[#8;X2;H0:1]-C(=O)-[CH1]=[CH1]-c1ccc([OX2H1])c(O[CH3])c1>>[#8:1]",
    ],
    "add_benzoyl": [
        "[#8;H1:1]>>[#8:1]C(=O)c1ccccc1",
    ],
    "rem_benzoyl": [
        "[#8;X2;H0:1]-C(=O)-c1ccccc1>>[#8:1]",
    ],
    "add_sinapoyl": [
        "[#8;H1:1]>>[#8:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1",
    ],
    "rem_sinapoyl": [
        "[#8;X2;H0:1]-C(=O)-[CH1]=[CH1]-c1cc(O[CH3])c([OX2H1])c(O[CH3])c1>>[#8:1]",
    ],
    "add_COOH": [
        "[#6;H1,H2,H3:1]>>[#6:1]C(=O)O",
    ],
    "rem_COOH": [
        "[#6:1]-C(=O)-[OX2H1]>>[#6:1]",
    ],
    "add_methoxy": [
        "[c;H1:1]>>[c:1]OC",
    ],
    "rem_methoxy": [
        "[c:1]-O-[CH3]>>[c:1]",
    ],
    "add_CH2OH": [
        "[#6;H1,H2,H3:1]>>[#6:1]CO",
    ],
    "rem_CH2OH": [
        "[#6:1]-[CH2]-[OX2H1]>>[#6:1]",
    ],
}

_RXNS = {
    name: [AllChem.ReactionFromSmarts(s) for s in smirks_list]
    for name, smirks_list in {**_RXN_SMIRKS, **_EXTRA_SMIRKS}.items()
}


def _clean_product(mol):
    """Sanitize product and return non-isomeric canonical SMILES if single connected fragment."""
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    if "." in smi or not smi:
        return None
    return smi


def _apply_rxn(mol, edit_name, expected_mass):
    out = set()
    for rxn in _RXNS[edit_name]:
        try:
            prods = rxn.RunReactants((mol,))
        except Exception:
            continue
        for tup in prods:
            if not tup:
                continue
            smi = _clean_product(tup[0])
            if smi is None or smi in out:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is not None and abs(rdMolDescriptors.CalcExactMolWt(m) - expected_mass) < 1e-4:
                out.add(smi)
    return out


def _benzene_ring_bonds(mol):
    """Return set of bond indices belonging to all-carbon 6-membered aromatic rings (benzene)."""
    ri = mol.GetRingInfo()
    bonds = set()
    for atom_ring, bond_ring in zip(ri.AtomRings(), ri.BondRings()):
        if len(atom_ring) == 6 and all(
            mol.GetAtomWithIdx(a).GetAtomicNum() == 6 and mol.GetAtomWithIdx(a).GetIsAromatic()
            for a in atom_ring
        ):
            bonds.update(bond_ring)
    return bonds


def _apply_add_h2(mol, expected_mass):
    """Hydrogenate one double or triple bond (Kekulized so heteroaromatic/fused rings expose C=C bonds)."""
    out = set()
    kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:
        kek = Chem.Mol(mol)
    for b in kek.GetBonds():
        bidx = b.GetIdx()
        bt = b.GetBondType()
        if bt == Chem.BondType.DOUBLE:
            new_bt = Chem.BondType.SINGLE
        elif bt == Chem.BondType.TRIPLE:
            new_bt = Chem.BondType.DOUBLE
        else:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() not in (6, 7, 8) or a2.GetAtomicNum() not in (6, 7, 8):
            continue
        # Allow carbonyl reductions as well as carbon-carbon double bonds.
        rw = Chem.RWMol(kek)
        rw.GetBondWithIdx(bidx).SetBondType(new_bt)
        # Clear explicit H constraints so RDKit recomputes valence cleanly
        for idx in (a1.GetIdx(), a2.GetIdx()):
            at = rw.GetAtomWithIdx(idx)
            at.SetNumExplicitHs(0)
            at.SetNoImplicit(False)
        smi = _clean_product(rw)
        if smi is not None and smi not in out:
            m = Chem.MolFromSmiles(smi)
            if m is not None and abs(rdMolDescriptors.CalcExactMolWt(m) - expected_mass) < 1e-4:
                out.add(smi)
    return out


def _apply_rem_h2(mol, expected_mass):
    """Dehydrogenate one single or acyclic double bond whose endpoints each carry at least one hydrogen."""
    out = set()
    benz_bonds = _benzene_ring_bonds(mol)
    kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:
        kek = Chem.Mol(mol)
    for b in kek.GetBonds():
        if b.GetIdx() in benz_bonds:
            continue
        bt = b.GetBondType()
        if bt == Chem.BondType.SINGLE:
            new_bt = Chem.BondType.DOUBLE
        elif bt == Chem.BondType.DOUBLE and not b.IsInRing():
            new_bt = Chem.BondType.TRIPLE
        else:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() not in (6, 7, 8) or a2.GetAtomicNum() not in (6, 7, 8):
            continue
        if a1.GetTotalNumHs() < 1 or a2.GetTotalNumHs() < 1:
            continue
        rw = Chem.RWMol(kek)
        rw.GetBondWithIdx(b.GetIdx()).SetBondType(new_bt)
        for idx in (a1.GetIdx(), a2.GetIdx()):
            at = rw.GetAtomWithIdx(idx)
            at.SetNumExplicitHs(0)
            at.SetNoImplicit(False)
        smi = _clean_product(rw)
        if smi is not None and smi not in out:
            m = Chem.MolFromSmiles(smi)
            if m is not None and abs(rdMolDescriptors.CalcExactMolWt(m) - expected_mass) < 1e-4:
                out.add(smi)
    return out


def apply_edit(mol_or_smi, edit_name):
    """Apply one named edit from Edit set v2. Returns set of non-isomeric canonical SMILES."""
    mol = Chem.MolFromSmiles(mol_or_smi) if isinstance(mol_or_smi, str) else mol_or_smi
    if mol is None:
        return set()
    mol = Chem.RemoveHs(mol)
    base_mass = rdMolDescriptors.CalcExactMolWt(mol)
    expected_mass = base_mass + EDIT_MASS_SHIFT[edit_name]
    if expected_mass <= 1.0:
        return set()
    if edit_name == "add_H2":
        return _apply_add_h2(mol, expected_mass)
    if edit_name == "rem_H2":
        return _apply_rem_h2(mol, expected_mass)
    return _apply_rxn(mol, edit_name, expected_mass)


SHIFT_EDITS = defaultdict(list)
for edit, shift in EDIT_MASS_SHIFT.items():
    SHIFT_EDITS[shift].append(edit)


def generate(index, target_mass, score, excluded=(), ppm=10):
    """Rank novel products from up to 40 parents per shift using a SMILES scoring function."""
    parents = defaultdict(set)
    excluded = set(excluded)
    for shift, edits in SHIFT_EDITS.items():
        if target_mass <= shift:
            continue
        hits = index.window(target_mass - shift, ppm)
        for parent in sorted(hits, key=score, reverse=True)[:40]:
            for edit in edits:
                for product in sorted(apply_edit(parent, edit)):
                    if product in excluded:
                        continue
                    mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(product))
                    if abs(mass - target_mass) <= target_mass * ppm * 1e-6:
                        parents[product].add(parent)

    def product_score(smiles):
        return score(smiles) + 20 * log1p(len(parents[smiles]))

    return sorted(parents, key=product_score, reverse=True)
