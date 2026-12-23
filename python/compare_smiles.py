#!/usr/bin/env python3
"""
compare_smiles.py — Compare two SMILES at multiple levels of strictness:

  1) Exact:        canonical SMILES identical
  2) Connectivity: same heavy atoms joined the same way (ignoring charge,
                   H, bond order, stereo)
  3) Stereo:       same connectivity + same stereochemistry
  4) Full InChI:   same InChI (connectivity + stereo + charge + protonation)

The key insight: InChI separates molecular identity into layers.
The connectivity layer (/c) captures the heavy-atom bond graph
independent of protonation state, charge, and stereochemistry.
This is what lets you recognize that NMN+ and neutral NMN are
"the same molecule in different protonation states."

/c alone does not say which element each atom is: it numbers the atoms in
the order of the formula layer and carries none of the formula. So level 2
is /c AND the same heavy atoms (same_heavy_atoms). Hydrogens are reported
beside it, not required: same_hydrogens, and same_hydrogens_less_charge
for a difference that protonation alone does not explain.

Usage:
    python compare_smiles.py SMILES_1 SMILES_2

Requires: pip install openbabel-wheel
"""

import argparse
import json
import sys
from collections import Counter
from typing import List, Optional, Tuple

from openbabel import openbabel as ob
from rdkit import Chem, RDLogger

ob.obErrorLog.SetOutputLevel(ob.obError)

# RDKit narrates every rejected molecule on stderr. The rejections are a
# result here, not a fault -- see to_inchi() -- so they are reported through
# the return value rather than the log.
RDLogger.DisableLog("rdApp.*")


def parse_smiles(smi: str) -> ob.OBMol:
    conv = ob.OBConversion()
    conv.SetInFormat("smi")
    mol = ob.OBMol()
    if not conv.ReadString(mol, smi):
        raise ValueError(f"Failed to parse SMILES: {smi}")
    return mol


def to_canonical(mol: ob.OBMol) -> str:
    conv = ob.OBConversion()
    conv.SetOutFormat("can")
    return conv.WriteString(mol).strip().split("\t")[0]


RDKIT = "rdkit"
OPENBABEL = "openbabel"


def _inchi_rdkit(canonical_smiles: str) -> str:
    """InChI 1.07.3, or "" if RDKit will not accept the molecule."""

    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return ""
    return Chem.MolToInchi(mol) or ""


def _inchi_openbabel(mol: ob.OBMol) -> str:
    """InChI 1.04. The fallback, not the default -- see to_inchi()."""

    conv = ob.OBConversion()
    conv.SetOutFormat("inchi")
    return conv.WriteString(mol).strip()


def inchi_of(mol: ob.OBMol) -> Tuple[str, str]:
    """(InChI, which toolkit produced it). "" and "" if neither could.

    The single-molecule counterpart of inchi_pair(). Callers that STORE an
    InChI need the second value: it is what `md_ligand.identity_software`
    records, and without it a stored string does not say which InChI version
    it is canonical under.
    """

    rd = _inchi_rdkit(to_canonical(mol))
    if rd:
        return rd, RDKIT
    ob_inchi = _inchi_openbabel(mol)
    return (ob_inchi, OPENBABEL) if ob_inchi else ("", "")


def to_inchi(mol: ob.OBMol) -> str:
    """The standard InChI for a molecule, computed by RDKit.

    WHY NOT OPENBABEL, WHICH PARSED THE MOLECULE (2026-09-09): OpenBabel 3.1.0
    bundles the InChI library at version 1.04, built 2011-09-09. RDKit 2026.03.3
    bundles 1.07.3, three releases newer. InChI is only canonical per software
    version -- the InChIKey spends a character encoding the version for exactly
    this reason -- so the toolkit that computes it is part of what the value
    means, and a fifteen-year-old one is not the thing to standardise on.

    Measured before switching, over all 6,664 declared ligands in collection 5:
    6,662 byte-identical InChIs between the two versions, zero layer
    differences, zero InChIKey differences. So this is hygiene, not a repair.

    RDKit CANNOT BE USED UNCONDITIONALLY, and the measurement that says so was
    taken on 2026-09-09, on the side the earlier one did not cover. RDKit checks
    valence and OpenBabel does not, so a molecule OpenBabel built happily can be
    one RDKit refuses. On the DECLARED side that is 2 ligands in 6,664 -- 2w1c
    and 2w1e, both publishing `C[NH]5CCOCC5`, a morpholine nitrogen with four
    bonds and no charge. On the INFERRED side, where OpenBabel is perceiving
    bonds from simulated coordinates, it is **1,963 of 6,659, or 29.5%**.

    So this falls back to OpenBabel rather than failing. Refusing them would
    turn nearly a third of the corpus from a publishable verdict into
    "unverifiable", which is not an upgrade, it is an outage. The perception
    problem is real and worth fixing upstream in mol_id.py; it is not this
    function's to fix, and it must not be this function's to punish.

    The molecule is handed to RDKit as canonical SMILES rather than re-read
    from the caller's input, so both toolkits describe the same parse.

    A COMPARISON MUST NOT MIX THE TWO. An InChI is canonical only within one
    software version, so comparing a 1.07.3 string against a 1.04 string
    compares the toolkits as much as the molecules. compare() therefore picks
    one toolkit for the whole pair and records it as `inchi_software`; this
    single-molecule entry point prefers RDKit and falls back on its own.
    """

    return inchi_of(mol)[0]


def inchi_layers(inchi: str) -> dict:
    """
    Parse an InChI string into its component layers.

    Key layers:
      formula  — molecular formula (includes all H)
      c        — connectivity of heavy atoms (the bond graph)
      h        — hydrogen layer (which heavy atoms carry H)
      q        — charge layer
      p        — proton balance
      t        — stereo (tetrahedral)
      b        — stereo (double bond E/Z)
      m        — stereo (mirror image)
      s        — stereo type
    """
    parts = inchi.split("/")
    layers = {"raw": inchi}
    if len(parts) > 1:
        layers["formula"] = parts[1]
    for p in parts[2:]:
        if p and p[0].isalpha():
            key = p[0]
            layers[key] = p
        elif p.startswith("+") or p.startswith("-"):
            # charge/proton layers like p+1
            layers["p"] = p
    return layers


def composition(mol: ob.OBMol) -> Tuple[Counter, int]:
    """(heavy atoms by element symbol, number of hydrogens) for a molecule.

    Counted from the atoms, not read from an InChI formula layer, so that it
    is there when InChI is not. Deuterium and tritium count as hydrogen.
    """

    heavy: Counter = Counter()
    hydrogens = 0
    for atom in ob.OBMolAtomIter(mol):
        if atom.GetAtomicNum() == 1:
            hydrogens += 1
        else:
            heavy[ob.GetSymbol(atom.GetAtomicNum())] += 1
            hydrogens += atom.GetImplicitHCount()
    return heavy, hydrogens


def formula_text(heavy: Counter, hydrogens: Optional[int] = None) -> str:
    """Hill order: C, H, then the rest by symbol. No H when `hydrogens` is None."""

    counts = dict(heavy)
    if hydrogens:
        counts["H"] = hydrogens
    first = [e for e in ("C", "H") if e in counts] if "C" in counts else []
    order = first + sorted(e for e in counts if e not in first)
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order)


def split_fragments(smi: str) -> List[str]:
    """The dot-separated components of a SMILES, in input order."""

    return [f for f in smi.split(".") if f]


def largest_fragment(smi: str) -> Tuple[str, List[str]]:
    """(largest fragment, everything else) ranked by heavy-atom count.

    WHY THIS EXISTS. The "inferred" side of every comparison in this
    pipeline comes from OpenBabel perceiving bonds from simulated 3D
    coordinates (mol_id.py's ConnectTheDots/PerceiveBondOrders). That
    routinely detaches a piece of an intact ligand -- a phosphonate, an
    exocyclic amine, or a bare H2 -- and emits it as a separate
    dot-component. The declared side, being a lookup from a reference
    table, is always a single component.

    So a multi-fragment inferred SMILES is usually one molecule that was
    mis-perceived, not a genuinely different one, and comparing the whole
    multi-component string against a single-component declaration reports
    a connectivity mismatch for a molecule that is actually right. Three
    bundles blocked in the 2026-09 prod wave this way (1yq7 .OP(=O)=O,
    3in3 .N, 4dhm .[HH]); 4dhm's main component was character-identical
    to the declaration.

    Ties keep the first fragment, so the result is deterministic. An
    unparseable fragment counts as zero heavy atoms rather than raising --
    the caller is already in a diagnostic path and a hard failure here
    would lose the comparison it can still make.
    """

    fragments = split_fragments(smi)
    if len(fragments) < 2:
        return smi, []

    def heavy(frag: str) -> int:
        try:
            return parse_smiles(frag).NumHvyAtoms()
        except ValueError:
            return 0

    ranked = sorted(fragments, key=heavy, reverse=True)
    return ranked[0], ranked[1:]


def connectivity_of(smi: str, software: str = "") -> str:
    """The InChI /c layer for a SMILES, or "" if InChI is unavailable.

    `software` pins which toolkit computes it, so a caller mid-comparison can
    stay on the one its pair was resolved with. Left unset it prefers RDKit.
    """

    try:
        mol = parse_smiles(smi)
    except (ValueError, RuntimeError):
        return ""

    if software == RDKIT:
        inchi = _inchi_rdkit(to_canonical(mol))
    elif software == OPENBABEL:
        inchi = _inchi_openbabel(mol)
    else:
        inchi = to_inchi(mol)

    return inchi_layers(inchi).get("c", "")


def inchi_pair(mol1: ob.OBMol, mol2: ob.OBMol) -> Tuple[str, str, str]:
    """Both InChIs from ONE toolkit, plus which one it was.

    RDKit unless it refuses either molecule, in which case both are recomputed
    with OpenBabel. Never one of each: an InChI is canonical per software
    version, so a mixed pair would report a version difference as a molecular
    one -- and on this corpus that would fire on the 29.5% of inferred
    structures RDKit will not accept.
    """

    rd1 = _inchi_rdkit(to_canonical(mol1))
    rd2 = _inchi_rdkit(to_canonical(mol2))
    if rd1 and rd2:
        return rd1, rd2, RDKIT

    return _inchi_openbabel(mol1), _inchi_openbabel(mol2), OPENBABEL


def skeleton(smi: str) -> str:
    """The heavy atoms and which are joined, as a canonical SMILES of single
    bonds with no hydrogens, charges or stereo. "" if it cannot be read.

    Unlike the InChI /c layer it needs no valid molecule, so it can compare
    a molecule whose bond orders are unknown (mol_id.py's `skeleton_smiles`).
    """

    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return ""
    rw = Chem.RWMol()
    place = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1:
            atom = Chem.Atom(a.GetAtomicNum())
            atom.SetNoImplicit(True)
            place[a.GetIdx()] = rw.AddAtom(atom)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in place and j in place:
            rw.AddBond(place[i], place[j], Chem.BondType.SINGLE)
    return Chem.MolToSmiles(rw.GetMol())


def compare(smi1: str, smi2: str) -> dict:
    mol1 = parse_smiles(smi1)
    mol2 = parse_smiles(smi2)

    can1 = to_canonical(mol1)
    can2 = to_canonical(mol2)

    inchi1, inchi2, inchi_software = inchi_pair(mol1, mol2)

    layers1 = inchi_layers(inchi1)
    layers2 = inchi_layers(inchi2)

    # Level 1: exact canonical SMILES
    exact = can1 == can2

    # Level 2: same connectivity (heavy-atom bond graph).
    #
    # THE /c LAYER DOES NOT NAME ELEMENTS (review F4). It numbers atoms in
    # the order of the formula layer and says which numbers are joined, so
    # two molecules with different formulas can share one /c string: benzene
    # and pyridine, fluoro- and chlorobenzene, ethanol and ethylamine, a
    # thiophene and its selenophene. Compared on /c alone those were "the
    # same molecule", and mdr-process accepts a declared ligand on this
    # field, so a submitter who declared the wrong member of a halogen
    # series was verified. The heavy atoms must match too.
    #
    # Hydrogens are deliberately NOT part of it (Travis, 2026-11-12): the
    # declared ligand is to be accepted wherever it can be, and protonation
    # is expected to differ between a declaration and a simulated frame. A
    # hydrogen difference is reported in same_hydrogens and
    # same_hydrogens_less_charge for the caller to warn about.
    conn1 = layers1.get("c", "")
    conn2 = layers2.get("c", "")
    heavy1, hydrogens1 = composition(mol1)
    heavy2, hydrogens2 = composition(mol2)
    same_heavy_atoms = heavy1 == heavy2
    same_connectivity = conn1 == conn2 and conn1 != "" and same_heavy_atoms

    # Protonation aside. A proton gained or lost changes the hydrogens and
    # the charge by the same amount, so hydrogens minus charge is the same
    # for every protonation state of one molecule: acetic acid 4 - 0,
    # acetate 3 - (-1). It differs where hydrogens came or went with their
    # electrons: benzene and cyclohexane, NAD+ and NADH, an acid and its
    # unsaturated analogue.
    same_hydrogens = hydrogens1 == hydrogens2
    same_hydrogens_less_charge = (
        hydrogens1 - mol1.GetTotalCharge()
        == hydrogens2 - mol2.GetTotalCharge()
    )

    # An EMPTY /c layer means InChI generation failed, not that the two
    # molecules differ. The strict predicate above cannot tell those apart
    # (conn1 != "" makes a missing layer look like a mismatch), so report
    # availability separately and let callers avoid blocking on it.
    inchi_available = bool(conn1) and bool(conn2)

    # Level 2b: same connectivity after discarding detached fragments. See
    # largest_fragment() for why the inferred side is so often split. This
    # is ADDITIVE -- same_connectivity above keeps its exact meaning,
    # because mdr-process's resolve_ligands() keys off it.
    formula1 = mol1.GetFormula().rstrip("+-")
    formula2 = mol2.GetFormula().rstrip("+-")

    main1, dropped1 = largest_fragment(can1)
    main2, dropped2 = largest_fragment(can2)
    if same_connectivity:
        same_connectivity_largest_fragment = True
    elif not inchi_available:
        same_connectivity_largest_fragment = False
    else:
        # Same toolkit as the pair above, or the fragment check would compare
        # a 1.07.3 layer against a 1.04 one.
        main_conn1 = (
            conn1 if not dropped1 else connectivity_of(main1, inchi_software)
        )
        main_conn2 = (
            conn2 if not dropped2 else connectivity_of(main2, inchi_software)
        )
        try:
            main_heavy1 = composition(parse_smiles(main1))[0]
            main_heavy2 = composition(parse_smiles(main2))[0]
        except (ValueError, RuntimeError):
            main_heavy1, main_heavy2 = Counter(), None
        same_connectivity_largest_fragment = (
            main_conn1 == main_conn2
            and main_conn1 != ""
            and main_heavy1 == main_heavy2
        )

    # Every atom present, but distributed over more than one component:
    # OpenBabel broke a bond that is really there rather than inventing an
    # extra molecule. 1yq7 is the case that forced this -- one of a
    # bisphosphonate's two P-C bonds was cut, so the LARGEST fragment is
    # genuinely missing a phosphonate and largest-fragment matching cannot
    # rescue it, yet the declared molecule is unarguably the one in the
    # structure file: C7H11NO7P2 on both sides.
    #
    # This is the line BLOCK is supposed to draw. ligand_check's bar is
    # "the declared ligand is not the molecule in the structure file"; if
    # the atom inventory is identical and only the bond graph is split,
    # that statement is false and BLOCK is the wrong verdict. Where the
    # inventory really does differ -- 3in3, C20H17N5O vs C20H21N5O, four
    # hydrogens adrift because an imine was perceived as a saturated ring
    # plus free ammonia -- this stays False and the BLOCK stands.
    same_gross_formula = formula1 == formula2
    multi_fragment = (
        len(split_fragments(can1)) > 1 or len(split_fragments(can2)) > 1
    )
    fragment_artifact = (
        multi_fragment
        and inchi_available
        and (same_connectivity_largest_fragment or same_gross_formula)
    )

    # Level 3: same connectivity + stereochemistry
    stereo_layers = ["c", "t", "b", "m"]
    same_stereo = same_connectivity and all(
        layers1.get(k, "") == layers2.get(k, "") for k in stereo_layers
    )

    # Level 4: full InChI match
    same_inchi = inchi1 == inchi2

    # Diagnose what differs
    differences = []
    if not same_connectivity:
        if not inchi_available:
            differences.append("inchi unavailable (no connectivity layer)")
        elif fragment_artifact:
            dropped = ", ".join(dropped1 + dropped2) or "none"
            kind = (
                "detached fragment"
                if same_connectivity_largest_fragment
                else "split bond graph, all atoms present"
            )
            differences.append(f"{kind} ({dropped})")
        elif conn1 == conn2 and not same_heavy_atoms:
            differences.append(
                f"elements ({formula_text(heavy1)} vs {formula_text(heavy2)})"
            )
        else:
            differences.append("connectivity (different molecules)")
    else:
        if layers1.get("formula") != layers2.get("formula"):
            differences.append(
                f"formula ({layers1.get('formula')} vs {layers2.get('formula')})"
            )
        if layers1.get("h") != layers2.get("h"):
            differences.append("hydrogen attachment")
        if layers1.get("q", "") != layers2.get("q", ""):
            differences.append("charge")
        if layers1.get("p", "") != layers2.get("p", ""):
            differences.append("protonation")
        if layers1.get("i", "") != layers2.get("i", ""):
            differences.append("isotopes")
        for k, label in [("t", "tetrahedral stereo"), ("b", "E/Z stereo")]:
            if layers1.get(k, "") != layers2.get(k, ""):
                differences.append(label)

    return {
        "smi1_canonical": can1,
        "smi2_canonical": can2,
        "formula1": formula1,
        "formula2": formula2,
        "charge1": mol1.GetTotalCharge(),
        "charge2": mol2.GetTotalCharge(),
        "exact_match": exact,
        "same_connectivity": same_connectivity,
        # Element counts without hydrogen, and whether they agree. A shared
        # /c layer with different heavy atoms is NOT same_connectivity.
        "heavy_atoms1": formula_text(heavy1),
        "heavy_atoms2": formula_text(heavy2),
        "same_heavy_atoms": same_heavy_atoms,
        # Hydrogens as written, and less the charge: the second is False
        # only for a difference protonation does not explain.
        "hydrogens1": hydrogens1,
        "hydrogens2": hydrogens2,
        "same_hydrogens": same_hydrogens,
        "same_hydrogens_less_charge": same_hydrogens_less_charge,
        # The same heavy-atom graph, bond orders aside: like
        # same_connectivity, without needing an InChI of either
        "same_skeleton": skeleton(smi1) == skeleton(smi2) != "",
        "same_connectivity_and_stereo": same_stereo,
        "same_inchi": same_inchi,
        "differences": differences,
        "inchi1": inchi1,
        "inchi2": inchi2,
        "connectivity_layer": conn1 if same_connectivity else None,
        # The quantity the connectivity verdict is actually computed from.
        # Callers used to report formula1/formula2 next to a connectivity
        # verdict, which prints identical strings for two isomers -- or for
        # a molecule with a bare H2 hanging off it.
        "connectivity1": conn1,
        "connectivity2": conn2,
        "inchi_available": inchi_available,
        # Which toolkit produced inchi1/inchi2, and so which InChI version the
        # layer comparisons above are expressed in: "rdkit" is 1.07.3,
        # "openbabel" is 1.04. Both sides always come from the same one.
        "inchi_software": inchi_software,
        "same_connectivity_largest_fragment": same_connectivity_largest_fragment,
        "same_gross_formula": same_gross_formula,
        "fragment_artifact": fragment_artifact,
        "num_fragments1": len(split_fragments(can1)),
        "num_fragments2": len(split_fragments(can2)),
        "largest_fragment1": main1,
        "largest_fragment2": main2,
        "discarded_fragments1": dropped1,
        "discarded_fragments2": dropped2,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare two SMILES strings at multiple levels of strictness."
    )
    parser.add_argument(
        "smiles1", metavar="SMILES_1", help="First SMILES string"
    )
    parser.add_argument(
        "smiles2", metavar="SMILES_2", help="Second SMILES string"
    )
    parser.add_argument(
        "-o",
        "--outfile",
        metavar="FILE",
        help="Write JSON output to FILE instead of stdout",
    )
    args = parser.parse_args()

    r = compare(args.smiles1, args.smiles2)

    output = json.dumps(r, indent=2)

    if args.outfile:
        with open(args.outfile, "w") as fh:
            fh.write(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
