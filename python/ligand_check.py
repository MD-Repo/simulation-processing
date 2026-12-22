#!/usr/bin/env python3
"""
Author : Ken Youens-Clark <kyclark@arizona.edu>
Date   : 2026-08-28
Purpose: The DDD prod wave's ligand verdict, shared by preflight_ligands.py
         (which vets the corpus before anything is imported) and
         bulk_process_local.py (which re-checks inline during the run).

         WHY THIS IS NOT mdr-process's OWN CHECK: process.rs's
         resolve_ligands() accepts a ligand when ANY of exact_match,
         same_connectivity, same_connectivity_and_stereo or same_inchi
         holds. same_connectivity ignores charge and protonation, which is
         almost certainly how MDR-55 passed -- a neutral 3,6-dihydropyridine
         standing in for a declared +1 pyridinium. The CheckedLigand verdict
         it computes is never persisted, so we redo the comparison here
         against the same compare_smiles.py it shells out to.

         WHY THE BAR IS CONNECTIVITY AND NOT exact_match: measured over the
         883 bundles Phase B had finished on 2026-08-28, exact_match passes
         only 14.8%. The declared SMILES is not the submitter describing
         what they simulated -- it is our own fix_ligand_smiles.py fill from
         PDBbind's reference table -- while the inferred SMILES is OpenBabel
         perceiving bonds and protonation from simulated 3D coordinates.
         Those two disagree on protonation state and stereo perception even
         when nothing is wrong, so exact_match measures the sourcing
         mismatch rather than a data defect.

         A DIFFERENT CONNECTIVITY, though, means the declared ligand is not
         the molecule in the structure file. That is a real error, it is
         7.8% of the corpus, and it is what BLOCK is for. Everything short
         of it is recorded as FLAG: imported, but visible in the record for
         a contributor report.

         FRAGMENTATION IS NOT A DIFFERENT MOLECULE (2026-09-04). OpenBabel
         perceives bonds from simulated coordinates and regularly emits an
         intact ligand as several dot-separated components -- a detached
         H2, a phosphonate whose P-C bond was cut, an amine read as free
         ammonia. Compared whole against a single-component declaration
         those look like a connectivity mismatch, and all three bundles
         blocked in the 2026-09 prod wave were this: 1yq7, 3in3, 4dhm.
         Where the atom inventory is identical and only the bond graph is
         split, "the declared ligand is not the molecule in the structure
         file" is FALSE, so compare_smiles.fragment_artifact holds and the
         verdict is FLAG. 1yq7 and 4dhm clear that way. 3in3 does not --
         C20H17N5O vs C20H21N5O, four hydrogens genuinely adrift -- and
         its BLOCK stands, which is the check still working.
"""

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import compare_smiles

BLOCK = "block"
FLAG = "flag"
PASS = "pass"

# Worst-first, so a multi-ligand bundle takes its worst verdict.
SEVERITY = {BLOCK: 2, FLAG: 1, PASS: 0}

# MDR-40: OpenBabel trusts the PDB element column, and this corpus is full
# of ligand atoms named CL* recorded as element C -- chlorine silently read
# as carbon. Only two-letter symbols are checked; a one-letter disagreement
# is noise.
#
# CA, CO, NA and NI are deliberately ABSENT. Every protein alpha-carbon is
# named CA and is legitimately element C, so including calcium turns the
# whole backbone into false positives; CO/NA/NI collide with ordinary
# carbon/nitrogen atom names the same way. The elements kept are the ones
# whose two-letter name prefix really does imply that element on a ligand.
TWO_LETTER_ELEMENTS = ("CL", "BR", "FE", "ZN", "MG", "MN", "CU", "SE")

# The ligand residue. mol_id.py infers from this residue, so the element
# columns that matter are its own -- scanning the protein too would drown
# the signal.
LIGAND_RESNAMES = ("LIG", "MOL", "UNL", "UNK", "DRG")


# --------------------------------------------------
def worst(verdicts: Sequence[str]) -> str:
    """The most severe verdict in a sequence, PASS if empty."""

    return max(verdicts, key=lambda v: SEVERITY[v], default=PASS)


# --------------------------------------------------
# 2026-11-16: THE NAME ALONE IS NOT ENOUGH. Some DDD bundles name a
# ligand's carbons alphabetically (CA, CB, ... CL, ... CU) with element C,
# which is right. Trusting the name turned those carbons into chlorine and
# copper: 18 of 50 corrections in the 499 structure-wins bundles, e.g.
# 2pcp's ring carbon CL (phencyclidine has no Cl) and 4gh6's methyl CL1,
# which RDKit then "explained" as [ClH3+3]. So a name-implied element
# replaces the column only when the atom's surroundings fit it:
#   - Cl, Br: no hydrogen bonded (<= 1.25 A) and at most one heavy atom
#     within 2.1 A (C-Cl 1.75 A, C-Br 1.94 A; a carbon has H or 2+
#     neighbours at ~1.5 A);
#   - metals and Se: no hydrogen bonded and no heavy atom closer than
#     1.7 A (metal-ligand and Se-C bonds are >= 1.9 A; C-C/C-N/C-O are not).
HALOGENS = ("CL", "BR")
H_BOND_A = 1.25
HALOGEN_BOND_A = 2.1
SHORT_BOND_A = 1.7


def _is_hydrogen(name: str, element: str) -> bool:
    """H by the element column, or by the name when the column is empty"""

    if element:
        return element in ("H", "D")
    return name[:1] in ("H", "D")


def _ligand_atoms(lines: Sequence[str]) -> List[dict]:
    """The ligand atoms of these PDB lines, each with its line index,
    residue key (model, name, chain, number), name, element column and
    coordinates (None when they cannot be read). Every model is read, as
    before; neighbours are looked for within the atom's own model."""

    atoms = []
    model = 0
    for i, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            model += 1
            continue
        if not line.startswith(("HETATM", "ATOM  ")) or len(line) < 78:
            continue
        # Ligand only: HETATM is a ligand by definition, but this corpus
        # writes its ligand as ATOM records (1aid/Pro_lig.pdb has 3,175 ATOM
        # and zero HETATM), so those are filtered by residue name.
        if (
            line.startswith("ATOM  ")
            and line[17:20].strip().upper() not in LIGAND_RESNAMES
        ):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            xyz = None
        atoms.append(
            {
                "i": i,
                "res": (
                    model,
                    line[17:21].strip(),
                    line[21],
                    line[22:27].strip(),
                ),
                "name": line[12:16].strip().upper(),
                "element": line[76:78].strip().upper(),
                "xyz": xyz,
            }
        )
    return atoms


def _fits(atom: dict, implied: str, residue: List[dict]) -> bool:
    """Do this atom's surroundings fit the name-implied element?"""

    if atom["xyz"] is None:
        return False
    h = heavy_near = 0
    shortest = None
    for other in residue:
        if other is atom or other["xyz"] is None:
            continue
        d = math.dist(atom["xyz"], other["xyz"])
        if _is_hydrogen(other["name"], other["element"]):
            if d <= H_BOND_A:
                h += 1
            continue
        if d <= HALOGEN_BOND_A:
            heavy_near += 1
        if shortest is None or d < shortest:
            shortest = d
    if h:
        return False
    if implied in HALOGENS:
        return heavy_near <= 1
    return shortest is None or shortest >= SHORT_BOND_A


def element_corrections(lines: Sequence[str]) -> Dict[int, Tuple[str, str]]:
    """{line index: (column element, name-implied element)} for the ligand
    atoms whose name implies a two-letter element the column contradicts
    AND whose surroundings fit that element (see above). A carbon that only
    happens to be named CL... or CU... is left alone."""

    atoms = _ligand_atoms(lines)
    by_res: Dict[Tuple[int, str, str, str], List[dict]] = {}
    for a in atoms:
        by_res.setdefault(a["res"], []).append(a)

    out = {}
    for a in atoms:
        if not a["name"] or not a["element"]:
            continue
        implied = next(
            (e for e in TWO_LETTER_ELEMENTS if a["name"].startswith(e)), None
        )
        if (
            implied
            and a["element"] != implied
            and _fits(a, implied, by_res[a["res"]])
        ):
            out[a["i"]] = (a["element"], implied)
    return out


# --------------------------------------------------
def element_column_disagreements(pdb_path: str) -> List[str]:
    """Ligand atoms whose PDB element column contradicts the element implied
    by the atom name, where the atom's surroundings fit the implied element
    (element_corrections). OpenBabel trusts that column silently, so a
    disagreement means the inference's own INPUT may be wrong -- worth
    flagging regardless of what the SMILES comparison then says (MDR-40).
    """

    try:
        with open(pdb_path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as e:
        return [f"unreadable: {e}"]

    fixes = element_corrections(lines)
    return sorted(
        {
            f"{lines[i][12:16].strip().upper()}:{col}!={implied}"
            for i, (col, implied) in fixes.items()
        }
    )


# --------------------------------------------------
def write_element_corrected(src: str, dst: str) -> List[str]:
    """Copy a structure file, setting the element column from the atom name
    wherever a LIGAND atom's name implies a two-letter element the column
    contradicts and the atom's surroundings fit that element
    (element_corrections). Returns the corrections made.

    THIS NEVER TOUCHES THE CONTRIBUTOR'S FILE. The caller writes to a scratch
    path, uses it only to infer the ligand's identity, and discards it; the
    bundle's own structure file is imported and pushed byte-identical. We are
    reading their data correctly, not rewriting it -- publishing a corrected
    structure would be a separate decision, theirs and the contributor's.

    The premise -- element column wrong, atom name right -- is inference from
    convergent evidence, not the contributor's testimony: on 2026-08-28 all
    804 held-out bundles that took a correction stopped mismatching, and the
    corrected formulas matched PDBbind's declared halogen counts. Worth the
    contributor confirming rather than us assuming indefinitely. It does
    NOT hold for a carbon that is merely named CL... or CU... (2026-11-16).
    """

    with open(src, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    fixes = element_corrections(lines)
    fixed = []
    with open(dst, "w", encoding="utf-8") as out:
        for i, line in enumerate(lines):
            if i in fixes:
                col, implied = fixes[i]
                line = line[:76] + implied.ljust(2) + line[78:]
                fixed.append(
                    f"{line[12:16].strip().upper()}:{col}->{implied}"
                )
            out.write(line)
    return fixed


# --------------------------------------------------
def best_comparison(
    declared: str, candidates: Sequence[str]
) -> Optional[dict]:
    """Compare one declared SMILES against every inferred candidate and
    return the closest result. A bundle can infer several ligands and only
    one of them is the right partner for this declared entry, so the best
    match is the meaningful one -- not the first.
    """

    best = None
    best_rank = -1

    for candidate in candidates:
        try:
            result = compare_smiles.compare(declared, candidate)
        except (ValueError, RuntimeError):
            continue

        if result["exact_match"]:
            rank = 5
        elif result["same_inchi"]:
            rank = 4
        elif result["same_connectivity_and_stereo"]:
            rank = 3
        elif result["same_connectivity"]:
            rank = 2
        elif result["fragment_artifact"]:
            # Ranked BELOW real connectivity so a candidate that genuinely
            # matches always wins, and ABOVE nothing so a bundle whose only
            # near-match is a mis-perceived fragmentation reports that
            # rather than a bare "different molecules".
            rank = 1
        else:
            rank = 0

        if rank > best_rank:
            best, best_rank = result, rank

    return best


# --------------------------------------------------
def check(
    declared: Sequence[str],
    candidates: Sequence[str],
    structure_path: Optional[str] = None,
) -> Tuple[str, str]:
    """Verdict for one bundle: (BLOCK|FLAG|PASS, detail).

    BLOCK when a declared ligand's connectivity does not match anything
    inferred -- the declared molecule is not the one in the structure file.
    Also BLOCK when there is nothing to compare, since then nothing was
    ever actually checked (resolve_ligands' else-branch adopts whatever it
    inferred, unverified).
    """

    if not declared:
        return BLOCK, "no declared ligand smiles; inference adopted unchecked"
    if not candidates:
        return BLOCK, "no inferred structure smiles to compare against"

    verdicts, notes = [], []

    for num, smiles in enumerate(declared):
        result = best_comparison(smiles, candidates)
        if result is None:
            verdicts.append(BLOCK)
            notes.append(f"ligand[{num}] unparseable")
            continue

        if result["exact_match"]:
            verdicts.append(PASS)
            continue

        # An absent InChI /c layer is a failed comparison, not a verdict.
        # The old code could not tell the two apart -- same_connectivity is
        # `conn1 == conn2 and conn1 != ""`, so two empty layers reported as
        # "different molecules" -- and said so in the record.
        if not result["inchi_available"]:
            verdicts.append(BLOCK)
            notes.append(
                f"ligand[{num}] unverifiable: no inchi connectivity layer"
            )
            continue

        if result["same_connectivity"]:
            verdicts.append(FLAG)
            notes.append(
                f"ligand[{num}] "
                + (", ".join(result["differences"]) or "not exact")
            )
            continue

        # Connectivity differs, but every atom is present and only the bond
        # graph was split -- see compare_smiles.largest_fragment(). The
        # declared molecule IS the one in the structure file, so BLOCK's
        # premise does not hold. FLAG keeps it in the record for the
        # contributor report without withholding the bundle.
        if result["fragment_artifact"]:
            verdicts.append(FLAG)
            notes.append(
                f"ligand[{num}] "
                + (", ".join(result["differences"]) or "fragmented")
            )
            continue

        # A real mismatch. Report the quantity the verdict was computed
        # from: naming the gross formulas alone printed the SAME string on
        # both sides whenever the difference was an isomer or a broken
        # bond, which is how 1yq7 and 4dhm came to read
        # "connectivity (C7H11NO7P2 vs C7H11NO7P2)".
        verdicts.append(BLOCK)
        if (
            not result["same_heavy_atoms"]
            and result["connectivity1"] == result["connectivity2"]
        ):
            # The same bond graph with a different element somewhere in it:
            # a chloro- declared for a fluoro-, a pyridine for a benzene.
            notes.append(
                f"ligand[{num}] elements differ, "
                f"{result['heavy_atoms1']} vs {result['heavy_atoms2']}"
            )
        elif result["same_gross_formula"]:
            notes.append(
                f"ligand[{num}] connectivity differs, formula matches "
                f"{result['formula1']} (isomer or rearrangement)"
            )
        else:
            notes.append(
                f"ligand[{num}] connectivity differs, formula "
                f"{result['formula1']} vs {result['formula2']}"
            )

    if structure_path and os.path.isfile(structure_path):
        bad = element_column_disagreements(structure_path)
        if bad:
            verdicts.append(FLAG)
            notes.append("element column: " + " ".join(bad[:5]))

    detail = " ".join(" ".join(notes).split())[:300]
    return worst(verdicts), detail
