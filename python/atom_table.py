"""
Purpose: Write a per-atom table from the topology, beside full.pdb

mdrepo-rs#141 part 2: mdr-process builds full.mmcif and full.psf from
full.pdb today, so everything a PDB cannot hold is lost before the mmCIF is
written: atom serials past 99,999, residue numbers past 9,999, names longer
than four characters, five-letter residue codes, coordinates too wide for
their columns. The fix is to take each atom's identity from the topology and
its coordinates from frame 1 of full.xtc, never from the PDB.

This module writes the first half: one row per atom of full.xtc (and of
minimal.xtc and minimal_lipid.xtc), in their order, from the ParmEd structure
the processing script already loads. Nothing reads the table yet. Each table
is checked against the PDB cpptraj wrote for the same atoms, so that a
difference in count, order or names shows up in the log before anything
depends on the table.

Format (tab-separated, UTF-8). Lines starting with "#" are comments; the
first is "# mdrepo atoms v1", then "# elements: <source>". Then one header
line and one line per atom:

  index          1-based, in the order of the atoms of the matching .xtc
  full_index     1-based index of the same atom in full.atoms.tsv
  name           atom name, as the topology gives it (no length limit)
  resname        residue name, as the topology gives it
  resnum         residue number, as the topology gives it (no wrap)
  icode          insertion code, often empty
  residue_index  1-based running residue count over the table; tells apart
                 two residues that share a number
  chain          the topology's chain ID, often empty
  segid          the topology's segment ID (CHARMM), often empty
  molecule       1-based connected component over the topology's bonds,
                 numbered in order of each molecule's first atom
  element        element symbol, empty for a virtual site or when unknown
  formal_charge  integer; nonzero only for a single-atom ion
  charge         partial charge from the topology, e
  mass           mass from the topology, Da

Elements come from the topology's masses and bonds (psf_elements, which
undoes hydrogen mass repartitioning). When those cannot settle an element
(a coarse-grained bead, say), every element comes from the atomic numbers
an Amber prmtop states ("parmed"), or, without them, every element is left
empty ("none"); the second comment line says which, and why. ParmEd's own
guess from the mass is never used: it makes a 131.19 Da bead xenon.
"""

import os
from typing import NamedTuple, Optional

import parmed as pmd

from outputs import staged
from psf_elements import ElementError, PSFAtoms, settle_elements

MAGIC = "# mdrepo atoms v1"

COLUMNS = (
    "index",
    "full_index",
    "name",
    "resname",
    "resnum",
    "icode",
    "residue_index",
    "chain",
    "segid",
    "molecule",
    "element",
    "formal_charge",
    "charge",
    "mass",
)


class AtomRow(NamedTuple):
    index: int
    full_index: int
    name: str
    resname: str
    resnum: int
    icode: str
    residue_index: int
    chain: str
    segid: str
    molecule: int
    element: str
    formal_charge: int
    charge: float
    mass: float


class Table(NamedTuple):
    rows: list[AtomRow]
    elements: str  # where the elements came from: "mass", "parmed" or "none"
    note: str  # why not "mass", else ""


# --------------------------------------------------
def molecules(structure) -> list[int]:
    """Each atom's molecule: 1-based connected component over the bonds,
    numbered in order of the component's first atom."""
    n = len(structure.atoms)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for bond in structure.bonds:
        a, b = find(bond.atom1.idx), find(bond.atom2.idx)
        if a != b:
            parent[max(a, b)] = min(a, b)

    number: dict[int, int] = {}
    out = []
    for i in range(n):
        root = find(i)
        if root not in number:
            number[root] = len(number) + 1
        out.append(number[root])
    return out


def parmed_element(atom) -> str:
    """ParmEd's element for an atom, empty for an extra point or unknown."""
    z = atom.atomic_number
    if not z or z < 1:
        return ""
    symbol = pmd.periodic_table.Element[z]
    return "" if symbol in ("EP", "LP") else symbol


def settle(structure) -> tuple[list[str], list[int], str, str]:
    """Elements and formal charges for every atom, and where they came from."""
    atoms = structure.atoms
    t = PSFAtoms(
        residue=[str(a.residue.idx) for a in atoms],
        name=[a.name for a in atoms],
        charge=[float(a.charge) for a in atoms],
        mass=[float(a.mass) for a in atoms],
        bonds=[(b.atom1.idx, b.atom2.idx) for b in structure.bonds],
    )
    try:
        elements, formal, _, _ = settle_elements(t)
        return elements, formal, "mass", ""
    except ElementError as e:
        note = str(e)
    if states_atomic_numbers(structure):
        return (
            [parmed_element(a) for a in atoms],
            [0] * len(atoms),
            "parmed",
            note,
        )
    return [""] * len(atoms), [0] * len(atoms), "none", note


def states_atomic_numbers(structure) -> bool:
    """Whether the topology itself gives atomic numbers (an Amber prmtop's
    ATOMIC_NUMBER section). Elsewhere ParmEd guesses them from the mass,
    which for a coarse-grained bead of 131.19 Da gives xenon."""
    data = getattr(structure, "parm_data", None)
    if not data or "ATOMIC_NUMBER" not in data:
        return False
    return all(z > 0 for z in data["ATOMIC_NUMBER"])


def full_table(structure) -> Table:
    """One row per atom of `structure`, in its order."""
    elements, formal, source, note = settle(structure)
    mol = molecules(structure)
    rows = []
    for i, a in enumerate(structure.atoms):
        r = a.residue
        rows.append(
            AtomRow(
                index=i + 1,
                full_index=i + 1,
                name=a.name,
                resname=r.name,
                resnum=int(r.number),
                icode=(r.insertion_code or "").strip(),
                residue_index=r.idx + 1,
                chain=(r.chain or "").strip(),
                segid=(getattr(r, "segid", "") or "").strip(),
                molecule=mol[i],
                element=elements[i],
                formal_charge=formal[i],
                charge=float(a.charge),
                mass=float(a.mass),
            )
        )
    return Table(rows, source, note)


def subset(table: Table, strip_residues) -> Table:
    """The rows whose residue name is not in `strip_residues`, renumbered, as
    cpptraj's `strip :NAME,...` keeps them (keep_mask in the processing
    script makes the same choice for the .gro files)."""
    kept = [r for r in table.rows if r.resname not in strip_residues]
    residue_number: dict[int, int] = {}
    rows = []
    for i, r in enumerate(kept):
        if r.residue_index not in residue_number:
            residue_number[r.residue_index] = len(residue_number) + 1
        rows.append(
            r._replace(
                index=i + 1, residue_index=residue_number[r.residue_index]
            )
        )
    return Table(rows, table.elements, table.note)


# --------------------------------------------------
def _field(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value else "0"
    text = str(value)
    if "\t" in text or "\n" in text:
        raise ValueError(f"a tab or newline in a field: {text!r}")
    return text


def table_text(table: Table) -> str:
    source = table.elements
    if table.note:
        source += f" ({table.note})"
    lines = [MAGIC, f"# elements: {source}", "\t".join(COLUMNS)]
    for r in table.rows:
        lines.append("\t".join(_field(v) for v in r))
    return "\n".join(lines) + "\n"


def write_table(table: Table, path: str) -> None:
    """Write `table` to `path`; whole or not at all."""
    with staged(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(table_text(table))


def read_table(path: str) -> Table:
    """Read a table `write_table` wrote."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    if not lines or lines[0] != MAGIC:
        raise ValueError(f"{path} is not an mdrepo atoms table")
    elements, note = "", ""
    body = []
    for line in lines[1:]:
        if line.startswith("# elements: "):
            source = line[len("# elements: ") :]
            elements, _, rest = source.partition(" (")
            note = rest[:-1] if rest.endswith(")") else rest
        elif not line.startswith("#"):
            body.append(line)
    if not body or tuple(body[0].split("\t")) != COLUMNS:
        raise ValueError(f"{path}: unexpected header")
    rows = []
    for line in body[1:]:
        f = line.split("\t")
        if len(f) != len(COLUMNS):
            raise ValueError(f"{path}: {len(f)} fields, not {len(COLUMNS)}")
        rows.append(
            AtomRow(
                int(f[0]),
                int(f[1]),
                f[2],
                f[3],
                int(f[4]),
                f[5],
                int(f[6]),
                f[7],
                f[8],
                int(f[9]),
                f[10],
                int(f[11]),
                float(f[12]),
                float(f[13]),
            )
        )
    return Table(rows, elements, note)


# --------------------------------------------------
def pdb_names(path: str) -> list[tuple[str, str]]:
    """(atom name, residue name) of each ATOM/HETATM record of the first
    model of `path`, trimmed. Columns 13-16 and 17-21: cpptraj starts a
    four-letter residue name in column 17."""
    out = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")):
                out.append((line[12:16].strip(), line[16:21].strip()))
    return out


def _same(table_name: str, pdb_name: str) -> bool:
    """A PDB keeps at most four characters of a name."""
    a, b = table_name.upper(), pdb_name.upper()
    return a == b or (len(a) > 4 and a[:4] == b)


def differences(table: Table, pdb_path: str, limit: int = 5) -> list[str]:
    """How the table and the PDB disagree: the atom count, then up to
    `limit` atoms whose name or residue name differ. Empty when they agree."""
    pdb = pdb_names(pdb_path)
    out = []
    if len(pdb) != len(table.rows):
        out.append(
            f"{len(table.rows)} atoms in the table, {len(pdb)} in the PDB"
        )
    bad = 0
    for r, (name, resname) in zip(table.rows, pdb):
        if _same(r.name, name) and _same(r.resname, resname):
            continue
        bad += 1
        if bad <= limit:
            out.append(
                f"atom {r.index}: table {r.name}/{r.resname}, PDB {name}/{resname}"
            )
    if bad > limit:
        out.append(f"... {bad} atoms differ in all")
    return out


# --------------------------------------------------
def write_tables(
    structure, outdir: str, variants: dict[str, Optional[set]]
) -> dict[str, list[str]]:
    """Write `<prefix>.atoms.tsv` in `outdir` for each prefix in `variants`
    (None keeps every atom, else the residue names to strip), and compare
    each with `<prefix>.pdb` when that exists. Returns the differences per
    prefix (empty lists when they agree)."""
    full = full_table(structure)
    found = {}
    for prefix, strip in variants.items():
        table = full if strip is None else subset(full, strip)
        write_table(table, os.path.join(outdir, f"{prefix}.atoms.tsv"))
        pdb = os.path.join(outdir, f"{prefix}.pdb")
        found[prefix] = differences(table, pdb) if os.path.isfile(pdb) else []
    return found
