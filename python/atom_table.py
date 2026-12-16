"""
Purpose: Write a per-atom table from the topology, beside full.pdb

mdrepo-rs#141 part 2: mdr-process builds full.mmcif and full.psf from
full.pdb today, so everything a PDB cannot hold is lost before the mmCIF is
written: atom serials past 99,999, residue numbers past 9,999, names longer
than four characters, five-letter residue codes, coordinates too wide for
their columns. The fix is to take each atom's identity from the topology and
its coordinates from frame 1 of full.xtc, never from the PDB.

This module writes the first half: one row per atom of full.xtc (and of
minimal.xtc and minimal_lipid.xtc), in their order, from the topology the
processing script reads: ParmEd for a prmtop or psf, MDAnalysis for a GROMACS
.tpr. Nothing reads the table yet. Each table
is checked against the PDB cpptraj or gmx wrote for the same atoms, so that a
difference in count, order or names shows up in the log before anything
depends on the table.

Format (tab-separated, UTF-8). Lines starting with "#" are comments; the
first is "# mdrepo atoms v1", then "# elements: <source>". Then one header
line and one line per atom:

  index          1-based, in the order of the atoms of the matching .xtc
  full_index     1-based index of the same atom in full.atoms.tsv
  name           atom name, as the topology gives it (no length limit)
  resname        residue name, as the topology gives it
  resnum         residue number, as the topology gives it (no wrap); from
                 a .tpr, as gmx writes it (one-residue molecules numbered
                 on, see tpr_residues)
  icode          insertion code, often empty
  residue_index  1-based running residue count over the table; tells apart
                 two residues that share a number
  chain          the topology's chain ID, often empty
  segid          the topology's segment ID (CHARMM), often empty; always
                 empty from a .tpr, which has none
  molecule       1-based, numbered in order of each molecule's first atom:
                 the .tpr's own molecules, else connected components over
                 the topology's bonds
  element        element symbol, empty for a virtual site or when unknown
  formal_charge  integer; nonzero only for a single-atom ion
  charge         partial charge from the topology, e
  mass           mass from the topology, Da

Elements come from the topology's masses and bonds (psf_elements, which
undoes hydrogen mass repartitioning). When those cannot settle an element
(a coarse-grained bead, say), every element comes from the atomic numbers
the topology states, an Amber prmtop's ATOMIC_NUMBER or a .tpr's
("topology"), or, without them, every element is left empty ("none"); the
second comment line says which, and why. ParmEd's own
guess from the mass is never used: it makes a 131.19 Da bead xenon.
"""

import os
import re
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
    elements: (
        str  # where the elements came from: "mass", "topology" or "none"
    )
    note: str  # why not "mass", else ""


class Topology(NamedTuple):
    """What the table needs from a topology, one entry per atom (bonds and
    molecules aside), whichever library read it."""

    names: list[str]
    resnames: list[str]
    resnums: list[int]
    icodes: list[str]
    residues: list[int]  # 0-based running residue index
    chains: list[str]
    segids: list[str]
    charges: list[float]
    masses: list[float]
    bonds: list[tuple[int, int]]  # 0-based atom pairs
    molecules: Optional[list[int]]  # None: connected components of `bonds`
    stated_elements: Optional[list[str]]  # None: the topology states none


# --------------------------------------------------
def components(n: int, bonds) -> list[int]:
    """Each of `n` atoms' molecule: 1-based connected component over the
    0-based `bonds`, numbered in order of the component's first atom."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in bonds:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return renumber([find(i) for i in range(n)])


def renumber(keys) -> list[int]:
    """1-based numbers for `keys`, in order of each key's first appearance."""
    number: dict = {}
    out = []
    for k in keys:
        if k not in number:
            number[k] = len(number) + 1
        out.append(number[k])
    return out


def molecules(structure) -> list[int]:
    """A ParmEd structure's molecules (see `components`)."""
    return components(
        len(structure.atoms),
        [(b.atom1.idx, b.atom2.idx) for b in structure.bonds],
    )


def parmed_element(atom) -> str:
    """ParmEd's element for an atom, empty for an extra point or unknown."""
    z = atom.atomic_number
    if not z or z < 1:
        return ""
    symbol = pmd.periodic_table.Element[z]
    return "" if symbol in ("EP", "LP") else symbol


def states_atomic_numbers(structure) -> bool:
    """Whether the topology itself gives atomic numbers (an Amber prmtop's
    ATOMIC_NUMBER section). Elsewhere ParmEd guesses them from the mass,
    which for a coarse-grained bead of 131.19 Da gives xenon."""
    data = getattr(structure, "parm_data", None)
    if not data or "ATOMIC_NUMBER" not in data:
        return False
    return all(z > 0 for z in data["ATOMIC_NUMBER"])


def residue_numbers(structure) -> list[int]:
    """Each atom's residue number. ParmEd numbers an Amber prmtop's residues
    from 0 (their position) unless it has a RESIDUE_NUMBER section, while
    cpptraj writes them from 1 in full.pdb, so such a prmtop is numbered
    from 1 here too (mdrepo-rs#141)."""
    parm_data = getattr(structure, "parm_data", None)
    if parm_data is not None and "RESIDUE_NUMBER" not in parm_data:
        return [a.residue.idx + 1 for a in structure.atoms]
    return [int(a.residue.number) for a in structure.atoms]


def from_parmed(structure) -> Topology:
    """A ParmEd structure (prmtop, psf) as a Topology."""
    atoms = structure.atoms
    stated = (
        [parmed_element(a) for a in atoms]
        if states_atomic_numbers(structure)
        else None
    )
    return Topology(
        names=[a.name for a in atoms],
        resnames=[a.residue.name for a in atoms],
        resnums=residue_numbers(structure),
        icodes=[(a.residue.insertion_code or "").strip() for a in atoms],
        residues=[a.residue.idx for a in atoms],
        chains=[(a.residue.chain or "").strip() for a in atoms],
        segids=[
            (getattr(a.residue, "segid", "") or "").strip() for a in atoms
        ],
        charges=[float(a.charge) for a in atoms],
        masses=[float(a.mass) for a in atoms],
        bonds=[(b.atom1.idx, b.atom2.idx) for b in structure.bonds],
        molecules=None,
        stated_elements=stated,
    )


def _text(values, n) -> list[str]:
    return (
        [str(v).strip() for v in values] if values is not None else [""] * n
    )


CHAIN_MOLTYPE = re.compile(r"_chain_([A-Za-z0-9])$")


def chain_of_moltype(moltype: str) -> str:
    """The chain ID pdb2gmx puts in a molecule type's name (Protein_chain_A,
    DNA_chain_B, Ion_chain_C, ...), else empty. MDAnalysis's chainIDs take
    any other molecule type's whole name ("SOL") as the chain."""
    m = CHAIN_MOLTYPE.search(moltype)
    return m.group(1) if m else ""


class TprResidue(NamedTuple):
    """A residue's number and insertion code as a .tpr states them."""

    number: int
    icode: str


def _icode(value) -> str:
    """A .tpr's insertion code (a byte, or a 4-byte int before tpx 119) as
    text: empty for blank or NUL."""
    c = chr(value) if isinstance(value, int) else str(value)
    return c.strip().strip("\0")


def read_tpr(path: str):
    """Read a .tpr with MDAnalysis, keeping what its reader throws away.

    A .tpr states each residue's number and insertion code (pdb2gmx keeps
    the submitted structure's, e.g. 33, 598 or -11), and gmx writes them in
    full.pdb. MDAnalysis's reader (do_resinfo) reads both and drops them,
    then numbers residues 1..N. Here do_resinfo is swapped, only while this
    file is read, for one that keeps them, and each residue of the Universe
    is matched to its molecule type's list by position in its molecule.
    MDAnalysis reads the topology twice (topology, then coordinates), so
    each read starts over.

    Returns (universe, residues): one TprResidue per residue of
    u.residues. Raises ValueError when the residues cannot be matched, or
    the .tpr is too old (tpx < 63) to state them."""
    import MDAnalysis as mda
    from MDAnalysis.topology.tpr import utils

    real = (utils.do_mtop, utils.do_moltype, utils.do_resinfo)
    pending: list = []  # residues of the molecule type being read
    by_moltype: dict[str, Optional[list[TprResidue]]] = {}

    def do_mtop(*args, **kw):
        pending.clear()
        by_moltype.clear()
        return real[0](*args, **kw)

    def do_resinfo(data, symtab, fver, nres):
        if fver < 63:
            pending.append(None)
            return real[2](data, symtab, fver, nres)
        resnames, kept = [], []
        for _ in range(nres):
            resnames.append(symtab[data.unpack_int()])
            number = data.unpack_int()
            kept.append(TprResidue(number, _icode(data.unpack_uchar())))
        pending.append(kept)
        return resnames

    def do_moltype(data, symtab, fver):
        moltype = real[1](data, symtab, fver)
        name = moltype.name.decode("utf-8")
        if name in by_moltype:
            raise ValueError(f"two molecule types named {name}")
        by_moltype[name] = pending.pop() if pending else None
        return moltype

    utils.do_mtop, utils.do_moltype, utils.do_resinfo = (
        do_mtop,
        do_moltype,
        do_resinfo,
    )
    try:
        u = mda.Universe(path)
    finally:
        utils.do_mtop, utils.do_moltype, utils.do_resinfo = real
    return u, tpr_residues(u, by_moltype)


def tpr_residues(u, by_moltype) -> list[TprResidue]:
    """Each residue of `u` as gmx numbers it when it writes the system out
    (full.pdb), from `by_moltype`: each molecule type's residues as the
    .tpr states them.

    A residue is the k-th residue of its molecule type, k its position in
    its own molecule. Then gmx's rule (gmx_mtop_finalize): unless the whole
    system is one molecule, every molecule type with one residue (water,
    ions, a ligand) is numbered in order, from one past the highest number
    any other molecule type states. So a ligand after a protein that ends
    at 307 is 308, and the water after it 309 on; with no other molecule
    type, or only negative numbers, they start at 1. (GMX_MAXRESRENUM,
    which changes this, is not followed.)"""
    stated = []
    seen: dict[int, int] = {}  # molecule number: its residues so far
    for r in u.residues:
        name = str(r.moltype)
        kept = by_moltype.get(name)
        if kept is None:
            raise ValueError(f"no residue numbers for molecule type {name}")
        k = seen.get(int(r.molnum), 0)
        seen[int(r.molnum)] = k + 1
        if k >= len(kept):
            raise ValueError(
                f"molecule type {name} states {len(kept)} residues, "
                f"molecule {int(r.molnum)} has more"
            )
        stated.append((name, kept[k]))
    if len(seen) <= 1:
        return [res for _, res in stated]
    renumbered = {n for n, _ in stated if len(by_moltype[n]) <= 1}
    kept_numbers = [res.number for n, res in stated if n not in renumbered]
    next_number = max([0, *kept_numbers]) + 1
    out = []
    for name, res in stated:
        if name in renumbered:
            res = TprResidue(next_number, res.icode)
            next_number += 1
        out.append(res)
    return out


def from_universe(u, residues: Optional[list[TprResidue]] = None) -> Topology:
    """An MDAnalysis Universe read from a GROMACS .tpr as a Topology.

    A .tpr has no segment IDs (MDAnalysis makes up seg_0_Protein_chain_A
    from the molecule type), so segid is left empty. Molecules are the
    .tpr's own (molnums): a rigid water is held by SETTLE, not bonds, so
    connected components would split it into three. Elements the .tpr
    states come from its atomic numbers; an atom with none (a virtual site,
    a coarse-grained bead) has an empty one. Residue numbers and insertion
    codes come from `residues` (read_tpr), one per residue of `u`; without
    them, from MDAnalysis, which numbers a .tpr's residues 1..N."""
    a = u.atoms
    n = len(a)
    if residues is not None and len(residues) != len(u.residues):
        raise ValueError(
            f"{len(residues)} residue numbers for {len(u.residues)} residues"
        )
    # chains: from the molecule type's name (chain_of_moltype)

    def attr(name):
        return getattr(a, name) if hasattr(a, name) else None

    try:
        bonds = [(int(i), int(j)) for i, j in u.bonds.indices]
    except Exception:
        bonds = []
    molnums = attr("molnums")
    elements = attr("elements")
    stated = None
    if elements is not None:
        stated = [
            (
                ""
                if not str(e).strip()
                or str(e).strip().upper() in ("X", "DUMMY")
                else str(e).strip().capitalize()
            )
            for e in elements
        ]
        if not any(stated):
            stated = None
    if residues is not None:
        resnums = [residues[i].number for i in a.resindices]
        icodes = [residues[i].icode for i in a.resindices]
    else:
        resnums = [int(r) for r in a.resids]
        icodes = _text(attr("icodes"), n)
    return Topology(
        names=_text(a.names, n),
        resnames=_text(a.resnames, n),
        resnums=resnums,
        icodes=icodes,
        residues=[int(r) for r in a.resindices],
        chains=[chain_of_moltype(m) for m in _text(attr("moltypes"), n)],
        segids=[""] * n,
        charges=[float(q) for q in a.charges],
        masses=[float(m) for m in a.masses],
        bonds=bonds,
        molecules=(
            renumber(int(m) for m in molnums) if molnums is not None else None
        ),
        stated_elements=stated,
    )


def settle(topo: Topology) -> tuple[list[str], list[int], str, str]:
    """Elements and formal charges for every atom, and where they came from:
    "mass", "topology" (its stated atomic numbers) or "none"."""
    n = len(topo.names)
    t = PSFAtoms(
        residue=[str(r) for r in topo.residues],
        name=list(topo.names),
        charge=list(topo.charges),
        mass=list(topo.masses),
        bonds=list(topo.bonds),
    )
    try:
        elements, formal, _, _ = settle_elements(t)
        return elements, formal, "mass", ""
    except ElementError as e:
        note = str(e)
    if topo.stated_elements is not None:
        return list(topo.stated_elements), [0] * n, "topology", note
    return [""] * n, [0] * n, "none", note


def full_table(topology) -> Table:
    """One row per atom of `topology` (a Topology, or a ParmEd structure),
    in its order."""
    topo = (
        topology if isinstance(topology, Topology) else from_parmed(topology)
    )
    elements, formal, source, note = settle(topo)
    n = len(topo.names)
    mol = topo.molecules or components(n, topo.bonds)
    residue_index = renumber(topo.residues)
    rows = [
        AtomRow(
            index=i + 1,
            full_index=i + 1,
            name=topo.names[i],
            resname=topo.resnames[i],
            resnum=topo.resnums[i],
            icode=topo.icodes[i],
            residue_index=residue_index[i],
            chain=topo.chains[i],
            segid=topo.segids[i],
            molecule=mol[i],
            element=elements[i],
            formal_charge=formal[i],
            charge=topo.charges[i],
            mass=topo.masses[i],
        )
        for i in range(n)
    ]
    return Table(rows, source, note)


def select(table: Table, keep) -> Table:
    """The rows whose `index` is in `keep` (1-based, any order), in table
    order, renumbered: index and residue_index restart at 1, full_index
    stays."""
    keep = set(keep)
    missing = keep - {r.index for r in table.rows}
    if missing:
        raise ValueError(
            f"{len(missing)} selected atom(s) not in the table, "
            f"first {min(missing)} of {len(table.rows)}"
        )
    kept = [r for r in table.rows if r.index in keep]
    residue = renumber(r.residue_index for r in kept)
    rows = [
        r._replace(index=i + 1, residue_index=residue[i])
        for i, r in enumerate(kept)
    ]
    return Table(rows, table.elements, table.note)


def subset(table: Table, strip_residues) -> Table:
    """The rows whose residue name is not in `strip_residues`, renumbered, as
    cpptraj's `strip :NAME,...` keeps them (keep_mask in the processing
    script makes the same choice for the .gro files)."""
    return select(
        table,
        [r.index for r in table.rows if r.resname not in strip_residues],
    )


# --------------------------------------------------
def read_ndx(path: str) -> list[tuple[str, list[int]]]:
    """The groups of a GROMACS index file, in order: (name, 1-based atom
    numbers)."""
    groups: list[tuple[str, list[int]]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                groups.append((line[1:-1].strip(), []))
            elif line and not line.startswith(";"):
                if not groups:
                    raise ValueError(f"{path}: atom numbers before any group")
                groups[-1][1].extend(int(w) for w in line.split())
    return groups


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
    topology, outdir: str, variants: dict
) -> dict[str, list[str]]:
    """Write `<prefix>.atoms.tsv` in `outdir` for each prefix in `variants`
    and compare each with `<prefix>.pdb` when that exists. A variant is None
    (every atom of `full`), a set of residue names to strip, or a list of
    1-based full-table atom numbers to keep (a GROMACS index group). The
    `full` variant may itself be a list, for a trajectory saved without its
    solvent; the others then count from its atoms. Returns the differences
    per prefix (empty lists when they agree)."""
    table = full_table(topology)
    full = variants.get("full")
    if isinstance(full, (list, tuple)):
        table = select(table, full)
        table = Table(
            [r._replace(full_index=r.index) for r in table.rows],
            table.elements,
            table.note,
        )
    found = {}
    for prefix, choice in variants.items():
        if prefix == "full" or choice is None:
            out = table
        elif isinstance(choice, (set, frozenset)):
            out = subset(table, choice)
        else:
            out = select(table, choice)
        write_table(out, os.path.join(outdir, f"{prefix}.atoms.tsv"))
        pdb = os.path.join(outdir, f"{prefix}.pdb")
        found[prefix] = differences(out, pdb) if os.path.isfile(pdb) else []
    return found


# --------------------------------------------------
def universe(xtc: str, table: Optional[str] = None):
    """An MDAnalysis Universe of `xtc` without a structure file (#141 part 3)

    With `table` (a full/minimal.atoms.tsv), its atoms carry the table's
    names, residue names and numbers, chains and segments, so selections
    such as "protein and name CA" work as they do on the PDB; without it,
    only the xtc's atom count, for code that needs nothing but coordinates.
    Raises ValueError when the table's atom count is not the xtc's.
    """
    import MDAnalysis as mda
    from MDAnalysis.coordinates.XTC import XTCReader

    with XTCReader(xtc) as reader:
        n_atoms = reader.n_atoms
    if table is None:
        u = mda.Universe.empty(n_atoms, trajectory=True)
    else:
        rows = read_table(table).rows
        if len(rows) != n_atoms:
            raise ValueError(
                f"{table} has {len(rows)} atoms and {xtc} {n_atoms}"
            )
        residues = sorted({r.residue_index for r in rows})
        index = {r: i for i, r in enumerate(residues)}
        first = {}
        for r in rows:
            first.setdefault(r.residue_index, r)
        segids = sorted({r.segid or r.chain for r in rows})
        seg_of = {s: i for i, s in enumerate(segids)}
        u = mda.Universe.empty(
            n_atoms,
            n_residues=len(residues),
            n_segments=len(segids),
            atom_resindex=[index[r.residue_index] for r in rows],
            residue_segindex=[
                seg_of[first[r].segid or first[r].chain] for r in residues
            ],
            trajectory=True,
        )
        u.add_TopologyAttr("names", [r.name for r in rows])
        u.add_TopologyAttr("resnames", [first[r].resname for r in residues])
        u.add_TopologyAttr("resids", [first[r].resnum for r in residues])
        u.add_TopologyAttr("icodes", [first[r].icode for r in residues])
        u.add_TopologyAttr("chainIDs", [r.chain for r in rows])
        u.add_TopologyAttr("segids", segids)
        u.add_TopologyAttr("elements", [r.element for r in rows])
        u.add_TopologyAttr("masses", [r.mass for r in rows])
    u.load_new(xtc)
    return u
