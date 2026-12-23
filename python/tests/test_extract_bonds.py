"""Tests for extract_bonds.py

Each case is one met on 2026-11-02 in a 40-simulation sample of the corpus
(work/psf-writer-2026-11-02 on Ken's laptop): BIOVIA's "!NBONDS" psf
header, full.pdb holding fewer atoms than the topology and in another
order, gmx trjconv's 1HD1-style hydrogen names, the bonds a plain vdW
guess misses (S-S, C-Br), the false S-H contact the heavy-only radii avoid,
MISATO's prmtop named .top, and a .top whose includes were not uploaded.
"""

import json
import os
import sys

import pytest

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import extract_bonds as eb  # noqa: E402


# --------------------------------------------------
def pdb_text(atoms, box=None):
    """atoms: (name, resname, resid, element, x, y, z)"""

    lines = []
    if box:
        lines.append(
            f"CRYST1{box:9.3f}{box:9.3f}{box:9.3f}  90.00  90.00  90.00 P 1"
        )
    for k, (name, resname, resid, element, x, y, z) in enumerate(atoms, 1):
        field = f" {name:<3}" if len(name) < 4 else name
        lines.append(
            f"ATOM  {k:5d} {field} {resname:<4}A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def psf_text(atoms, bonds, header="!NBOND: bonds"):
    """atoms: (segid, resid, resname, name); bonds 1-based"""

    lines = [
        "PSF EXT",
        "",
        "         1 !NTITLE",
        "* test",
        "",
        f"{len(atoms):10d} !NATOM",
    ]
    for k, (seg, resid, resname, name) in enumerate(atoms, 1):
        lines.append(
            f"{k:10d} {seg:<8} {resid:<8} {resname:<8} {name:<8} "
            f"X        0.000000       12.0110           0"
        )
    lines += ["", f"{len(bonds):10d} {header}"]
    flat = [str(i) for b in bonds for i in b]
    for k in range(0, len(flat), 8):
        lines.append(" ".join(f"{x:>10}" for x in flat[k : k + 8]))
    lines += ["", "         0 !NTHETA: angles", ""]
    return "\n".join(lines) + "\n"


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


# A tiny system: ethanol-like residue LIG (C1-C2-O1 + H on O1),
# a water, and a sodium ion.
LIG = [
    ("C1", "LIG", 1, "C", 0.0, 0.0, 0.0),
    ("C2", "LIG", 1, "C", 1.52, 0.0, 0.0),
    ("O1", "LIG", 1, "O", 2.0, 1.35, 0.0),
    ("HO1", "LIG", 1, "H", 2.95, 1.35, 0.0),
]
NA = [("NA", "NA", 3, "NA", 6.0, 6.0, 6.0)]
WATER_PSF = [
    ("W", "2", "TIP3", "OH2"),
    ("W", "2", "TIP3", "H1"),
    ("W", "2", "TIP3", "H2"),
]


# --------------------------------------------------
def test_atom_key_turns_trjconv_hydrogen_names_back():
    assert eb.atom_key("1HD1") == "HD11"
    assert eb.atom_key("HD11") == "HD11"
    assert eb.atom_key(" CA ") == "CA"
    assert eb.atom_key("C1234") == "C123"


# --------------------------------------------------
def test_source_ranking_prefers_tpr_and_sniffs_prmtop(tmp_path):
    tpr = write(tmp_path, "md.tpr", "x")
    psf = write(tmp_path, "sys.psf", "x")
    misato = write(tmp_path, "production.top", "%VERSION  VERSION_STAMP\n")
    gmx = write(tmp_path, "topol.top", "[ defaults ]\n")
    other = write(tmp_path, "notes.txt", "x")
    ranked = eb.rank_sources([gmx, other, misato, psf, tpr])
    assert ranked == [
        ("tpr", tpr),
        ("psf", psf),
        ("prmtop", misato),
        ("top", gmx),
    ]


# --------------------------------------------------
@pytest.mark.parametrize("header", ["!NBOND: bonds", "!NBONDS"])
def test_psf_bonds_under_either_header(tmp_path, header):
    atoms = [("A", "1", "LIG", n) for n in ("C1", "C2", "O1", "HO1")]
    psf = write(
        tmp_path, "a.psf", psf_text(atoms, [(1, 2), (2, 3), (3, 4)], header)
    )
    top = eb.read_psf(psf)
    assert top.num_atoms == 4
    assert top.bonds == [(0, 1), (1, 2), (2, 3)]
    assert [r.name for r in top.residues] == ["LIG"]


# --------------------------------------------------
def test_psf_that_lists_too_few_bonds_is_refused(tmp_path):
    atoms = [("A", "1", "LIG", n) for n in ("C1", "C2")]
    text = psf_text(atoms, [(1, 2)]).replace(
        "         1 !NBOND", "         2 !NBOND"
    )
    with pytest.raises(ValueError, match="states 2 bonds"):
        eb.read_psf(write(tmp_path, "a.psf", text))


# --------------------------------------------------
def test_topology_bonds_map_onto_a_stripped_reordered_pdb(tmp_path):
    """The topology holds LIG, a water, then the ion; the pdb has no water
    and its LIG atoms in another order (as MISATO's do)."""

    top_atoms = (
        [("A", "1", "LIG", n) for n in ("C1", "C2", "O1", "HO1")]
        + WATER_PSF
        + [("I", "3", "NA", "NA")]
    )
    bonds = [(1, 2), (2, 3), (3, 4), (5, 6), (5, 7), (6, 7)]
    psf = write(tmp_path, "sys.psf", psf_text(top_atoms, bonds))
    reordered = [LIG[2], LIG[0], LIG[3], LIG[1]]  # O1, C1, HO1, C2
    pdb = write(tmp_path, "full.pdb", pdb_text(reordered + NA))

    result = eb.extract(pdb, [psf])
    assert result.source == "psf"
    assert result.num_atoms == 5
    # C1-C2, C2-O1, O1-HO1 in the pdb's order: O1=0, C1=1, HO1=2, C2=3
    assert result.bonds == [(0, 2), (0, 3), (1, 3)]
    assert result.dropped == {"TIP3": 1}
    assert (result.guess_missing, result.guess_extra) == (0, 0)
    assert result.warnings == []


# --------------------------------------------------
def test_a_source_that_does_not_map_falls_through_to_the_guess(tmp_path):
    other = [("A", "1", "ALA", n) for n in ("N", "CA", "C", "O")]
    psf = write(
        tmp_path, "other.psf", psf_text(other, [(1, 2), (2, 3), (3, 4)])
    )
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG + NA))

    result = eb.extract(pdb, [psf])
    assert result.source == "guessed"
    assert result.bonds == [(0, 1), (1, 2), (2, 3)]
    assert any("other.psf not used" in w for w in result.warnings)


# --------------------------------------------------
def test_a_gromacs_top_with_missing_includes_falls_through(tmp_path):
    top = write(
        tmp_path,
        "topol.top",
        '#include "charmm36m.ff/forcefield.itp"\n[ system ]\nx\n'
        "[ molecules ]\nLIG 1\n",
    )
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG))
    result = eb.extract(pdb, [top])
    assert result.source == "guessed"
    assert any("topol.top not used" in w for w in result.warnings)


# --------------------------------------------------
def test_guess_takes_disulfides_and_c_br_but_not_ions_or_h_h(tmp_path):
    atoms = [
        ("SG", "CYS", 1, "S", 0.0, 0.0, 0.0),
        ("SG", "CYS", 2, "S", 2.10, 0.0, 0.0),  # S-S 2.10: a bond
        ("C8", "LIG", 3, "C", 0.0, 5.0, 0.0),
        ("BR1", "LIG", 3, "BR", 1.98, 5.0, 0.0),  # C-Br 1.98: a bond
        ("S2", "LI2", 4, "S", 0.0, 10.0, 0.0),
        ("H5", "LI2", 4, "H", 1.70, 10.0, 0.0),  # S-H 1.70: a contact
        ("O", "WAT", 5, "O", 0.0, 15.0, 0.0),
        ("NA", "NA", 6, "NA", 2.30, 15.0, 0.0),  # Na-O 2.30: an ion
        ("H1", "WAT", 7, "H", 0.0, 20.0, 0.0),
        ("H2", "WAT", 7, "H", 0.75, 20.0, 0.0),  # H-H: never
    ]
    pdb = write(tmp_path, "full.pdb", pdb_text(atoms))
    result = eb.extract(pdb, [])
    assert result.source == "guessed"
    assert result.bonds == [(0, 1), (2, 3)]


# --------------------------------------------------
def test_guess_bonds_across_the_periodic_boundary(tmp_path):
    atoms = [
        ("C1", "LIG", 1, "C", 0.2, 5.0, 5.0),
        ("C2", "LIG", 1, "C", 18.7, 5.0, 5.0),
    ]  # 1.5 A apart through x
    pdb = write(tmp_path, "full.pdb", pdb_text(atoms, box=20.0))
    assert eb.extract(pdb, []).bonds == [(0, 1)]


# --------------------------------------------------
def test_element_falls_back_to_the_atom_name():
    assert eb.element_of("  ", "CL1") == "CL"
    assert eb.element_of("", "1HD1") == "H"
    assert eb.element_of(" N", "N") == "N"


# --------------------------------------------------
def test_main_writes_serials_and_summary(tmp_path, monkeypatch, capsys):
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG))
    out, js = str(tmp_path / "bonds.tsv"), str(tmp_path / "bonds.json")
    monkeypatch.setattr(
        sys, "argv", ["extract_bonds.py", "-p", pdb, "-o", out, "-s", js]
    )
    eb.main()
    assert open(out).read() == "1\t2\n2\t3\n3\t4\n"
    summary = json.load(open(js))
    assert summary["source"] == "guessed"
    assert summary["num_bonds"] == 3
    assert "3 bonds for 4 atoms" in capsys.readouterr().out


# --------------------------------------------------
# Atoms from the per-atom table + frame 1 of the .xtc (mdrepo-rs#141)


def table_text(atoms, residue_index=None):
    """atom_table.py's text. atoms: (name, resname, resid, element, x, y,
    z); residue_index per atom (default: a new one at each change of
    resid or resname)"""

    import atom_table

    lines = [
        atom_table.MAGIC,
        "# elements: mass",
        "\t".join(atom_table.COLUMNS),
    ]
    prev, ri = None, 0
    for k, (name, resname, resid, element, *_xyz) in enumerate(atoms, 1):
        if residue_index is None:
            if (resid, resname) != prev:
                ri += 1
                prev = (resid, resname)
        else:
            ri = residue_index[k - 1]
        lines.append(
            f"{k}\t{k}\t{name}\t{resname}\t{resid}\t\t{ri}\tA\t\t1\t"
            f"{element}\t0\t0\t1"
        )
    return "\n".join(lines) + "\n"


def write_xtc(path, atoms, box=None):
    """One frame of the atoms' coordinates (A); a cubic box, or none"""

    import MDAnalysis as mda
    import numpy as np

    u = mda.Universe.empty(len(atoms), trajectory=True)
    u.atoms.positions = np.array([a[4:7] for a in atoms], dtype=np.float32)
    u.dimensions = (
        [box, box, box, 90, 90, 90] if box else [0, 0, 0, 90, 90, 90]
    )
    with mda.Writer(str(path), len(atoms)) as w:
        w.write(u.atoms)
    return str(path)


def tables(tmp_path, atoms, box=None, residue_index=None, xtc_atoms=None):
    """full.atoms.tsv and full.xtc for `atoms`"""

    tsv = write(tmp_path, "full.atoms.tsv", table_text(atoms, residue_index))
    xtc = write_xtc(tmp_path / "full.xtc", xtc_atoms or atoms, box)
    return tsv, xtc


# --------------------------------------------------
def test_tables_give_the_same_bonds_as_the_pdb(tmp_path):
    top_atoms = (
        [("A", "1", "LIG", n) for n in ("C1", "C2", "O1", "HO1")]
        + WATER_PSF
        + [("I", "3", "NA", "NA")]
    )
    bonds = [(1, 2), (2, 3), (3, 4), (5, 6), (5, 7), (6, 7)]
    psf = write(tmp_path, "sys.psf", psf_text(top_atoms, bonds))
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG + NA))
    tsv, xtc = tables(tmp_path, LIG + NA)

    a, b = eb.extract(pdb, [psf]), eb.extract_tables(tsv, xtc, [psf])
    assert (b.source, b.source_file, b.bonds) == ("psf", "sys.psf", a.bonds)
    assert (b.num_atoms, b.dropped, b.warnings) == (5, {"TIP3": 1}, [])
    assert (b.guess_missing, b.guess_extra) == (0, 0)
    assert (a.atoms_from, b.atoms_from) == (
        "full.pdb",
        "full.atoms.tsv + full.xtc",
    )


# --------------------------------------------------
def test_a_long_table_name_maps_as_the_pdbs_cut_one_does(tmp_path):
    """The topology's 5-letter name, whole in the table and cut to four in
    the pdb: both map (names are matched on four characters)"""

    lig = [("C1ABC", "LIG", 1, "C", 0.0, 0.0, 0.0), LIG[1], LIG[2], LIG[3]]
    top_atoms = [("A", "1", "LIG", n) for n in ("C1ABC", "C2", "O1", "HO1")]
    psf = write(
        tmp_path, "sys.psf", psf_text(top_atoms, [(1, 2), (2, 3), (3, 4)])
    )
    cut = [("C1AB",) + lig[0][1:]] + lig[1:]
    pdb = write(tmp_path, "full.pdb", pdb_text(cut))
    tsv, xtc = tables(tmp_path, lig)

    a, b = eb.extract(pdb, [psf]), eb.extract_tables(tsv, xtc, [psf])
    assert (a.source, b.source) == ("psf", "psf")
    assert a.bonds == b.bonds == [(0, 1), (1, 2), (2, 3)]


# --------------------------------------------------
def test_residue_index_tells_apart_two_residues_with_one_number(tmp_path):
    """Two LIG residues both numbered 1 (as past a wrap): the table's
    residue_index keeps them two residues, which map onto the topology's
    two"""

    second = [(n, r, 1, e, x, y + 10.0, z) for n, r, _, e, x, y, z in LIG]
    atoms = LIG + second
    names = ("C1", "C2", "O1", "HO1")
    top_atoms = [("A", "1", "LIG", n) for n in names] + [
        ("A", "2", "LIG", n) for n in names
    ]
    bonds = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8)]
    psf = write(tmp_path, "sys.psf", psf_text(top_atoms, bonds))
    tsv, xtc = tables(tmp_path, atoms, residue_index=[1] * 4 + [2] * 4)

    b = eb.extract_tables(tsv, xtc, [psf])
    assert b.source == "psf"
    assert b.bonds == [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]


# --------------------------------------------------
def test_table_elements_upper_case_and_a_blank_one_from_the_name(tmp_path):
    atoms = [
        ("NA", "NA", 1, "Na", 0.0, 0.0, 0.0),
        ("CL1", "LIG", 2, "", 5.0, 0.0, 0.0),
        ("XX", "LIG", 2, "N", 6.4, 0.0, 0.0),
    ]
    tsv, xtc = tables(tmp_path, atoms)
    got, residues, box = eb.read_table_atoms(tsv, xtc)
    assert [a.element for a in got] == ["NA", "CL", "N"]
    assert [(r.name, len(r.atoms)) for r in residues] == [
        ("NA", 1),
        ("LIG", 2),
    ]
    assert box is None  # the xtc has no box
    assert got[2].xyz == pytest.approx((6.4, 0.0, 0.0), abs=0.001)


# --------------------------------------------------
def test_the_xtc_box_is_used_for_the_guess(tmp_path):
    atoms = [
        ("C1", "LIG", 1, "C", 0.2, 5.0, 5.0),
        ("C2", "LIG", 1, "C", 18.7, 5.0, 5.0),
    ]  # 1.5 A apart through x
    tsv, xtc = tables(tmp_path, atoms, box=20.0)
    _, _, box = eb.read_table_atoms(tsv, xtc)
    assert list(box) == pytest.approx([20, 20, 20, 90, 90, 90])
    assert eb.extract_tables(tsv, xtc, []).bonds == [(0, 1)]
    # without the box they are 18.5 A apart
    (tmp_path / "nobox").mkdir()
    tsv, xtc = tables(tmp_path / "nobox", atoms)
    assert eb.extract_tables(tsv, xtc, []).bonds == []


# --------------------------------------------------
def test_a_long_bond_warning_names_the_xtc(tmp_path):
    top_atoms = [("A", "1", "LIG", n) for n in ("C1", "C2")]
    psf = write(tmp_path, "sys.psf", psf_text(top_atoms, [(1, 2)]))
    atoms = [LIG[0], ("C2", "LIG", 1, "C", 3.0, 0.0, 0.0)]
    tsv, xtc = tables(tmp_path, atoms)
    b = eb.extract_tables(tsv, xtc, [psf])
    assert b.long_bonds == 1
    assert any(
        w.endswith("longer than 2.2 A in full.xtc") for w in b.warnings
    )


# --------------------------------------------------
def test_table_and_xtc_atom_counts_must_agree(tmp_path):
    tsv, xtc = tables(tmp_path, LIG, xtc_atoms=LIG[:3])
    with pytest.raises(
        ValueError, match="full.xtc has 3 atoms, full.atoms.tsv 4"
    ):
        eb.read_table_atoms(tsv, xtc)


# --------------------------------------------------
def test_main_from_tables_writes_serials_and_summary(
    tmp_path, monkeypatch, capsys
):
    tsv, xtc = tables(tmp_path, LIG)
    out, js = str(tmp_path / "bonds.tsv"), str(tmp_path / "bonds.json")
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_bonds.py", "-a", tsv, "-x", xtc, "-o", out, "-s", js],
    )
    eb.main()
    assert open(out).read() == "1\t2\n2\t3\n3\t4\n"
    summary = json.load(open(js))
    assert summary["atoms_from"] == "full.atoms.tsv + full.xtc"
    assert summary["num_bonds"] == 3
    assert "3 bonds for 4 atoms" in capsys.readouterr().out


# --------------------------------------------------
@pytest.mark.parametrize(
    "flags, message",
    [
        ([], "give --pdb, or --atoms and --xtc"),
        (
            ["-p", "PDB", "-a", "TSV", "-x", "XTC"],
            "give --pdb, or --atoms and --xtc",
        ),
        (["-a", "TSV"], "--atoms and --xtc go together"),
        (["-x", "XTC"], "--atoms and --xtc go together"),
        (["-a", "TSV", "-x", "MISSING"], "No such file"),
    ],
)
def test_the_atoms_come_from_one_place(
    tmp_path, monkeypatch, capsys, flags, message
):
    tsv, xtc = tables(tmp_path, LIG)
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG))
    sub = {
        "PDB": pdb,
        "TSV": tsv,
        "XTC": xtc,
        "MISSING": str(tmp_path / "no.xtc"),
    }
    argv = [sub.get(f, f) for f in flags]
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_bonds.py", *argv, "-o", "o.tsv", "-s", "s.json"],
    )
    with pytest.raises(SystemExit):
        eb.get_args()
    assert message in capsys.readouterr().err


# --------------------------------------------------
# Hydrogens the pdb lacks (--hydrogens)


@pytest.mark.parametrize(
    "atoms, want",
    [
        # MISATO's glutathione: NH3 is N 7.962 and so on, no hydrogens left
        (
            [
                ("N", 7.962, 0),
                ("C", 9.994, 0),
                ("C", 12.01, 0),
                ("O", 16.0, 0),
            ],
            [3, 1, 0, 0],
        ),
        # every hydrogen is there: nothing is missing
        ([("C", 5.962, 3), ("C", 7.978, 2)], [0, 0]),
        # some are there
        ([("C", 5.962, 0), ("N", 11.994, 1)], [3, 0]),
        # not repartitioned, with and without hydrogens
        ([("C", 12.01, 0), ("O", 16.0, 0)], [0, 0]),
        ([("C", 12.011, 3), ("O", 15.999, 1)], [0, 0]),
        # united atoms are heavier than the element
        ([("C", 15.035, 0), ("C", 14.027, 0)], [0, 0]),
        # another repartitioning (4 amu): not a whole number of ours
        ([("C", 3.035, 0), ("C", 12.011, 0)], [0, 0]),
        # an element with no hydrogens is not looked at
        ([("CL", 35.45, 0), ("C", 9.994, 0)], [0, 1]),
        # massless
        ([("C", 0.0, 0)], [0]),
        ([], []),
    ],
)
def test_repartitioned_hydrogens(atoms, want):
    assert eb.repartitioned_hydrogens(atoms) == want


def left_out(names, masses, bonds, kept):
    """hydrogens_left_out for one residue, of which the pdb keeps `kept`"""
    top = eb.Topology(
        len(names),
        [eb.Residue("LIG", list(enumerate(names)))],
        bonds,
        masses,
    )
    atoms = [
        eb.PdbAtom(names[t], "LIG", names[t][0], (0.0, 0.0, 0.0))
        for t in kept
    ]
    residues = [
        eb.Residue("LIG", [(p, names[t]) for p, t in enumerate(kept)])
    ]
    return eb.hydrogens_left_out(top, dict(enumerate(kept)), residues, atoms)


METHANOL = ["H1", "C1", "H2", "H3", "O1", "HO1"]
METHANOL_BONDS = [(1, 0), (1, 2), (3, 1), (1, 4), (4, 5)]


def test_hydrogens_the_pdb_dropped_are_counted():
    masses = [1.008, 12.01, 1.008, 1.008, 16.0, 1.008]
    assert left_out(METHANOL, masses, METHANOL_BONDS, [1, 4]) == {0: 3, 1: 1}
    # repartitioned, with the hydrogens still in the topology: once each
    masses = [3.024, 5.962, 3.024, 3.024, 13.984, 3.024]
    assert left_out(METHANOL, masses, METHANOL_BONDS, [1, 4]) == {0: 3, 1: 1}
    # a polar hydrogen kept
    assert left_out(METHANOL, masses, METHANOL_BONDS, [1, 4, 5]) == {0: 3}
    # all kept
    assert left_out(METHANOL, masses, METHANOL_BONDS, range(6)) == {}


def test_a_united_atom_residue_gives_none():
    """Its polar hydrogen can be counted and its methyl's cannot"""
    names, bonds = ["C1", "O1", "HO1"], [(0, 1), (1, 2)]
    assert left_out(names, [15.035, 15.999, 1.008], bonds, [0, 1]) == {}


def test_no_masses_no_hydrogens():
    assert left_out(METHANOL, [], METHANOL_BONDS, [1, 4]) == {}


def test_a_heavy_atom_named_like_hydrogen_is_not_one():
    assert left_out(["HG1", "C1"], [200.59, 12.01], [(0, 1)], [1]) == {}


def test_main_writes_the_hydrogens(tmp_path, monkeypatch, capsys):
    """A psf with repartitioned masses and no hydrogens, end to end"""
    pdb = write(tmp_path, "full.pdb", pdb_text(LIG[:3]))
    text = psf_text(
        [("A", "1", "LIG", n) for n in ("C1", "C2", "O1")], [(1, 2), (2, 3)]
    )
    for mass in ("5.9620", "7.9780", "13.9840"):
        text = text.replace("12.0110", mass, 1)
    psf = write(tmp_path, "system.psf", text)
    out, summary, hydrogens = (
        str(tmp_path / n) for n in ("b.tsv", "b.json", "h.tsv")
    )
    argv = [
        "extract_bonds.py",
        "-p",
        pdb,
        "-t",
        psf,
        "-o",
        out,
        "-s",
        summary,
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--hydrogens", hydrogens])
    eb.main()
    assert open(hydrogens).read() == "1\t3\n2\t2\n3\t1\n"
    assert json.load(open(summary))["hydrogens_left_out"] == 6

    # Without a topology the file is there and empty
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "-p", pdb, "-o", out, "-s", summary, "--hydrogens", hydrogens],
    )
    eb.main()
    assert open(hydrogens).read() == ""
