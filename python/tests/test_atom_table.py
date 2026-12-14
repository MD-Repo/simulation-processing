"""Tests for atom_table.py and its use in cpptraj_gmx_traj_manipulation.py

mdrepo-rs#141 part 2, step 1: a per-atom table from the topology (names,
residues, chains, molecules, elements, charges), one row per atom of
full.xtc / minimal.xtc, written beside full.pdb and checked against it.
Nothing reads the table yet; these tests pin its contents and format.
"""

import os
import shutil
import subprocess
import sys

import parmed as pmd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.dirname(HERE)
sys.path.insert(0, PYDIR)

import atom_table as t  # noqa: E402
import cpptraj_gmx_traj_manipulation as c  # noqa: E402

INPUTS = os.path.join(HERE, "inputs")
NOBOX = os.path.join(INPUTS, "nobox_dcd")
MM = os.path.join(INPUTS, "mmcif")
CHAMBER = os.path.join(INPUTS, "chamber.parm7")
SCRIPT = os.path.join(PYDIR, "cpptraj_gmx_traj_manipulation.py")

needs_cpptraj = pytest.mark.skipif(
    shutil.which("cpptraj") is None, reason="cpptraj not on PATH"
)


# --- building small structures ------------------------------------------------
def structure(residues, bonds=()):
    """A ParmEd Structure from [(resname, resnum, chain, segid, icode,
    [(name, mass, charge), ...]), ...] and 0-based atom index pairs."""
    s = pmd.Structure()
    for resname, resnum, chain, segid, icode, atoms in residues:
        for name, mass, charge in atoms:
            a = pmd.Atom(name=name, mass=mass, charge=charge)
            s.add_atom(
                a, resname, resnum, chain=chain, inscode=icode, segid=segid
            )
    s.atoms.claim()
    for i, j in bonds:
        s.bonds.append(pmd.Bond(s.atoms[i], s.atoms[j]))
    return s


def water(num, chain="", segid=""):
    return (
        "WAT",
        num,
        chain,
        segid,
        "",
        [("O", 15.999, -0.834), ("H1", 1.008, 0.417), ("H2", 1.008, 0.417)],
    )


def water_bonds(first):
    return [(first, first + 1), (first, first + 2)]


def ion(name, num, charge, mass):
    return (name, num, "", "", "", [(name, mass, charge)])


def peptide():
    """Two residues, one molecule: ALA (N CA C O) then GLY (N CA)."""
    res = [
        (
            "ALA",
            1,
            "A",
            "PROA",
            "",
            [
                ("N", 14.007, -0.4),
                ("CA", 12.011, 0.1),
                ("C", 12.011, 0.5),
                ("O", 15.999, -0.5),
            ],
        ),
        (
            "GLY",
            2,
            "A",
            "PROA",
            "",
            [("N", 14.007, -0.4), ("CA", 12.011, 0.1)],
        ),
    ]
    bonds = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]
    return res, bonds


def solvated():
    """peptide + 2 waters + Na+ + Cl-: 6 + 6 + 2 = 14 atoms."""
    res, bonds = peptide()
    res = res + [
        water(3),
        water(4),
        ion("NA", 5, 1.0, 22.99),
        ion("CL", 6, -1.0, 35.45),
    ]
    bonds = bonds + water_bonds(6) + water_bonds(9)
    return structure(res, bonds)


def pdb_line(serial, name, resname, resnum=1, chain="A", element=""):
    """One ATOM line; a name of four characters starts in column 13, shorter
    ones in column 14, like cpptraj."""
    field = name if len(name) >= 4 else f" {name:<3}"
    return (
        f"ATOM  {serial % 100000:5d} {field[:4]:<4}{resname[:4]:>4} {chain}"
        f"{resnum % 10000:4d}    {0:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00"
        f"          {element:>2}\n"
    )


def pdb_for(table, path, rename=None):
    """A PDB with the table's names, optionally renaming some atoms."""
    rename = rename or {}
    with open(path, "w") as fh:
        for r in table.rows:
            fh.write(
                pdb_line(r.index, rename.get(r.index, r.name), r.resname)
            )
        fh.write("END\n")
    return str(path)


# --- molecules ----------------------------------------------------------------
def test_molecules_follow_bonds():
    assert t.molecules(solvated()) == [1] * 6 + [2] * 3 + [3] * 3 + [4, 5]


def test_unbonded_atoms_are_each_a_molecule():
    s = structure([ion("NA", 1, 1.0, 22.99), ion("NA", 2, 1.0, 22.99)])
    assert t.molecules(s) == [1, 2]


def test_molecules_are_numbered_by_first_atom():
    # atom 0 is bonded to atom 3; atoms 1 and 2 to each other
    s = structure(
        [
            (
                "X",
                1,
                "",
                "",
                "",
                [(n, 12.011, 0.0) for n in ("C1", "C2", "C3", "C4")],
            )
        ],
        [(1, 2), (3, 0)],
    )
    assert t.molecules(s) == [1, 2, 2, 1]


def test_a_bond_listed_backwards_joins_the_same_molecule():
    s = structure(
        [
            (
                "X",
                1,
                "",
                "",
                "",
                [(n, 12.011, 0.0) for n in ("C1", "C2", "C3")],
            )
        ],
        [(2, 1), (1, 0)],
    )
    assert t.molecules(s) == [1, 1, 1]


def test_no_atoms_no_molecules():
    assert t.molecules(pmd.Structure()) == []


# --- full_table ---------------------------------------------------------------
def test_one_row_per_atom_in_order():
    tab = t.full_table(solvated())
    assert [r.index for r in tab.rows] == list(range(1, 15))
    assert [r.full_index for r in tab.rows] == list(range(1, 15))
    assert [r.name for r in tab.rows[:6]] == ["N", "CA", "C", "O", "N", "CA"]
    assert [r.resname for r in tab.rows] == ["ALA"] * 4 + ["GLY"] * 2 + [
        "WAT"
    ] * 6 + ["NA", "CL"]


def test_residue_fields():
    tab = t.full_table(solvated())
    first = tab.rows[0]
    assert (first.resnum, first.chain, first.segid, first.icode) == (
        1,
        "A",
        "PROA",
        "",
    )
    assert [r.residue_index for r in tab.rows] == [1] * 4 + [2] * 2 + [
        3
    ] * 3 + [4] * 3 + [5, 6]


def test_charges_and_masses_are_the_topology_s():
    tab = t.full_table(solvated())
    assert tab.rows[6].charge == pytest.approx(-0.834)
    assert tab.rows[6].mass == pytest.approx(15.999)
    assert tab.rows[12].charge == pytest.approx(1.0)


def test_names_longer_than_a_pdb_holds_are_kept():
    s = structure(
        [
            (
                "RETINAL",
                1,
                "",
                "",
                "",
                [("C15A", 12.011, 0), ("H15AB", 1.008, 0)],
            )
        ]
    )
    rows = t.full_table(s).rows
    assert (rows[0].resname, rows[1].name) == ("RETINAL", "H15AB")


def test_a_five_letter_residue_code_is_kept():
    s = structure([("A1CIU", 1, "", "", "", [("C1", 12.011, 0)])])
    assert t.full_table(s).rows[0].resname == "A1CIU"


def test_residue_numbers_past_9999_do_not_wrap():
    s = structure([water(n) for n in (9_999, 10_000, 123_456)])
    rows = t.full_table(s).rows
    assert [rows[i].resnum for i in (0, 3, 6)] == [9_999, 10_000, 123_456]


def test_repeated_residue_numbers_stay_apart():
    # two chains both numbered from 1: the running index tells them apart
    s = structure(
        [
            ("ALA", 1, "A", "", "", [("CA", 12.011, 0)]),
            ("ALA", 1, "B", "", "", [("CA", 12.011, 0)]),
        ]
    )
    rows = t.full_table(s).rows
    assert [r.resnum for r in rows] == [1, 1]
    assert [r.residue_index for r in rows] == [1, 2]
    assert [r.chain for r in rows] == ["A", "B"]


def test_an_insertion_code_is_kept():
    s = structure([("ALA", 52, "A", "", "A", [("CA", 12.011, 0)])])
    assert t.full_table(s).rows[0].icode == "A"


def test_more_than_99999_atoms():
    n = 33_334  # 100,002 atoms
    bonds = [b for i in range(n) for b in water_bonds(3 * i)]
    s = structure([water(k) for k in range(1, n + 1)], bonds)
    rows = t.full_table(s).rows
    assert len(rows) == 100_002
    assert rows[-1].index == 100_002
    assert rows[-1].molecule == 33_334


# --- elements -----------------------------------------------------------------
def test_elements_from_mass():
    tab = t.full_table(solvated())
    assert tab.elements == "mass" and tab.note == ""
    assert [r.element for r in tab.rows] == [
        "N", "C", "C", "O", "N", "C", "O", "H", "H", "O", "H", "H", "Na", "Cl",
    ]  # fmt: skip


def test_an_ion_gets_its_formal_charge():
    rows = t.full_table(solvated()).rows
    assert [r.formal_charge for r in rows[-2:]] == [1, -1]
    assert all(r.formal_charge == 0 for r in rows[:-2])


def test_a_bonded_atom_is_never_an_ion():
    # a charged atom inside a molecule keeps formal charge 0
    s = structure(
        [("LYS", 1, "", "", "", [("NZ", 14.007, 1.0), ("HZ1", 1.008, 0)])],
        [(0, 1)],
    )
    assert [r.formal_charge for r in t.full_table(s).rows] == [0, 0]


def test_hydrogen_mass_repartitioning_is_undone():
    # a methyl carbon of 5.963 beside three hydrogens of 3.024
    s = structure(
        [
            (
                "MET",
                1,
                "",
                "",
                "",
                [
                    ("CE", 5.963, 0),
                    ("HE1", 3.024, 0),
                    ("HE2", 3.024, 0),
                    ("HE3", 3.024, 0),
                ],
            )
        ],
        [(0, 1), (0, 2), (0, 3)],
    )
    tab = t.full_table(s)
    assert tab.elements == "mass"
    assert [r.element for r in tab.rows] == ["C", "H", "H", "H"]


def test_a_virtual_site_has_no_element():
    s = structure(
        [("TP4", 1, "", "", "", [("O", 15.999, 0), ("EPW", 0.0, -1.0)])]
    )
    tab = t.full_table(s)
    assert tab.elements == "mass"
    assert [r.element for r in tab.rows] == ["O", ""]


def test_coarse_grained_beads_get_no_element():
    """ParmEd's own guess from the mass would make this bead xenon."""
    s = structure([("MET", 1, "A", "", "", [("CA", 131.19, 0)])])
    assert pmd.periodic_table.Element[s.atoms[0].atomic_number] != ""
    tab = t.full_table(s)
    assert tab.elements == "none"
    assert "131.190" in tab.note and "no element" in tab.note
    assert tab.rows[0].element == ""


def test_stated_atomic_numbers_are_used_when_the_mass_cannot_settle():
    s = structure(
        [("MET", 1, "A", "", "", [("CA", 131.19, 0), ("CB", 12.011, 0)])]
    )
    s.parm_data = {"ATOMIC_NUMBER": [6, 6]}
    for a in s.atoms:
        a.atomic_number = 6
    tab = t.full_table(s)
    assert tab.elements == "parmed"
    assert "131.190" in tab.note
    assert [r.element for r in tab.rows] == ["C", "C"]


def test_atomic_numbers_with_a_zero_are_not_trusted():
    s = structure([("MET", 1, "A", "", "", [("CA", 131.19, 0)])])
    s.parm_data = {"ATOMIC_NUMBER": [0]}
    assert not t.states_atomic_numbers(s)
    assert t.full_table(s).elements == "none"


def test_a_prmtop_states_its_atomic_numbers():
    s = pmd.load_file(CHAMBER)
    assert t.states_atomic_numbers(s)
    tab = t.full_table(s)
    assert tab.elements == "mass"
    assert {r.element for r in tab.rows} <= {"C", "H", "N", "O"}
    assert [r.element for r in tab.rows] == [
        t.parmed_element(a) for a in s.atoms
    ]


def test_parmed_element_of_an_extra_point_is_empty():
    a = pmd.Atom(name="EP", atomic_number=0)
    assert t.parmed_element(a) == ""


# --- subset -------------------------------------------------------------------
STRIP = {"WAT", "NA", "CL"}


def test_subset_keeps_the_rest_in_order():
    full = t.full_table(solvated())
    sub = t.subset(full, STRIP)
    assert [r.index for r in sub.rows] == list(range(1, 7))
    assert [r.full_index for r in sub.rows] == list(range(1, 7))
    assert [r.name for r in sub.rows] == [r.name for r in full.rows[:6]]


def test_subset_renumbers_residues_and_keeps_full_indices():
    # waters between two solutes: the second solute moves up
    s = structure(
        [
            ("ALA", 1, "A", "", "", [("CA", 12.011, 0)]),
            water(2),
            ("LIG", 3, "", "", "", [("C1", 12.011, 0)]),
        ]
    )
    sub = t.subset(t.full_table(s), {"WAT"})
    assert [(r.index, r.full_index, r.residue_index) for r in sub.rows] == [
        (1, 1, 1),
        (2, 5, 2),
    ]


def test_subset_keeps_molecule_numbers_and_elements():
    sub = t.subset(t.full_table(solvated()), STRIP)
    assert {r.molecule for r in sub.rows} == {1}
    assert sub.elements == "mass"


def test_subset_of_nothing_stripped_is_the_table():
    full = t.full_table(solvated())
    assert t.subset(full, set()).rows == full.rows


def test_subset_of_everything_is_empty():
    s = structure([water(1)])
    assert t.subset(t.full_table(s), {"WAT"}).rows == []


def test_subset_matches_keep_mask():
    """minimal.gro is written with keep_mask; the table must keep the same
    atoms."""
    s = solvated()
    mask = c.keep_mask(s, STRIP)
    sub = t.subset(t.full_table(s), STRIP)
    assert [r.full_index for r in sub.rows] == [
        i + 1 for i, m in enumerate(mask) if m
    ]


# --- text format --------------------------------------------------------------
def test_text_starts_with_magic_and_header():
    lines = t.table_text(t.full_table(solvated())).splitlines()
    assert lines[0] == "# mdrepo atoms v1"
    assert lines[1] == "# elements: mass"
    assert lines[2].split("\t") == list(t.COLUMNS)
    assert len(lines) == 3 + 14


def test_text_row():
    lines = t.table_text(t.full_table(solvated())).splitlines()
    assert lines[3 + 6].split("\t") == [
        "7", "7", "O", "WAT", "3", "", "3", "", "", "2", "O", "0", "-0.834", "15.999",
    ]  # fmt: skip


def test_the_note_is_on_the_elements_line():
    s = structure([("MET", 1, "A", "", "", [("CA", 131.19, 0)])])
    line = t.table_text(t.full_table(s)).splitlines()[1]
    assert line.startswith("# elements: none (atom 1 (CA")


def test_float_fields():
    assert t._field(0.0) == "0"
    assert t._field(-0.0) == "0"
    assert t._field(1.0) == "1"
    assert t._field(-0.834) == "-0.834"
    assert t._field(0.1234567) == "0.123457"


def test_a_tab_in_a_name_is_refused():
    s = structure([("X", 1, "", "", "", [("C\t1", 12.011, 0)])])
    with pytest.raises(ValueError, match="tab"):
        t.table_text(t.full_table(s))


def test_round_trip(tmp_path):
    full = t.full_table(solvated())
    path = tmp_path / "full.atoms.tsv"
    t.write_table(full, str(path))
    back = t.read_table(str(path))
    assert back.elements == full.elements and back.note == full.note
    assert len(back.rows) == len(full.rows)
    for a, b in zip(back.rows, full.rows):
        assert a._replace(charge=0, mass=0) == b._replace(charge=0, mass=0)
        assert a.charge == pytest.approx(b.charge, abs=1e-6)
        assert a.mass == pytest.approx(b.mass, abs=1e-6)


def test_round_trip_keeps_the_note(tmp_path):
    s = structure([("MET", 1, "A", "", "", [("CA", 131.19, 0)])])
    full = t.full_table(s)
    path = str(tmp_path / "x.atoms.tsv")
    t.write_table(full, path)
    back = t.read_table(path)
    assert (back.elements, back.note) == ("none", full.note)


def test_write_leaves_no_part_file(tmp_path):
    t.write_table(t.full_table(solvated()), str(tmp_path / "full.atoms.tsv"))
    assert sorted(os.listdir(tmp_path)) == ["full.atoms.tsv"]


def test_a_failed_write_keeps_the_old_table(tmp_path):
    path = tmp_path / "full.atoms.tsv"
    path.write_text("old\n")
    bad = t.full_table(
        structure([("X", 1, "", "", "", [("C\t1", 12.011, 0)])])
    )
    with pytest.raises(ValueError):
        t.write_table(bad, str(path))
    assert path.read_text() == "old\n"
    assert sorted(os.listdir(tmp_path)) == ["full.atoms.tsv"]


@pytest.mark.parametrize(
    "text,match",
    [
        ("", "not an mdrepo atoms table"),
        ("index\tname\n", "not an mdrepo atoms table"),
        (
            "# mdrepo atoms v1\n# elements: mass\nindex\tname\n",
            "unexpected header",
        ),
        ("# mdrepo atoms v1\n", "unexpected header"),
    ],
)
def test_read_refuses(tmp_path, text, match):
    path = tmp_path / "x.tsv"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        t.read_table(str(path))


def test_read_refuses_a_short_row(tmp_path):
    text = t.table_text(t.full_table(solvated()))
    path = tmp_path / "x.tsv"
    path.write_text(text + "1\t2\n")
    with pytest.raises(ValueError, match="fields"):
        t.read_table(str(path))


# --- differences --------------------------------------------------------------
def test_agreeing_pdb(tmp_path):
    tab = t.full_table(solvated())
    assert t.differences(tab, pdb_for(tab, tmp_path / "a.pdb")) == []


def test_atom_count_differs(tmp_path):
    tab = t.full_table(solvated())
    short = t.Table(tab.rows[:-1], tab.elements, tab.note)
    d = t.differences(tab, pdb_for(short, tmp_path / "a.pdb"))
    assert d == ["14 atoms in the table, 13 in the PDB"]


def test_a_renamed_atom_is_named(tmp_path):
    tab = t.full_table(solvated())
    d = t.differences(tab, pdb_for(tab, tmp_path / "a.pdb", rename={2: "CB"}))
    assert d == ["atom 2: table CA/ALA, PDB CB/ALA"]


def test_differences_stop_at_the_limit(tmp_path):
    tab = t.full_table(solvated())
    rename = {i: "XX" for i in range(1, 9)}
    d = t.differences(
        tab, pdb_for(tab, tmp_path / "a.pdb", rename=rename), limit=3
    )
    assert len(d) == 4
    assert d[-1] == "... 8 atoms differ in all"


def test_names_cut_to_four_characters_agree(tmp_path):
    s = structure(
        [
            (
                "RETINAL",
                1,
                "",
                "",
                "",
                [("C15A", 12.011, 0), ("H15AB", 1.008, 0)],
            )
        ]
    )
    tab = t.full_table(s)
    assert t.differences(tab, pdb_for(tab, tmp_path / "a.pdb")) == []


def test_case_does_not_matter(tmp_path):
    s = structure([("Lig", 1, "", "", "", [("Cl1", 35.45, 0)])])
    tab = t.full_table(s)
    path = tmp_path / "a.pdb"
    path.write_text(pdb_line(1, "CL1", "LIG"))
    assert t.differences(tab, str(path)) == []


def test_a_four_letter_residue_name_in_column_17(tmp_path):
    # cpptraj right-aligns TIP3 in columns 17-20
    s = structure([("TIP3", 1, "", "", "", [("OH2", 15.999, 0)])])
    tab = t.full_table(s)
    path = tmp_path / "a.pdb"
    path.write_text(pdb_line(1, "OH2", "TIP3"))
    assert path.read_text()[16:20] == "TIP3"
    assert t.differences(tab, str(path)) == []


def test_only_the_first_model_counts(tmp_path):
    tab = t.full_table(solvated())
    one = open(pdb_for(tab, tmp_path / "a.pdb")).read()
    path = tmp_path / "two.pdb"
    path.write_text(
        "MODEL 1\n" + one + "ENDMDL\nMODEL 2\n" + one + "ENDMDL\n"
    )
    assert t.differences(tab, str(path)) == []


# --- write_tables -------------------------------------------------------------
def test_write_tables_writes_each_variant(tmp_path):
    s = solvated()
    found = t.write_tables(s, str(tmp_path), {"full": None, "minimal": STRIP})
    assert found == {"full": [], "minimal": []}
    assert len(t.read_table(str(tmp_path / "full.atoms.tsv")).rows) == 14
    assert len(t.read_table(str(tmp_path / "minimal.atoms.tsv")).rows) == 6


def test_write_tables_compares_with_the_pdb(tmp_path):
    s = solvated()
    full = t.full_table(s)
    pdb_for(full, tmp_path / "full.pdb", rename={7: "OW"})
    pdb_for(t.subset(full, STRIP), tmp_path / "minimal.pdb")
    found = t.write_tables(s, str(tmp_path), {"full": None, "minimal": STRIP})
    assert found == {
        "full": ["atom 7: table O/WAT, PDB OW/WAT"],
        "minimal": [],
    }


# --- write_atom_tables in the processing script -------------------------------
def touch(path):
    open(path, "w").close()


def test_tables_only_for_xtcs_that_exist(tmp_path):
    touch(tmp_path / "full.xtc")
    c.write_atom_tables(solvated(), str(tmp_path), has_lipid=True)
    assert sorted(p for p in os.listdir(tmp_path) if p.endswith(".tsv")) == [
        "full.atoms.tsv"
    ]


def test_minimal_lipid_only_with_lipids(tmp_path):
    for p in ("full", "minimal", "minimal_lipid"):
        touch(tmp_path / f"{p}.xtc")
    c.write_atom_tables(solvated(), str(tmp_path), has_lipid=False)
    assert not (tmp_path / "minimal_lipid.atoms.tsv").exists()
    c.write_atom_tables(solvated(), str(tmp_path), has_lipid=True)
    assert (tmp_path / "minimal_lipid.atoms.tsv").exists()


def test_minimal_strips_water_and_ions(tmp_path):
    for p in ("full", "minimal"):
        touch(tmp_path / f"{p}.xtc")
    c.write_atom_tables(solvated(), str(tmp_path), has_lipid=False)
    rows = t.read_table(str(tmp_path / "minimal.atoms.tsv")).rows
    assert [r.resname for r in rows] == ["ALA"] * 4 + ["GLY"] * 2


def test_no_structure_writes_nothing(tmp_path):
    touch(tmp_path / "full.xtc")
    c.write_atom_tables(None, str(tmp_path), has_lipid=False)
    assert not (tmp_path / "full.atoms.tsv").exists()


def test_a_table_failure_only_warns(tmp_path, monkeypatch, capsys):
    touch(tmp_path / "full.xtc")

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(c.atom_table, "write_tables", boom)
    c.write_atom_tables(solvated(), str(tmp_path), has_lipid=False)
    out = capsys.readouterr()
    assert (
        "Could not write the atom tables: disk on fire" in out.out + out.err
    )


def test_a_difference_only_warns(tmp_path, capsys):
    touch(tmp_path / "full.xtc")
    s = solvated()
    pdb_for(t.full_table(s), tmp_path / "full.pdb", rename={1: "NX"})
    c.write_atom_tables(s, str(tmp_path), has_lipid=False)
    out = capsys.readouterr()
    assert (
        "full.atoms.tsv and full.pdb differ: atom 1: table N/ALA, PDB NX/ALA"
        in (out.out + out.err)
    )
    assert (tmp_path / "full.atoms.tsv").exists()


# --- end to end ---------------------------------------------------------------
def run(cwd, *args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


@needs_cpptraj
def test_namd_path_writes_tables_that_match_its_pdbs(tmp_path):
    out = tmp_path / "out"
    r = run(
        tmp_path,
        "--top", os.path.join(NOBOX, "ca.psf"),
        "--traj", os.path.join(NOBOX, "ca3.dcd"),
        "--coord", os.path.join(MM, "ca.pdb"),
        "--outdir", str(out),
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert "Wrote full.atoms.tsv" in r.stdout + r.stderr
    assert "differ" not in r.stdout + r.stderr
    for prefix in ("full", "minimal"):
        tab = t.read_table(str(out / f"{prefix}.atoms.tsv"))
        assert len(tab.rows) == c.pdb_atom_count(str(out / f"{prefix}.pdb"))
        assert t.differences(tab, str(out / f"{prefix}.pdb")) == []
    full = t.read_table(str(out / "full.atoms.tsv"))
    # coarse-grained CA beads: no element guessed
    assert full.elements == "none"
    assert {r.element for r in full.rows} == {""}
    assert {r.molecule for r in full.rows} == {1}


@needs_cpptraj
def test_namd_path_without_a_trajectory_writes_no_table(tmp_path):
    out = tmp_path / "out"
    r = run(
        tmp_path,
        "--top", os.path.join(NOBOX, "ca.psf"),
        "--coord", os.path.join(MM, "ca.pdb"),
        "--outdir", str(out),
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert not (out / "full.atoms.tsv").exists()


@needs_cpptraj
def test_amber_path_writes_tables_that_match_its_pdbs(tmp_path):
    """chamber.parm7 (25 atoms, one LEU) with its atoms at made-up
    coordinates, as a one-frame NetCDF trajectory."""
    s = pmd.load_file(CHAMBER)
    s.coordinates = [
        [i * 1.5, (i % 5) * 1.2, (i % 3) * 1.1] for i in range(len(s.atoms))
    ]
    rst7 = tmp_path / "x.rst7"
    s.save(str(rst7), format="rst7")
    nc = tmp_path / "x.nc"
    cppin = tmp_path / "mk.in"
    cppin.write_text(
        f"parm {CHAMBER}\ntrajin {rst7}\ntrajin {rst7}\ntrajout {nc} netcdf\nrun\n"
    )
    mk = subprocess.run(
        ["cpptraj", "-i", str(cppin)], capture_output=True, text=True
    )
    assert mk.returncode == 0, mk.stdout + mk.stderr

    out = tmp_path / "out"
    r = run(
        tmp_path, "--top", CHAMBER, "--traj", str(nc), "--outdir", str(out)
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "differ" not in r.stdout + r.stderr
    tab = t.read_table(str(out / "full.atoms.tsv"))
    assert len(tab.rows) == 25
    assert t.differences(tab, str(out / "full.pdb")) == []
    assert tab.elements == "mass"
    assert [r.element for r in tab.rows] == [
        t.parmed_element(a) for a in s.atoms
    ]
    assert {r.resname for r in tab.rows} == {"LEU"}
    mini = t.read_table(str(out / "minimal.atoms.tsv"))
    assert [r.full_index for r in mini.rows] == list(range(1, 26))
