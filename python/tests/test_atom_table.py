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
    assert tab.elements == "topology"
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


def test_a_prmtop_without_residue_numbers_counts_from_1():
    # ParmEd numbers them from 0; cpptraj's full.pdb from 1
    s = pmd.load_file(CHAMBER)
    assert "RESIDUE_NUMBER" not in s.parm_data
    assert [r.number for r in s.residues] == [0]
    assert {r.resnum for r in t.full_table(s).rows} == {1}


def test_a_prmtop_without_residue_numbers_counts_every_residue(tmp_path):
    s = three_residue_prmtop(tmp_path)
    assert "RESIDUE_NUMBER" not in s.parm_data
    assert [r.number for r in s.residues] == [0, 1, 2]
    nums = [r.resnum for r in t.full_table(s).rows]
    assert nums == [a.residue.idx + 1 for a in s.atoms]
    assert (nums[0], nums[-1]) == (1, 3)


def test_a_prmtop_s_own_residue_numbers_are_kept(tmp_path):
    s = three_residue_prmtop(tmp_path, numbers=[5, 7, 0])
    assert "RESIDUE_NUMBER" in s.parm_data
    assert [r.number for r in s.residues] == [5, 7, 0]
    assert [r.resnum for r in t.full_table(s).rows] == [
        a.residue.number for a in s.atoms
    ]


def test_a_psf_keeps_its_residue_numbers():
    s = solvated()
    assert not hasattr(s, "parm_data")
    assert [r.resnum for r in t.full_table(s).rows] == [
        a.residue.number for a in s.atoms
    ]


def three_residue_prmtop(tmp_path, numbers=None):
    """Three copies of the CHAMBER test molecule, written and read back:
    what ParmEd makes of an Amber file, with a RESIDUE_NUMBER section only
    when `numbers` are given. cpptraj writes those numbers in full.pdb, and
    1, 2, 3 without them (checked with cpptraj 6.4.4, 2026-12-15)."""
    parm = pmd.amber.ChamberParm.from_structure(
        pmd.load_file(CHAMBER).copy(pmd.Structure) * 3
    )
    if numbers is not None:
        # ParmEd writes the section from each residue's number
        for res, n in zip(parm.residues, numbers):
            res.number = n
        parm.add_flag("RESIDUE_NUMBER", "10I8", data=numbers)
    path = str(tmp_path / "three.parm7")
    parm.save(path)
    return pmd.load_file(path)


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


# === GROMACS ==================================================================
import warnings  # noqa: E402

import MDAnalysis as mda  # noqa: E402
import numpy as np  # noqa: E402

needs_gmx = pytest.mark.skipif(
    shutil.which("gmx") is None, reason="gmx not on PATH"
)


def gmx_system():
    """Protein_chain_A (ALA N CA), two SOL (no bonds: SETTLE), an NA ion."""
    atoms = [
        ("N", "ALA", 1, 14.007, -0.3, "N"),
        ("CA", "ALA", 1, 12.011, 0.3, "C"),
        ("OW", "SOL", 2, 15.999, -0.8476, "O"),
        ("HW1", "SOL", 2, 1.008, 0.4238, "H"),
        ("HW2", "SOL", 2, 1.008, 0.4238, "H"),
        ("OW", "SOL", 3, 15.999, -0.8476, "O"),
        ("HW1", "SOL", 3, 1.008, 0.4238, "H"),
        ("HW2", "SOL", 3, 1.008, 0.4238, "H"),
        ("NA", "NA", 4, 22.99, 1.0, "Na"),
    ]
    mol = [("Protein_chain_A", 0)] * 2 + [("SOL", 1)] * 3 + [("SOL", 2)] * 3
    mol += [("Ion_chain_B", 3)]
    return atoms, [m[0] for m in mol], [m[1] for m in mol]


def gmx_universe(**kw):
    atoms, types, nums = gmx_system()
    return universe(atoms, list(zip(types, nums)), nums, bonds=[(0, 1)], **kw)


def universe(atoms, mols, molnums, bonds=(), elements=True):
    """An MDAnalysis Universe like one read from a .tpr. `atoms` is
    [(name, resname, resid, mass, charge, element), ...]; `mols` is each
    atom's (molecule type, molecule number); residues are numbered by first
    appearance of (resid, resname, molecule)."""
    keys = [(a[2], a[1], m) for a, m in zip(atoms, mols)]
    res = []
    for k in keys:
        if k not in res:
            res.append(k)
    u = mda.Universe.empty(
        len(atoms),
        n_residues=len(res),
        atom_resindex=[res.index(k) for k in keys],
        trajectory=True,
    )
    u.add_TopologyAttr("names", [a[0] for a in atoms])
    u.add_TopologyAttr("resnames", [r[1] for r in res])
    u.add_TopologyAttr("resids", [r[0] for r in res])
    u.add_TopologyAttr("masses", [a[3] for a in atoms])
    u.add_TopologyAttr("charges", [a[4] for a in atoms])
    if elements:
        u.add_TopologyAttr("elements", [a[5] for a in atoms])
    u.add_TopologyAttr("moltypes", [r[2][0] for r in res])
    u.add_TopologyAttr("molnums", [r[2][1] for r in res])
    # what MDAnalysis gives a .tpr: never used
    u.add_TopologyAttr("chainIDs", ["junk"] * len(atoms))
    u.add_TopologyAttr("segids", ["seg_0_made_up"])
    if bonds:
        u.add_TopologyAttr("bonds", list(bonds))
    return u


# --- chain_of_moltype, renumber, components -----------------------------------
@pytest.mark.parametrize(
    "moltype,chain",
    [
        ("Protein_chain_A", "A"),
        ("DNA_chain_B", "B"),
        ("RNA_chain_c", "c"),
        ("Ion_chain_7", "7"),
        ("Other_chain_Z", "Z"),
        ("SOL", ""),
        ("Protein", ""),
        ("Protein_chain_AB", ""),
        ("chain_A", ""),
        ("", ""),
    ],
)
def test_chain_of_moltype(moltype, chain):
    assert t.chain_of_moltype(moltype) == chain


def test_renumber():
    assert t.renumber([7, 7, 3, 7, 9, 3]) == [1, 1, 2, 1, 3, 2]
    assert t.renumber([]) == []


def test_components():
    assert t.components(5, [(3, 4), (0, 2)]) == [1, 2, 1, 3, 3]
    assert t.components(0, []) == []


def test_molecules_is_components_of_a_parmed_structure():
    s = solvated()
    bonds = [(b.atom1.idx, b.atom2.idx) for b in s.bonds]
    assert t.molecules(s) == t.components(len(s.atoms), bonds)


# --- from_universe ------------------------------------------------------------
def test_from_universe_fields():
    topo = t.from_universe(gmx_universe())
    assert topo.names[:3] == ["N", "CA", "OW"]
    assert topo.resnames == ["ALA"] * 2 + ["SOL"] * 6 + ["NA"]
    assert topo.resnums == [1, 1, 2, 2, 2, 3, 3, 3, 4]
    assert topo.residues == [0, 0, 1, 1, 1, 2, 2, 2, 3]
    assert topo.icodes == [""] * 9
    assert topo.bonds == [(0, 1)]


def test_from_universe_segids_are_empty():
    """MDAnalysis makes up seg_0_... names; a .tpr has no segment IDs."""
    assert set(t.from_universe(gmx_universe()).segids) == {""}


def test_from_universe_chains_come_from_the_moltype():
    """Not from MDAnalysis's chainIDs, which name SOL's chain SOL."""
    assert t.from_universe(gmx_universe()).chains == ["A"] * 2 + [""] * 6 + [
        "B"
    ]


def test_from_universe_molecules_are_the_tpr_s():
    """SETTLE waters have no bonds, but each is one molecule."""
    topo = t.from_universe(gmx_universe())
    assert topo.molecules == [1, 1, 2, 2, 2, 3, 3, 3, 4]
    rows = t.full_table(topo).rows
    assert [r.molecule for r in rows] == [1, 1, 2, 2, 2, 3, 3, 3, 4]


def test_from_universe_stated_elements():
    assert t.from_universe(gmx_universe()).stated_elements == [
        "N", "C", "O", "H", "H", "O", "H", "H", "Na",
    ]  # fmt: skip


def test_from_universe_without_elements():
    assert (
        t.from_universe(gmx_universe(elements=False)).stated_elements is None
    )


def test_from_universe_unknown_elements_are_empty():
    atoms = [
        ("BB", "ALA", 1, 72.0, 0.0, "X"),
        ("SC", "ALA", 1, 72.0, 0.0, "C"),
        ("VS", "ALA", 1, 0.0, 0.0, ""),
    ]
    u = universe(atoms, [("P", 0)] * 3, [0] * 3)
    assert t.from_universe(u).stated_elements == ["", "C", ""]


def test_from_universe_all_unknown_is_none():
    atoms = [
        ("BB", "ALA", 1, 72.0, 0.0, "X"),
        ("SC", "ALA", 1, 72.0, 0.0, ""),
    ]
    u = universe(atoms, [("P", 0)] * 2, [0] * 2)
    assert t.from_universe(u).stated_elements is None


def test_a_tpr_table_takes_elements_from_mass():
    tab = t.full_table(t.from_universe(gmx_universe()))
    assert tab.elements == "mass"
    assert [r.element for r in tab.rows] == [
        "N", "C", "O", "H", "H", "O", "H", "H", "Na",
    ]  # fmt: skip
    assert tab.rows[-1].formal_charge == 1


def test_a_coarse_grained_tpr_falls_back_to_its_stated_elements():
    atoms = [
        ("BB", "ALA", 1, 72.0, 0.0, "C"),
        ("SC1", "ALA", 1, 72.0, 0.0, "C"),
    ]
    u = universe(atoms, [("Protein_chain_A", 0)] * 2, [0] * 2)
    tab = t.full_table(t.from_universe(u))
    assert tab.elements == "topology"
    assert "72.000" in tab.note
    assert [r.element for r in tab.rows] == ["C", "C"]


def test_a_coarse_grained_tpr_without_elements_has_none():
    atoms = [("BB", "ALA", 1, 72.0, 0.0, "X")]
    u = universe(atoms, [("Protein_chain_A", 0)], [0])
    assert t.full_table(t.from_universe(u)).elements == "none"


def test_full_table_of_a_topology_or_a_structure_is_the_same():
    s = solvated()
    assert t.full_table(s) == t.full_table(t.from_parmed(s))


# --- select -------------------------------------------------------------------
def test_select_keeps_table_order_and_renumbers():
    full = t.full_table(t.from_universe(gmx_universe()))
    sub = t.select(full, [9, 2, 1])
    assert [(r.index, r.full_index, r.residue_index) for r in sub.rows] == [
        (1, 1, 1),
        (2, 2, 1),
        (3, 9, 2),
    ]


def test_select_refuses_atoms_past_the_table():
    full = t.full_table(t.from_universe(gmx_universe()))
    with pytest.raises(ValueError, match="1 selected atom.*first 10 of 9"):
        t.select(full, [1, 10])


def test_select_nothing():
    full = t.full_table(t.from_universe(gmx_universe()))
    assert t.select(full, []).rows == []


# --- read_ndx -----------------------------------------------------------------
def test_read_ndx(tmp_path):
    p = tmp_path / "i.ndx"
    p.write_text(
        "[ System ]\n   1    2    3\n   4\n\n[ non-Water ]\n   1    2\n"
        "; a comment\n[ empty ]\n[ non-Water_&_!NA ]\n 1 2\n"
    )
    assert t.read_ndx(str(p)) == [
        ("System", [1, 2, 3, 4]),
        ("non-Water", [1, 2]),
        ("empty", []),
        ("non-Water_&_!NA", [1, 2]),
    ]


def test_read_ndx_refuses_numbers_before_a_group(tmp_path):
    p = tmp_path / "i.ndx"
    p.write_text("1 2 3\n[ System ]\n1\n")
    with pytest.raises(ValueError, match="before any group"):
        t.read_ndx(str(p))


def test_read_ndx_of_an_empty_file(tmp_path):
    p = tmp_path / "i.ndx"
    p.write_text("")
    assert t.read_ndx(str(p)) == []


# --- write_tables with GROMACS index groups ------------------------------------
def test_write_tables_with_a_prestripped_full(tmp_path):
    """full.xtc saved without its water: full keeps atoms 1, 2 and 9 of the
    .tpr; minimal numbers over full's atoms, not the .tpr's."""
    found = t.write_tables(
        t.from_universe(gmx_universe()),
        str(tmp_path),
        {"full": [1, 2, 9], "minimal": [1, 2]},
    )
    assert found == {"full": [], "minimal": []}
    full = t.read_table(str(tmp_path / "full.atoms.tsv"))
    assert [(r.index, r.full_index, r.name) for r in full.rows] == [
        (1, 1, "N"),
        (2, 2, "CA"),
        (3, 3, "NA"),
    ]
    assert [r.molecule for r in full.rows] == [1, 1, 4]
    minimal = t.read_table(str(tmp_path / "minimal.atoms.tsv"))
    assert [(r.index, r.full_index) for r in minimal.rows] == [(1, 1), (2, 2)]


def test_write_tables_with_an_index_group_minimal(tmp_path):
    found = t.write_tables(
        t.from_universe(gmx_universe()),
        str(tmp_path),
        {"full": None, "minimal": [1, 2, 9]},
    )
    assert found == {"full": [], "minimal": []}
    minimal = t.read_table(str(tmp_path / "minimal.atoms.tsv"))
    assert [r.full_index for r in minimal.rows] == [1, 2, 9]


# --- gromacs_atom_variants ----------------------------------------------------
def write_xtc(path, n):
    u = mda.Universe.empty(n, trajectory=True)
    u.atoms.positions = np.zeros((n, 3))
    u.dimensions = [30, 30, 30, 90, 90, 90]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mda.Writer(str(path), n) as w:
            w.write(u.atoms)


def ndx(path, *groups):
    with open(path, "w") as fh:
        for name, atoms in groups:
            fh.write(f"[ {name} ]\n" + " ".join(map(str, atoms)) + "\n")


def test_variants_every_atom(tmp_path):
    write_xtc(tmp_path / "full.xtc", 9)
    assert c.gromacs_atom_variants(str(tmp_path), 9, False) == {"full": None}


def test_variants_minimal_is_the_last_group(tmp_path):
    write_xtc(tmp_path / "full.xtc", 9)
    write_xtc(tmp_path / "minimal.xtc", 3)
    ndx(
        tmp_path / "index_minimal.ndx",
        ("System", range(1, 10)),
        ("min", [1, 2, 9]),
    )
    v = c.gromacs_atom_variants(str(tmp_path), 9, False)
    assert v == {"full": None, "minimal": [1, 2, 9]}


def test_variants_no_minimal_without_its_xtc(tmp_path):
    write_xtc(tmp_path / "full.xtc", 9)
    ndx(tmp_path / "index_minimal.ndx", ("min", [1, 2]))
    assert c.gromacs_atom_variants(str(tmp_path), 9, False) == {"full": None}


def test_variants_prestripped(tmp_path):
    write_xtc(tmp_path / "full.xtc", 3)
    ndx(
        tmp_path / "index_prestripped.ndx",
        ("System", range(1, 10)),
        ("p", [1, 2, 9]),
    )
    assert c.gromacs_atom_variants(str(tmp_path), 9, False) == {
        "full": [1, 2, 9]
    }


def test_variants_prestripped_group_of_the_wrong_size(tmp_path):
    write_xtc(tmp_path / "full.xtc", 3)
    ndx(tmp_path / "index_prestripped.ndx", ("p", [1, 2]))
    with pytest.raises(
        ValueError, match="full.xtc has 3 atoms, its index group 2"
    ):
        c.gromacs_atom_variants(str(tmp_path), 9, False)


def test_variants_prestripped_without_its_index(tmp_path):
    write_xtc(tmp_path / "full.xtc", 3)
    with pytest.raises(OSError):
        c.gromacs_atom_variants(str(tmp_path), 9, False)


def test_variants_more_atoms_than_the_tpr(tmp_path):
    write_xtc(tmp_path / "full.xtc", 10)
    with pytest.raises(ValueError, match="full.xtc has 10 atoms, the .tpr 9"):
        c.gromacs_atom_variants(str(tmp_path), 9, False)


def lipid_dir(tmp_path):
    write_xtc(tmp_path / "full.xtc", 9)
    write_xtc(tmp_path / "minimal_lipid.xtc", 3)
    ndx(
        tmp_path / "index.ndx",
        ("System", range(1, 10)),
        ("Protein_Lipid_&_!NA", [1, 2]),
        ("!Water_and_ions", [1, 2, 3]),
        ("non-Water_&_!NA", [1, 2, 4]),
        ("Lipid_&_!NA", [1, 2, 9]),
        ("Water", [3, 4, 5]),
    )


def test_variants_lipid_group_as_the_bash_picks_it(tmp_path):
    """The last group with a "!" and no "Water" in its name."""
    lipid_dir(tmp_path)
    v = c.gromacs_atom_variants(str(tmp_path), 9, True)
    assert v["minimal_lipid"] == [1, 2, 9]


def test_variants_no_lipid_table_without_lipids(tmp_path):
    lipid_dir(tmp_path)
    assert "minimal_lipid" not in c.gromacs_atom_variants(
        str(tmp_path), 9, False
    )


def test_variants_no_lipid_table_without_a_matching_group(tmp_path):
    lipid_dir(tmp_path)
    ndx(tmp_path / "index.ndx", ("System", range(1, 10)), ("Lipid", [1]))
    assert "minimal_lipid" not in c.gromacs_atom_variants(
        str(tmp_path), 9, True
    )


def test_variants_no_lipid_table_when_prestripped(tmp_path):
    """index.ndx numbers over the .tpr, not over a prestripped full.xtc."""
    lipid_dir(tmp_path)
    write_xtc(tmp_path / "full.xtc", 3)
    ndx(tmp_path / "index_prestripped.ndx", ("p", [1, 2, 9]))
    v = c.gromacs_atom_variants(str(tmp_path), 9, True)
    assert v == {"full": [1, 2, 9]}


# --- write_gromacs_atom_tables ------------------------------------------------
def test_gromacs_tables_need_a_tpr(tmp_path, capsys):
    write_xtc(tmp_path / "full.xtc", 9)
    c.write_gromacs_atom_tables(None, str(tmp_path), False)
    c.write_gromacs_atom_tables(
        str(tmp_path / "missing.tpr"), str(tmp_path), False
    )
    assert not (tmp_path / "full.atoms.tsv").exists()
    out = capsys.readouterr()
    assert "No .tpr, so no atom tables" in out.out + out.err


def test_gromacs_tables_need_a_full_xtc(tmp_path):
    tpr = tmp_path / "x.tpr"
    tpr.write_text("not read")
    c.write_gromacs_atom_tables(str(tpr), str(tmp_path), False)
    assert not (tmp_path / "full.atoms.tsv").exists()


def test_an_unreadable_tpr_only_warns(tmp_path, capsys):
    write_xtc(tmp_path / "full.xtc", 9)
    tpr = tmp_path / "x.tpr"
    tpr.write_text("not a tpr")
    c.write_gromacs_atom_tables(str(tpr), str(tmp_path), False)
    out = capsys.readouterr()
    assert "Could not write the atom tables" in out.out + out.err
    assert not (tmp_path / "full.atoms.tsv").exists()


# --- end to end ---------------------------------------------------------------
@needs_gmx
def test_gromacs_path_writes_tables_that_match_its_pdbs(tmp_path):
    """water.top + water.xtc + water.gro: grompp builds the .tpr."""
    for name in ("water.top", "water.xtc", "water.gro"):
        shutil.copy(os.path.join(MM, name), tmp_path / name)
    r = run(
        tmp_path,
        "--top", "water.top",
        "--traj", "water.xtc",
        "--coord", "water.gro",
        "--outdir", "out",
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Wrote full.atoms.tsv" in r.stdout + r.stderr
    assert "differ" not in r.stdout + r.stderr
    out = tmp_path / "out"
    full = t.read_table(str(out / "full.atoms.tsv"))
    assert [r.name for r in full.rows] == ["OW", "HW1", "HW2"] * 3
    assert [r.molecule for r in full.rows] == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert {r.chain for r in full.rows} == {""}
    assert {r.segid for r in full.rows} == {""}
    assert full.elements == "mass"
    assert [r.element for r in full.rows] == ["O", "H", "H"] * 3
    assert full.rows[0].charge == pytest.approx(-0.8476)
    for prefix in ("full", "minimal"):
        tab = t.read_table(str(out / f"{prefix}.atoms.tsv"))
        assert t.differences(tab, str(out / f"{prefix}.pdb")) == []


# --- residue numbers from a .tpr (read_tpr) ---------------------------------
TPR = os.path.join(INPUTS, "tpr")
RESNUM_TPR = os.path.join(TPR, "resnum.tpr")
# resnum.top: two Protein_chain_B (MET -11 N CA, GLY 33, ALA 34, ALA 34A,
# LYS 10002), then three NA, each stated as 598, which gmx numbers on from
# the highest other number (10002)
CHAIN_NUMS = [-11, -11, 33, 34, 34, 10002]
CHAIN_CODES = ["", "", "", "", "A", ""]
ION_NUMS = [10003, 10004, 10005]


def read_resnum_tpr():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return t.read_tpr(RESNUM_TPR)


def test_read_tpr_keeps_the_tpr_s_residue_numbers():
    u, residues = read_resnum_tpr()
    assert len(residues) == len(u.residues) == 13
    chain = [
        t.TprResidue(-11, ""),
        t.TprResidue(33, ""),
        t.TprResidue(34, ""),
        t.TprResidue(34, "A"),
        t.TprResidue(10002, ""),
    ]
    assert residues == chain * 2 + [t.TprResidue(n, "") for n in ION_NUMS]


def test_mdanalysis_alone_numbers_a_tpr_from_one():
    """Why read_tpr exists: MDAnalysis drops the .tpr's numbers. If this
    starts failing, MDAnalysis keeps them now and read_tpr may go."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(RESNUM_TPR)
    assert list(u.residues.resids) == list(range(1, 14))
    assert t.from_universe(u).resnums[:6] == [1, 1, 2, 3, 4, 5]


def test_from_universe_takes_read_tpr_s_numbers():
    topo = t.from_universe(*read_resnum_tpr())
    assert topo.resnums == CHAIN_NUMS * 2 + ION_NUMS
    assert topo.icodes == CHAIN_CODES * 2 + [""] * 3
    assert topo.residues == [0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12]
    assert topo.chains == ["B"] * 12 + [""] * 3


def test_a_tpr_table_has_the_tpr_s_numbers():
    """34 and 34A stay two residues; 10002 is not wrapped."""
    rows = t.full_table(t.from_universe(*read_resnum_tpr())).rows
    assert [r.resnum for r in rows] == CHAIN_NUMS * 2 + ION_NUMS
    assert [r.icode for r in rows] == CHAIN_CODES * 2 + [""] * 3
    assert [r.residue_index for r in rows] == [
        1, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13,
    ]  # fmt: skip
    text = t.table_text(t.full_table(t.from_universe(*read_resnum_tpr())))
    assert "\tALA\t34\tA\t4\t" in text


def test_read_tpr_twice_gives_the_same():
    """MDAnalysis reads the topology twice per Universe; each read of
    read_tpr starts over, and so does the next call."""
    assert read_resnum_tpr()[1] == read_resnum_tpr()[1]


def test_read_tpr_puts_mdanalysis_back():
    from MDAnalysis.topology.tpr import utils

    before = (utils.do_mtop, utils.do_moltype, utils.do_resinfo)
    read_resnum_tpr()
    assert (utils.do_mtop, utils.do_moltype, utils.do_resinfo) == before


def test_read_tpr_puts_mdanalysis_back_after_a_failure(tmp_path):
    from MDAnalysis.topology.tpr import utils

    before = (utils.do_mtop, utils.do_moltype, utils.do_resinfo)
    bad = tmp_path / "x.tpr"
    bad.write_bytes(b"not a tpr")
    with pytest.raises(Exception):
        t.read_tpr(str(bad))
    assert (utils.do_mtop, utils.do_moltype, utils.do_resinfo) == before


@pytest.mark.parametrize(
    "value, code",
    [(32, ""), (0, ""), (65, "A"), (ord("b"), "b"), ("A", "A"), (" ", "")],
)
def test_icode(value, code):
    assert t._icode(value) == code


def test_tpr_residues_matches_by_position_in_the_molecule():
    """gmx_universe: Protein_chain_A (molecule 0), SOL (1, 2), Ion_chain_B
    (3), one residue each: all are numbered in order from 1, as gmx does,
    whatever the .tpr states; insertion codes are kept."""
    kept = {
        "Protein_chain_A": [t.TprResidue(7, "")],
        "SOL": [t.TprResidue(598, "")],
        "Ion_chain_B": [t.TprResidue(42, "B")],
    }
    assert t.tpr_residues(gmx_universe(), kept) == [
        t.TprResidue(1, ""),
        t.TprResidue(2, ""),
        t.TprResidue(3, ""),
        t.TprResidue(4, "B"),
    ]


def test_ions_alone_are_numbered_from_one():
    """ions.tpr: three NA each stated as 598; gmx writes 1, 2, 3."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, residues = t.read_tpr(os.path.join(TPR, "ions.tpr"))
    assert [r.number for r in residues] == [1, 2, 3]


def test_one_molecule_keeps_its_numbers():
    """one.tpr: a single molecule is never renumbered (gmx keeps them)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, residues = t.read_tpr(os.path.join(TPR, "one.tpr"))
    assert [r.number for r in residues] == [-11, 33, 34, 34, 10002]
    assert [r.icode for r in residues] == ["", "", "", "A", ""]


def test_a_lone_ion_keeps_its_number():
    """One molecule in all, of one residue: kept, like gmx."""
    u = universe(
        [("NA", "NA", 1, 22.99, 1.0, "Na")], [("NA", 0)], [0]
    )
    assert t.tpr_residues(u, {"NA": [t.TprResidue(598, "")]}) == [
        t.TprResidue(598, "")
    ]


def test_ions_after_negative_numbers_start_at_one():
    """neg.tpr: P (ALA -5, GLY -4), then two NA stated as 598; gmx writes
    the NA as 1 and 2, not -3 and -2."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, residues = t.read_tpr(os.path.join(TPR, "neg.tpr"))
    assert [r.number for r in residues] == [-5, -4, 1, 2]


def test_tpr_residues_without_a_molecule_type_fails():
    u = gmx_universe()
    with pytest.raises(ValueError, match="no residue numbers for"):
        t.tpr_residues(u, {})


def test_tpr_residues_with_too_few_fails():
    kept = {"Protein_chain_A": [], "SOL": [], "Ion_chain_B": []}
    with pytest.raises(ValueError, match="states 0 residues"):
        t.tpr_residues(gmx_universe(), kept)


def test_from_universe_wants_one_number_per_residue():
    u = gmx_universe()
    with pytest.raises(ValueError, match="1 residue numbers for 4 residues"):
        t.from_universe(u, [t.TprResidue(1, "")])


def test_gromacs_tables_take_the_tpr_s_numbers(tmp_path):
    """write_gromacs_atom_tables reads the .tpr with read_tpr."""
    write_xtc(tmp_path / "full.xtc", 15)
    c.write_gromacs_atom_tables(RESNUM_TPR, str(tmp_path), False)
    full = t.read_table(str(tmp_path / "full.atoms.tsv"))
    assert [r.resnum for r in full.rows] == CHAIN_NUMS * 2 + ION_NUMS
    assert [r.icode for r in full.rows] == CHAIN_CODES * 2 + [""] * 3


@needs_gmx
def test_gromacs_path_table_numbers_match_gmx_s_pdb(tmp_path):
    """resnum.top + resnum.gro: grompp builds the .tpr, gmx writes
    full.pdb with the .tpr's numbers (10002 wraps to 2 there), and the
    table now has the same ones (mdrepo-rs#141)."""
    for name in ("resnum.top", "resnum.gro"):
        shutil.copy(os.path.join(TPR, name), tmp_path / name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(str(tmp_path / "resnum.gro"))
        with mda.Writer(str(tmp_path / "resnum.xtc"), len(u.atoms)) as w:
            w.write(u.atoms)
    r = run(
        tmp_path,
        "--top", "resnum.top",
        "--traj", "resnum.xtc",
        "--coord", "resnum.gro",
        "--outdir", "out",
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = tmp_path / "out"
    full = t.read_table(str(out / "full.atoms.tsv"))
    assert [r.resnum for r in full.rows] == CHAIN_NUMS * 2 + ION_NUMS
    pdb = [
        (int(line[22:26]), line[26].strip())
        for line in open(out / "full.pdb")
        if line.startswith(("ATOM", "HETATM"))
    ]
    nums = [r.resnum for r in full.rows]
    wrap = [n % 10000 if n > 9999 else n for n in nums]
    assert pdb == list(zip(wrap, [r.icode for r in full.rows]))
