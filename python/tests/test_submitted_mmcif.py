"""A submitted mmCIF as the structure file (mdrepo-rs#141 part 1).

Fixtures in inputs/mmcif/:

- ca.pdb: frame 1 of inputs/nobox_dcd/ca3.dcd (MDR00105222's CA-only PSF
  and DCD), written by cpptraj. ca.mmcif is the same 94 atoms as an mmCIF
  with both label_* and auth_* columns; ca_label.mmcif has label_* only,
  which is valid mmCIF and what ParmEd 4.3.1 cannot read.
- water.top/.gro/.xtc: three SPC/E waters (oplsaa from the GROMACS
  install), in a 3.2 nm box so grompp accepts the cut-off. water.mmcif is
  the same waters in A with label_* only and label_seq_id "." (as an mmCIF
  gives every non-polymer), no id-less columns ParmEd needs (model number,
  occupancy, B), and a _cell.

The end-to-end tests run the whole conversion script twice, once with the
PDB (or .gro) and once with the mmCIF, and require the same outputs. They
are skipped where cpptraj or gmx is not on PATH.
"""

import gzip
import os
import shutil
import subprocess
import sys

import numpy as np
import parmed as pmd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cpptraj_gmx_traj_manipulation as c  # noqa: E402
import submitted_mmcif as m  # noqa: E402

SCRIPT = os.path.join(
    os.path.dirname(HERE), "cpptraj_gmx_traj_manipulation.py"
)
MM = os.path.join(HERE, "inputs", "mmcif")
NOBOX = os.path.join(HERE, "inputs", "nobox_dcd")
CA_PDB = os.path.join(MM, "ca.pdb")
CA_CIF = os.path.join(MM, "ca.mmcif")
CA_LABEL = os.path.join(MM, "ca_label.mmcif")
WATER_CIF = os.path.join(MM, "water.mmcif")

needs_cpptraj = pytest.mark.skipif(
    shutil.which("cpptraj") is None, reason="cpptraj not on PATH"
)
needs_gmx = pytest.mark.skipif(
    shutil.which("gmx") is None, reason="gmx not on PATH"
)


def gz(src, dst):
    with open(src, "rb") as f, gzip.open(dst, "wb") as g:
        shutil.copyfileobj(f, g)
    return str(dst)


def write(path, text):
    path.write_text(text)
    return str(path)


def atom_site_text(cols, rows, head="data_t\n#\n"):
    return (
        head
        + "loop_\n"
        + "".join(f"_atom_site.{col}\n" for col in cols)
        + "".join(row + "\n" for row in rows)
        + "#\n"
    )


LABEL_COLS = [
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_comp_id",
    "label_asym_id",
    "label_seq_id",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
]


# --- is_mmcif ---------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    ["a.cif", "a.mmcif", "a.cif.gz", "a.mmcif.gz", "A.CIF", "dir/x.MmCif.GZ"],
)
def test_mmcif_names(name):
    assert m.is_mmcif(name)


@pytest.mark.parametrize(
    "name",
    ["a.pdb", "a.gro", "a.pdb.gz", "a.gz", "cif", "a.cif.bz2", "", None],
)
def test_other_names(name):
    assert not m.is_mmcif(name)


# --- residue_numbers ----------------------------------------------------------
def numbers(rows):
    # (seq, asym, comp, atom)
    return m.residue_numbers(rows, 0, 1, 2, 3)


def test_polymer_numbers_are_kept():
    rows = [
        ["5", "A", "ALA", "N"],
        ["5", "A", "ALA", "CA"],
        ["6", "A", "GLY", "N"],
    ]
    assert numbers(rows) == ["5", "5", "6"]


def test_waters_split_where_an_atom_name_repeats():
    rows = [
        [".", "B", "HOH", "O"],
        [".", "B", "HOH", "H1"],
        [".", "B", "HOH", "H2"],
        [".", "B", "HOH", "O"],
        [".", "B", "HOH", "H1"],
    ]
    assert numbers(rows) == ["1", "1", "1", "2", "2"]


def test_non_polymer_numbers_follow_the_polymer():
    rows = [
        ["7", "A", "ALA", "CA"],
        [".", "B", "LIG", "C1"],
        [".", "B", "LIG", "C2"],
        [".", "C", "NA", "NA"],
        [".", "C", "NA", "NA"],
    ]
    assert numbers(rows) == ["7", "8", "8", "9", "10"]


def test_a_chain_or_name_change_starts_a_residue():
    rows = [
        [".", "B", "CL", "CL"],
        [".", "C", "CL", "CL2"],
        [".", "C", "NA", "NA"],
    ]
    assert numbers(rows) == ["1", "2", "3"]


def test_question_mark_is_no_value_too():
    assert numbers([["?", "A", "K", "K"], ["?", "A", "K", "K"]]) == ["1", "2"]


def test_a_non_integer_seq_is_treated_as_no_value():
    assert numbers([["1A", "A", "X", "C"]]) == ["1"]


# --- prepare ----------------------------------------------------------------
def test_a_file_with_auth_columns_gains_nothing(tmp_path):
    out, added, _ = m.prepare(CA_CIF, str(tmp_path))
    assert added == []
    assert out == str(tmp_path / m.PREPARED_NAME)
    assert len(pmd.load_file(out).atoms) == 94


def test_label_only_parmed_cannot_read_it_as_is():
    """The reason for the module: if ParmEd ever reads label_* itself, the
    fill becomes a no-op and this test says so."""
    with pytest.raises(ValueError):
        pmd.load_file(CA_LABEL)


def test_label_only_is_filled_and_reads_like_the_pdb(tmp_path):
    out, added, _ = m.prepare(CA_LABEL, str(tmp_path))
    assert added == [
        "auth_atom_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_seq_id",
    ]
    got = pmd.load_file(out)
    want = pmd.load_file(CA_PDB)
    assert [a.name for a in got.atoms] == [a.name for a in want.atoms]
    assert [r.name for r in got.residues] == [r.name for r in want.residues]
    assert [r.number for r in got.residues] == [
        r.number for r in want.residues
    ]
    np.testing.assert_allclose(got.coordinates, want.coordinates, atol=1e-3)


def test_gzipped_gives_the_same_file(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    plain, _, _ = m.prepare(CA_LABEL, str(a))
    zipped, _, _ = m.prepare(gz(CA_LABEL, tmp_path / "x.mmcif.gz"), str(b))
    assert open(plain).read() == open(zipped).read()


def test_the_submitted_file_is_not_changed(tmp_path):
    before = open(CA_LABEL, "rb").read()
    m.prepare(CA_LABEL, str(tmp_path))
    assert open(CA_LABEL, "rb").read() == before


def test_water_needs_every_number_column(tmp_path):
    out, added, _ = m.prepare(WATER_CIF, str(tmp_path))
    assert added == [
        "auth_atom_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_seq_id",
        "pdbx_PDB_model_num",
        "occupancy",
        "B_iso_or_equiv",
    ]
    s = pmd.load_file(out)
    assert [r.number for r in s.residues] == [1, 2, 3]
    assert [a.name for a in s.residues[1].atoms] == ["OW", "HW1", "HW2"]
    np.testing.assert_allclose(s.box[:3], [32.0, 32.0, 32.0])


def test_question_marks_in_number_columns_are_replaced(tmp_path):
    cols = LABEL_COLS + ["occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num"]
    path = write(
        tmp_path / "q.cif",
        atom_site_text(
            cols,
            [
                "ATOM 1 C CA ALA A 1 1.0 2.0 3.0 ? . ?",
                "ATOM ? C CB ALA A 1 1.5 2.5 3.5 0.5 9.0 1",
            ],
        ),
    )
    out, added, _ = m.prepare(path, str(tmp_path))
    assert "occupancy" in added and "id" in added
    s = pmd.load_file(out)
    assert [a.occupancy for a in s.atoms] == [1.0, 0.5]
    assert [a.bfactor for a in s.atoms] == [0.0, 9.0]


def test_a_missing_id_column_is_numbered(tmp_path):
    cols = [col for col in LABEL_COLS if col != "id"]
    path = write(
        tmp_path / "noid.cif",
        atom_site_text(
            cols, ["ATOM C CA ALA A 1 1 2 3", "ATOM C CB ALA A 1 2 3 4"]
        ),
    )
    out, added, _ = m.prepare(path, str(tmp_path))
    assert "id" in added
    assert [a.number for a in pmd.load_file(out).atoms] == [1, 2]


def test_a_primed_name_survives_quoting(tmp_path):
    path = write(
        tmp_path / "rna.cif",
        atom_site_text(
            LABEL_COLS,
            ['ATOM 1 O "O5\'" A A 1 1 2 3', 'ATOM 2 C "C5\'" A A 1 2 3 4'],
        ),
    )
    out, _, _ = m.prepare(path, str(tmp_path))
    assert [a.name for a in pmd.load_file(out).atoms] == ["O5'", "C5'"]


def test_long_names_are_kept(tmp_path):
    """What a PDB cannot hold: 5-character atom and residue names."""
    path = write(
        tmp_path / "long.cif",
        atom_site_text(LABEL_COLS, ["HETATM 1 C C12AB POPCX L . 1 2 3"]),
    )
    out, _, _ = m.prepare(path, str(tmp_path))
    s = pmd.load_file(out)
    assert s.atoms[0].name == "C12AB"
    assert s.residues[0].name == "POPCX"


def test_big_coordinates_are_kept(tmp_path):
    """What a PDB cannot hold: a coordinate past 9999.999 A."""
    path = write(
        tmp_path / "far.cif",
        atom_site_text(
            LABEL_COLS, ["ATOM 1 C CA ALA A 1 12345.678 -9999.5 0"]
        ),
    )
    out, _, _ = m.prepare(path, str(tmp_path))
    np.testing.assert_allclose(
        pmd.load_file(out).coordinates[0], [12345.678, -9999.5, 0.0]
    )


def test_only_the_first_block_is_written(tmp_path):
    one = atom_site_text(
        LABEL_COLS, ["ATOM 1 C CA ALA A 1 1 2 3"], "data_one\n"
    )
    two = atom_site_text(
        LABEL_COLS, ["ATOM 1 C CA GLY A 1 4 5 6"], "data_two\n"
    )
    path = write(tmp_path / "two.cif", one + two)
    out, _, _ = m.prepare(path, str(tmp_path))
    text = open(out).read()
    assert "data_one" in text and "data_two" not in text
    assert pmd.load_file(out).residues[0].name == "ALA"


# --- prepare refuses what is not a usable mmCIF -----------------------------
def test_a_small_molecule_cif_is_refused(tmp_path):
    path = write(
        tmp_path / "small.cif",
        "data_x\n_cell.length_a 5.0\nloop_\n_atom_site_label\n"
        "_atom_site_fract_x\nC1 0.1\n",
    )
    with pytest.raises(ValueError, match="small-molecule CIF, not an mmCIF"):
        m.prepare(path, str(tmp_path))


def test_an_mmcif_with_no_atom_site_is_refused(tmp_path):
    path = write(tmp_path / "cell.cif", "data_x\n_cell.length_a 5.0\n")
    with pytest.raises(ValueError, match="cell.cif: has no _atom_site table"):
        m.prepare(path, str(tmp_path))


def test_no_coordinates_is_refused(tmp_path):
    cols = [col for col in LABEL_COLS if not col.startswith("Cartn")]
    path = write(
        tmp_path / "nc.cif", atom_site_text(cols, ["ATOM 1 C CA ALA A 1"])
    )
    with pytest.raises(ValueError, match="Cartn_x, Cartn_y, Cartn_z columns"):
        m.prepare(path, str(tmp_path))


def test_one_missing_coordinate_column_is_named(tmp_path):
    cols = [col for col in LABEL_COLS if col != "Cartn_z"]
    path = write(
        tmp_path / "nz.cif", atom_site_text(cols, ["ATOM 1 C CA ALA A 1 1 2"])
    )
    with pytest.raises(ValueError, match="has no Cartn_z column$"):
        m.prepare(path, str(tmp_path))


def test_no_names_at_all_is_refused(tmp_path):
    cols = [col for col in LABEL_COLS if col != "label_atom_id"]
    path = write(
        tmp_path / "nn.cif", atom_site_text(cols, ["ATOM 1 C ALA A 1 1 2 3"])
    )
    with pytest.raises(
        ValueError, match="neither auth_atom_id nor label_atom_id"
    ):
        m.prepare(path, str(tmp_path))


def test_an_empty_file_is_refused(tmp_path):
    path = write(tmp_path / "empty.cif", "")
    with pytest.raises(ValueError, match="empty.cif"):
        m.prepare(path, str(tmp_path))


def test_a_pdb_named_cif_is_refused(tmp_path):
    path = tmp_path / "pdb.cif"
    shutil.copy(CA_PDB, path)
    with pytest.raises(ValueError, match="pdb.cif"):
        m.prepare(str(path), str(tmp_path))


def test_a_gz_that_is_not_gzip_is_refused(tmp_path):
    path = tmp_path / "plain.cif.gz"
    shutil.copy(CA_CIF, path)
    with pytest.raises(ValueError, match="plain.cif.gz: could not be read"):
        m.prepare(str(path), str(tmp_path))


def test_a_refusal_writes_nothing(tmp_path):
    path = write(tmp_path / "empty.cif", "")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError):
        m.prepare(path, str(out))
    assert list(out.iterdir()) == []


# --- prepare_coordinates in the conversion script ---------------------------
@pytest.mark.parametrize("name", ["a.pdb", "a.gro", "a.crd", None])
def test_other_coordinates_pass_through(tmp_path, name):
    assert c.prepare_coordinates(name, "namd", str(tmp_path)) == name
    assert c.prepare_coordinates(name, "gromacs", str(tmp_path)) == name
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fmt", ["amber", "namd", "charmm"])
def test_cpptraj_paths_get_the_prepared_mmcif(tmp_path, fmt):
    got = c.prepare_coordinates(CA_LABEL, fmt, str(tmp_path))
    assert got == str(tmp_path / m.PREPARED_NAME)


def test_gromacs_gets_a_gro_like_the_submitted_one(tmp_path):
    got = c.prepare_coordinates(WATER_CIF, "gromacs", str(tmp_path))
    assert got == str(tmp_path / "submitted_structure.gro")
    want = open(os.path.join(MM, "water.gro")).read().splitlines()
    have = open(got).read().splitlines()
    # the title differs (ParmEd writes its own); every atom and the box agree
    assert have[1:] == want[1:]


def test_gromacs_without_a_cell_still_gets_a_box(tmp_path):
    text = open(WATER_CIF).read()
    text = "\n".join(
        line for line in text.splitlines() if not line.startswith("_cell")
    )
    path = write(tmp_path / "nocell.mmcif", text + "\n")
    out = tmp_path / "out"
    out.mkdir()
    got = c.prepare_coordinates(path, "gromacs", str(out))
    c.check_gro(got, 9)


def run_script(cwd, top, traj, coord, outdir="out"):
    return subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--top",
            top,
            "--traj",
            traj,
            "--coord",
            coord,
            "--outdir",
            outdir,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_an_unusable_mmcif_stops_the_script(tmp_path):
    bad = write(tmp_path / "bad.cif", "data_x\n_cell.length_a 5\n")
    r = run_script(
        tmp_path,
        os.path.join(NOBOX, "ca.psf"),
        os.path.join(NOBOX, "ca3.dcd"),
        bad,
    )
    assert r.returncode != 0
    assert "Cannot use the structure file" in r.stderr
    assert "bad.cif: has no _atom_site" in r.stderr
    assert not (tmp_path / "out" / "full.xtc").exists()


# --- end to end: the same outputs from a PDB and from an mmCIF --------------
OUTPUTS = [
    "full.xtc",
    "minimal.xtc",
    "full.pdb",
    "minimal.pdb",
    "full.gro",
    "minimal.gro",
]


@needs_cpptraj
@pytest.mark.parametrize(
    "coord", ["ca.mmcif", "ca_label.mmcif", "ca_label.mmcif.gz"]
)
def test_namd_path_mmcif_matches_the_pdb(tmp_path, coord):
    if coord.endswith(".gz"):
        src = gz(CA_LABEL, tmp_path / coord)
    else:
        src = os.path.join(MM, coord)
    psf = os.path.join(NOBOX, "ca.psf")
    dcd = os.path.join(NOBOX, "ca3.dcd")
    want = run_script(tmp_path, psf, dcd, CA_PDB, "pdb")
    have = run_script(tmp_path, psf, dcd, src, "cif")
    assert want.returncode == 0, want.stderr
    assert have.returncode == 0, have.stderr
    for name in OUTPUTS:
        a = (tmp_path / "pdb" / name).read_bytes()
        b = (tmp_path / "cif" / name).read_bytes()
        assert a == b, name


@needs_cpptraj
@needs_gmx
def test_gromacs_path_mmcif_matches_the_gro(tmp_path):
    for case in ("gro", "cif"):
        (tmp_path / case).mkdir()
        for name in ("water.top", "water.xtc"):
            shutil.copy(os.path.join(MM, name), tmp_path / case)
    shutil.copy(os.path.join(MM, "water.gro"), tmp_path / "gro")
    shutil.copy(WATER_CIF, tmp_path / "cif")
    want = run_script(tmp_path / "gro", "water.top", "water.xtc", "water.gro")
    have = run_script(
        tmp_path / "cif", "water.top", "water.xtc", "water.mmcif"
    )
    assert want.returncode == 0, want.stderr
    assert have.returncode == 0, have.stderr
    assert (
        "Generating from water.top + submitted_structure.gro" in have.stdout
    )
    assert (tmp_path / "cif" / "out" / "generated.tpr").is_file()
    for name in OUTPUTS:
        a = (tmp_path / "gro" / "out" / name).read_bytes()
        b = (tmp_path / "cif" / "out" / name).read_bytes()
        if name == "full.gro":
            # the submitted .gro is copied, title and all; ParmEd titles its own
            a, b = a.split(b"\n", 1)[1], b.split(b"\n", 1)[1]
        assert a == b, name


# --- real PDB entries that failed before (2,586 checked 2026-12-10) --------
#
# inputs/mmcif/1IBO, 1P9F, 5UKZ .cif.gz: unchanged NMR entries from the PDB
# archive (CC0), gzipped. Each failed in ParmEd after the first version of
# this module, while validate accepted it:
# - 1IBO: 20 models, and `_cell.length_a ?` (no crystal), which ParmEd
#   reads with float();
# - 1P9F: 20 models that do not hold the same atoms ("All frames must have
#   same number of atoms");
# - 5UKZ: `_pdbx_audit_support.grant_number '#2016-PR-191869'`, which
#   ParmEd's PdbxWriter writes back unquoted, so the prepared file was
#   unreadable.

REAL = {
    name: os.path.join(MM, f"{name}.cif.gz")
    for name in ("1IBO", "1P9F", "5UKZ")
}


def first_model_rows(path):
    """(model 1 row count, model count), read without ParmEd"""
    with gzip.open(path, "rt") as fh:
        rows = [
            line.split() for line in fh if line.startswith(("ATOM", "HETATM"))
        ]
    models = [row[-1] for row in rows]
    return models.count(models[0]), len(set(models))


@pytest.mark.parametrize("name", sorted(REAL))
def test_a_real_nmr_entry_loads_as_its_first_model(tmp_path, name):
    out, _, notes = m.prepare(REAL[name], str(tmp_path))
    first, models = first_model_rows(REAL[name])
    assert models > 1
    assert f"kept model 1 of {models}" in notes
    s = pmd.load_file(out)
    assert len(s.atoms) == first
    assert s.coordinates.shape == (first, 3)  # one frame


def test_a_cell_of_question_marks_is_dropped(tmp_path):
    out, _, notes = m.prepare(REAL["1IBO"], str(tmp_path))
    assert "no _cell: its values are not numbers" in notes
    assert "_cell." not in open(out).read()
    assert pmd.load_file(out).box is None


def test_a_numeric_cell_is_kept(tmp_path):
    # 1P9F's is the NMR placeholder 1.000 A cube: numbers, so kept as is
    out, _, notes = m.prepare(REAL["1P9F"], str(tmp_path))
    assert not any("_cell" in n for n in notes)
    np.testing.assert_allclose(pmd.load_file(out).box[:3], [1.0, 1.0, 1.0])


def test_parmeds_writer_breaks_a_hash_value():
    """The ParmEd bug KEPT_CATEGORIES works around; if a ParmEd release
    fixes it, this fails, and the note in submitted_mmcif can go."""
    import io
    from parmed.formats.pdbx import PdbxReader, PdbxWriter

    blocks = m.read_blocks(REAL["5UKZ"])
    support = blocks[0].getObj("pdbx_audit_support")
    assert support.getValue("grant_number", 0) == "#2016-PR-191869"
    buf = io.StringIO()
    PdbxWriter(buf).write(blocks)
    with pytest.raises(Exception, match="Missing data for item"):
        PdbxReader(io.StringIO(buf.getvalue())).read([])


def test_an_entry_with_a_hash_value_is_prepared(tmp_path):
    out, _, _ = m.prepare(REAL["5UKZ"], str(tmp_path))
    assert "2016-PR-191869" not in open(out).read()
    assert len(pmd.load_file(out).atoms) == first_model_rows(REAL["5UKZ"])[0]


def test_atoms_the_writer_cannot_write_are_refused(tmp_path):
    path = write(
        tmp_path / "w.cif",
        atom_site_text(LABEL_COLS, ["ATOM 1 C '#1' ALA A 1 1 2 3"]),
    )
    with pytest.raises(
        ValueError, match="w.cif: its atoms could not be written"
    ):
        m.prepare(path, str(tmp_path))
    assert not (tmp_path / m.PREPARED_NAME).exists()


def test_only_the_kept_categories_are_written(tmp_path):
    out, _, _ = m.prepare(REAL["5UKZ"], str(tmp_path))
    tags = {line.split(".")[0] for line in open(out) if line.startswith("_")}
    assert tags <= {"_atom_site", "_cell", "_symmetry"}, tags
    assert "_atom_site" in tags


@needs_cpptraj
@pytest.mark.parametrize("name", sorted(REAL))
def test_cpptraj_reads_a_prepared_real_entry(tmp_path, name):
    out, _, _ = m.prepare(REAL[name], str(tmp_path))
    cin = tmp_path / "c.in"
    cin.write_text(f"parm {out}\ntrajin {out}\nrun\n")
    r = subprocess.run(
        ["cpptraj", "-i", str(cin)], capture_output=True, text=True
    )
    assert "Read 1 frames" in r.stdout, r.stdout + r.stderr
    first, _ = first_model_rows(REAL[name])
    assert f"{first} atoms" in r.stdout


# --- first_model_only and drop_unusable_cell --------------------------------
def table_of(tmp_path, cols, rows):
    path = write(tmp_path / "t.cif", atom_site_text(cols, rows))
    return m.read_blocks(path)[0]


def test_no_model_column_keeps_every_row(tmp_path):
    block = table_of(tmp_path, LABEL_COLS, ["ATOM 1 C CA ALA A 1 1 2 3"] * 2)
    table = block.getObj("atom_site")
    assert m.first_model_only(table) == []
    assert table.getRowCount() == 2


def test_one_model_keeps_every_row(tmp_path):
    cols = LABEL_COLS + ["pdbx_PDB_model_num"]
    block = table_of(tmp_path, cols, ["ATOM 1 C CA ALA A 1 1 2 3 1"] * 3)
    assert m.first_model_only(block.getObj("atom_site")) == []


def test_the_first_model_need_not_be_1(tmp_path):
    cols = LABEL_COLS + ["pdbx_PDB_model_num"]
    rows = [
        "ATOM 1 C CA ALA A 1 1 2 3 7",
        "ATOM 2 C CB ALA A 1 1 2 3 7",
        "ATOM 1 C CA ALA A 1 1 2 3 8",
    ]
    table = table_of(tmp_path, cols, rows).getObj("atom_site")
    assert m.first_model_only(table) == ["kept model 7 of 2"]
    assert table.getRowCount() == 2


@pytest.mark.parametrize(
    "cell, kept",
    [
        ("10 10 10 90 90 90", True),
        ("10 10 10 90 90 ?", False),
        ("? ? ? ? ? ?", False),
        ("10 10 . 90 90 90", False),
    ],
)
def test_a_cell_is_kept_only_when_all_six_are_numbers(tmp_path, cell, kept):
    values = cell.split()
    head = "data_t\n" + "".join(
        f"_cell.{item} {value}\n" for item, value in zip(m.CELL_ITEMS, values)
    )
    path = write(
        tmp_path / "c.cif",
        head + atom_site_text(LABEL_COLS, ["ATOM 1 C CA ALA A 1 1 2 3"], ""),
    )
    block = m.read_blocks(path)[0]
    notes = m.drop_unusable_cell(block)
    assert (block.getObj("cell") is not None) == kept
    assert (notes == []) == kept


def test_a_cell_missing_an_item_is_dropped(tmp_path):
    path = write(
        tmp_path / "c.cif",
        "data_t\n_cell.length_a 10\n"
        + atom_site_text(LABEL_COLS, ["ATOM 1 C CA ALA A 1 1 2 3"], ""),
    )
    block = m.read_blocks(path)[0]
    assert m.drop_unusable_cell(block) != []
    assert block.getObj("cell") is None


# --- branches the first version left untested ---------------------------------
def test_some_auth_columns_present_only_the_missing_are_filled(tmp_path):
    cols = LABEL_COLS + ["auth_atom_id"]
    path = write(
        tmp_path / "p.cif",
        atom_site_text(cols, ["ATOM 1 C XX ALA A 5 1 2 3 CA"]),
    )
    out, added, _ = m.prepare(path, str(tmp_path))
    assert "auth_atom_id" not in added and "auth_comp_id" in added
    s = pmd.load_file(out)
    assert s.atoms[0].name == "CA"  # the file's own auth_atom_id wins
    assert s.residues[0].number == 5


def test_an_empty_atom_site_is_refused(tmp_path):
    path = write(tmp_path / "e.cif", atom_site_text(LABEL_COLS, []))
    with pytest.raises(ValueError, match="e.cif: _atom_site has no atoms"):
        m.prepare(path, str(tmp_path))


def test_a_gzipped_small_molecule_cif_is_called_that(tmp_path):
    src = write(
        tmp_path / "s.cif",
        "data_x\nloop_\n_atom_site_label\n_atom_site_fract_x\nC1 0.1\n",
    )
    path = gz(src, tmp_path / "s.cif.gz")
    with pytest.raises(ValueError, match="small-molecule CIF"):
        m.prepare(path, str(tmp_path))


@needs_cpptraj
@needs_gmx
def test_gromacs_path_reads_a_gzipped_mmcif(tmp_path):
    for name in ("water.top", "water.xtc"):
        shutil.copy(os.path.join(MM, name), tmp_path)
    gz(WATER_CIF, tmp_path / "water.mmcif.gz")
    r = run_script(tmp_path, "water.top", "water.xtc", "water.mmcif.gz")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out" / "generated.tpr").is_file()
    assert (tmp_path / "out" / "full.xtc").is_file()
