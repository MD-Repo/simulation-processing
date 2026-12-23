"""Tests for pdb_coordinates / read_coordinates in cpptraj_gmx_traj_manipulation.py

simulation-processing#73: full.gro was not written for a PDB whose residue
numbers wrap at 9999 (any GROMACS trjconv box with more than 9,999
residues). The NAMD path loaded the coordinate file with pmd.load_file, and
ParmEd 4.3.1 keys atoms on the raw residue number, so the wrapped file has
duplicate keys and fails with "Coordinate mismatch in model 1". Seen on
zenodo 11780149 (KCNJ11_qty_water, KCNN4_qty_water), 2026-12-11.

The fix follows mdrepo-rs#141 decision 2: from a PDB we take only the
coordinates and the box. pdb_coordinates reads columns 31-54 and CRYST1 and
nothing else, so wrapped residue numbers, wrapped serials, a missing chain ID
and odd residue names cannot matter.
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

import cpptraj_gmx_traj_manipulation as c  # noqa: E402

MM = os.path.join(HERE, "inputs", "mmcif")
NOBOX = os.path.join(HERE, "inputs", "nobox_dcd")
SCRIPT = os.path.join(PYDIR, "cpptraj_gmx_traj_manipulation.py")

needs_cpptraj = pytest.mark.skipif(
    shutil.which("cpptraj") is None, reason="cpptraj not on PATH"
)

CRYST1 = (
    "CRYST1   50.000   60.000   70.000  90.00  90.00 120.00 P 1           1\n"
)


def atom(serial, name, resname, resnum, xyz, chain=" ", record="ATOM  "):
    """One PDB atom line in the standard columns."""
    x, y, z = xyz
    return (
        f"{record}{serial % 100000:5d} {name:<4} {resname:<3} {chain}"
        f"{resnum % 10000:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n"
    )


def waters(n):
    """n waters, no chain ID, residue numbers modulo 10000 like trjconv."""
    lines, serial, xyz = [], 1, []
    for i in range(1, n + 1):
        for name, dx in (("OW", 0.0), ("HW1", 0.6), ("HW2", -0.6)):
            p = ((i % 40) + dx, float((i // 40) % 40), float(i // 1600))
            lines.append(atom(serial, name, "SOL", i, p))
            xyz.append(p)
            serial += 1
    return lines, xyz


def write(path, text):
    path.write_text(text)
    return str(path)


def close(a, b, tol=1e-6):
    return len(a) == len(b) and all(
        abs(p - q) <= tol for u, v in zip(a, b) for p, q in zip(u, v)
    )


# --- is_pdb -------------------------------------------------------------------
@pytest.mark.parametrize("name", ["a.pdb", "A.PDB", "d/x.Pdb", "a.ent"])
def test_pdb_names(name):
    assert c.is_pdb(name)


@pytest.mark.parametrize(
    "name",
    ["a.cif", "a.mmcif", "a.gro", "a.crd", "a.rst7", "a.pdb.gz", "", None],
)
def test_other_names(name):
    assert not c.is_pdb(name)


# --- the #73 file shape ---------------------------------------------------------
def test_wrapped_residue_numbers_are_read(tmp_path):
    lines, xyz = waters(10_005)
    f = write(
        tmp_path / "w.pdb",
        CRYST1 + "MODEL        1\n" + "".join(lines) + "TER\nENDMDL\n",
    )
    got, box = c.pdb_coordinates(f)
    assert len(got) == 30_015
    assert close(got, xyz, 1e-3)
    assert box == [50.0, 60.0, 70.0, 90.0, 90.0, 120.0]


def test_parmed_still_refuses_the_wrapped_file(tmp_path):
    """Why the reader exists. ParmEd checks the count at ENDMDL, so the
    failure needs MODEL/ENDMDL, which trjconv always writes; without them
    ParmEd reads the same atoms correctly. If a ParmEd release fixes this,
    the test says so; the reader is still right (it never reads residue
    fields)."""
    lines, _ = waters(10_005)
    body = CRYST1 + "MODEL        1\n" + "".join(lines) + "TER\nENDMDL\n"
    f = write(tmp_path / "w.pdb", body)
    with pytest.raises(pmd.exceptions.PDBError, match="Coordinate mismatch"):
        pmd.load_file(f)


def test_serials_past_99999_are_read(tmp_path):
    lines, xyz = waters(34_000)  # 102,000 atoms: serials wrap to 0
    f = write(tmp_path / "big.pdb", "".join(lines))
    got, box = c.pdb_coordinates(f)
    assert len(got) == 102_000
    assert close(got[-3:], xyz[-3:], 1e-3)
    assert box is None


def test_asterisk_serials_are_read(tmp_path):
    """Some writers put ***** in the serial column past 99,999."""
    line = atom(1, "OW", "SOL", 1, (1.0, 2.0, 3.0))
    line = line[:6] + "*****" + line[11:]
    got, _ = c.pdb_coordinates(write(tmp_path / "a.pdb", line))
    assert got == [[1.0, 2.0, 3.0]]


def test_residue_fields_are_never_read(tmp_path):
    """4-letter names, chain IDs, insertion codes, junk in the residue
    number: none of it is coordinates."""
    rows = [
        "ATOM      1  OH2 TIP3W   1      11.000  12.000  13.000  1.00  0.00      WT1  O\n",
        "ATOM      2  CA  ALA AXXXXA     -1.500  -2.250   3.125  1.00  0.00           C\n",
        "HETATM    3 CL   CLA  9999    -999.999 999.999   0.000  1.00  0.00          CL\n",
    ]
    got, _ = c.pdb_coordinates(write(tmp_path / "a.pdb", "".join(rows)))
    assert got == [
        [11.0, 12.0, 13.0],
        [-1.5, -2.25, 3.125],
        [-999.999, 999.999, 0.0],
    ]


def test_hetatm_and_atom_keep_file_order(tmp_path):
    rows = [
        atom(1, "N", "ALA", 1, (1, 1, 1)),
        atom(2, "ZN", "ZN", 2, (2, 2, 2), record="HETATM"),
        atom(3, "CA", "ALA", 3, (3, 3, 3)),
    ]
    got, _ = c.pdb_coordinates(write(tmp_path / "a.pdb", "".join(rows)))
    assert got == [[1, 1, 1], [2, 2, 2], [3, 3, 3]]


def test_other_records_are_skipped(tmp_path):
    rows = [
        "REMARK    GENERATED BY TRJCONV\n",
        "TITLE     Protein in water t=   0.00000\n",
        atom(1, "N", "ALA", 1, (1, 2, 3)),
        "ANISOU    1  N   ALA     1     1000   2000   3000      0      0      0       N\n",
        "TER\n",
        "CONECT    1    2\n",
        "END\n",
    ]
    got, _ = c.pdb_coordinates(write(tmp_path / "a.pdb", "".join(rows)))
    assert got == [[1, 2, 3]]


def test_only_the_first_model_is_read(tmp_path):
    text = (
        CRYST1
        + "MODEL        1\n"
        + atom(1, "N", "ALA", 1, (1, 1, 1))
        + "ENDMDL\nMODEL        2\n"
        + atom(1, "N", "ALA", 1, (9, 9, 9))
        + atom(2, "CA", "ALA", 1, (8, 8, 8))
        + "ENDMDL\nEND\n"
    )
    got, box = c.pdb_coordinates(write(tmp_path / "a.pdb", text))
    assert got == [[1, 1, 1]]
    assert box[:3] == [50.0, 60.0, 70.0]


def test_an_endmdl_before_any_atom_does_not_end_the_read(tmp_path):
    text = "MODEL        1\nENDMDL\n" + atom(1, "N", "ALA", 1, (1, 1, 1))
    got, _ = c.pdb_coordinates(write(tmp_path / "a.pdb", text))
    assert got == [[1, 1, 1]]


# --- the box --------------------------------------------------------------------
def test_no_cryst1_is_no_box(tmp_path):
    _, box = c.pdb_coordinates(
        write(tmp_path / "a.pdb", atom(1, "N", "A", 1, (1, 1, 1)))
    )
    assert box is None


def test_an_unreadable_cryst1_is_no_box(tmp_path):
    text = "CRYST1   not a box\n" + atom(1, "N", "A", 1, (1, 1, 1))
    _, box = c.pdb_coordinates(write(tmp_path / "a.pdb", text))
    assert box is None


def test_the_placeholder_cell_is_kept_as_written(tmp_path):
    """CRYST1 1.0 1.0 1.0 is passed on as ParmEd would; usable_box() judges
    it later, as before."""
    text = "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n"
    _, box = c.pdb_coordinates(
        write(tmp_path / "a.pdb", text + atom(1, "N", "A", 1, (1, 1, 1)))
    )
    assert box == [1.0, 1.0, 1.0, 90.0, 90.0, 90.0]


def test_a_cryst1_after_the_atoms_is_ignored(tmp_path):
    text = atom(1, "N", "A", 1, (1, 1, 1)) + CRYST1
    _, box = c.pdb_coordinates(write(tmp_path / "a.pdb", text))
    assert box is None


# --- refusals ---------------------------------------------------------------------
def test_asterisk_coordinates_are_refused(tmp_path):
    line = atom(1, "N", "ALA", 1, (1, 2, 3))
    line = line[:30] + "********" + line[38:]
    with pytest.raises(
        ValueError, match=r"a\.pdb line 1: coordinates not numbers"
    ):
        c.pdb_coordinates(write(tmp_path / "a.pdb", line))


def test_shifted_columns_are_refused(tmp_path):
    """A 5-letter residue name written into the standard columns pushes
    everything right by one (the rafat cryo-EM 9PLO_R case)."""
    line = "ATOM      1  C1  A1CIU A   1      1.000   2.000   3.000  1.00  0.00           C\n"
    with pytest.raises(ValueError, match="line 1"):
        c.pdb_coordinates(write(tmp_path / "a.pdb", line))


def test_a_truncated_line_is_refused(tmp_path):
    line = atom(1, "N", "ALA", 1, (1, 2, 3))[:44] + "\n"
    with pytest.raises(ValueError, match="line 1"):
        c.pdb_coordinates(write(tmp_path / "a.pdb", line))


def test_the_error_names_the_right_line(tmp_path):
    good = atom(1, "N", "ALA", 1, (1, 2, 3))
    bad = good[:46] + "  x.yzw" + good[53:]
    with pytest.raises(ValueError, match="line 3"):
        c.pdb_coordinates(write(tmp_path / "a.pdb", "REMARK\n" + good + bad))


def test_no_atoms_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no ATOM or HETATM"):
        c.pdb_coordinates(write(tmp_path / "a.pdb", CRYST1 + "END\n"))


def test_an_empty_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no ATOM or HETATM"):
        c.pdb_coordinates(write(tmp_path / "a.pdb", ""))


# --- same answer as ParmEd where ParmEd works -----------------------------------
def test_matches_parmed_on_a_plain_pdb():
    pdb = os.path.join(MM, "ca.pdb")
    got, box = c.pdb_coordinates(pdb)
    want = pmd.load_file(pdb)
    assert close(got, want.coordinates.tolist())
    if want.box is None:
        assert box is None
    else:
        assert close([box], [list(want.box)])


def test_matches_parmed_on_an_unwrapped_water_box(tmp_path):
    lines, _ = waters(500)
    f = write(tmp_path / "w.pdb", CRYST1 + "".join(lines) + "END\n")
    got, box = c.pdb_coordinates(f)
    want = pmd.load_file(f)
    assert close(got, want.coordinates.tolist())
    assert close([box], [list(want.box)])


# --- read_coordinates: non-PDB files still go through ParmEd ---------------------
def test_read_coordinates_takes_a_pdb_by_column(tmp_path):
    lines, _ = waters(10_005)
    xyz, _ = c.read_coordinates(write(tmp_path / "w.pdb", "".join(lines)))
    assert len(xyz) == 30_015


def test_read_coordinates_reads_a_gro_with_parmed():
    gro = os.path.join(MM, "water.gro")
    xyz, box = c.read_coordinates(gro)
    want = pmd.load_file(gro)
    assert close(xyz.tolist(), want.coordinates.tolist())
    assert box is not None


def test_read_coordinates_reads_an_mmcif_with_parmed():
    cif = os.path.join(MM, "ca.mmcif")
    xyz, _ = c.read_coordinates(cif)
    pdb_xyz, _ = c.pdb_coordinates(os.path.join(MM, "ca.pdb"))
    assert close(xyz.tolist(), pdb_xyz, 1e-3)


# --- read_coordinates: one frame from a coordinate file (MDR00022148) -----------
# ParmEd gives a CHARMM .crd/.cor and an AMBER .rst7/.ncrst as (1, atoms, 3);
# the NAMD path took len() of that, 1, for the atom count, and wrote no gro.
COR = os.path.join(HERE, "inputs", "cor")


def ca_as(tmp_path, name, fmt):
    """ca.psf with ca.pdb's coordinates and a box, saved as `fmt`"""
    s = pmd.load_file(os.path.join(NOBOX, "ca.psf"))
    s.coordinates = pmd.load_file(os.path.join(MM, "ca.pdb")).coordinates
    s.box = [30, 30, 30, 90, 90, 90]
    path = str(tmp_path / name)
    s.save(path, format=fmt)
    return path


@pytest.mark.parametrize(
    "name, fmt",
    [("ca.crd", "charmmcrd"), ("ca.rst7", "rst7"), ("ca.ncrst", "ncrst")],
)
def test_read_coordinates_takes_the_frame_of_a_coordinate_file(
    tmp_path, name, fmt
):
    path = ca_as(tmp_path, name, fmt)
    assert pmd.load_file(path).coordinates.shape == (1, 94, 3)
    xyz, _ = c.read_coordinates(path)
    assert xyz.shape == (94, 3)
    want, _ = c.pdb_coordinates(os.path.join(MM, "ca.pdb"))
    assert close(xyz.tolist(), want, 1e-3)


def test_read_coordinates_keeps_a_structure_as_it_was(tmp_path):
    for name, fmt in [("ca.gro", "gro"), ("ca.cif", "cif")]:
        xyz, box = c.read_coordinates(ca_as(tmp_path, name, fmt))
        assert xyz.shape == (94, 3), name
        assert box is not None, name


def test_read_coordinates_reads_mdr00022148s_cor():
    """The real upload: 294 CA beads, a .cor with no box"""
    xyz, box = c.read_coordinates(os.path.join(COR, "A6NDU8_ca.cor"))
    assert xyz.shape == (294, 3)
    assert close([xyz[0].tolist()], [[28.274, 15.486, -6.585]], 1e-6)
    assert close([xyz[1].tolist()], [[29.208, 13.866, -9.978]], 1e-6)
    assert box is None
    assert len(pmd.load_file(os.path.join(COR, "A6NDU8_ca.psf")).atoms) == 294


def test_read_coordinates_refuses_a_file_without_coordinates(tmp_path):
    # a psf is a topology: ParmEd loads it, with no coordinates
    with pytest.raises(ValueError, match="has no coordinates"):
        c.read_coordinates(os.path.join(NOBOX, "ca.psf"))


@needs_cpptraj
@pytest.mark.parametrize(
    "name, fmt", [("ca.crd", "charmmcrd"), ("ca.rst7", "rst7")]
)
def test_namd_path_writes_full_gro_from_a_coordinate_file(
    tmp_path, name, fmt
):
    coord = ca_as(tmp_path, name, fmt)
    r = run(
        tmp_path,
        "--top",
        os.path.join(NOBOX, "ca.psf"),
        "--traj",
        os.path.join(NOBOX, "ca3.dcd"),
        "--coord",
        coord,
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stderr
    out = r.stdout + r.stderr
    assert "doesn't match topology" not in out
    assert "Could not generate" not in out
    for gro in ["full.gro", "minimal.gro"]:
        assert (tmp_path / "out" / gro).is_file(), out
    got, _ = gro_coords(tmp_path / "out" / "full.gro")
    want, _ = c.pdb_coordinates(os.path.join(MM, "ca.pdb"))
    assert close(got, want, 1e-2)


@needs_cpptraj
def test_namd_path_writes_full_gro_for_mdr00022148(tmp_path):
    """The real .psf + .cor, with a two-frame DCD made from the .cor"""
    import MDAnalysis as mda

    u = mda.Universe(
        os.path.join(COR, "A6NDU8_ca.psf"),
        os.path.join(COR, "A6NDU8_ca.cor"),
        format="CRD",
    )
    dcd = str(tmp_path / "two.dcd")
    with mda.Writer(dcd, n_atoms=u.atoms.n_atoms) as w:
        for _ in range(2):
            w.write(u.atoms)
    r = run(
        tmp_path,
        "--top",
        os.path.join(COR, "A6NDU8_ca.psf"),
        "--traj",
        dcd,
        "--coord",
        os.path.join(COR, "A6NDU8_ca.cor"),
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stderr
    out = r.stdout + r.stderr
    assert "doesn't match topology" not in out
    assert "Could not generate" not in out
    gro = tmp_path / "out" / "full.gro"
    assert gro.is_file(), out
    assert (tmp_path / "out" / "minimal.gro").is_file(), out
    got, _ = gro_coords(gro)
    assert len(got) == 294
    assert close([got[0]], [[28.274, 15.486, -6.585]], 1e-2)


# --- end to end: the NAMD path writes full.gro for a wrapped PDB -----------------
def run(cwd, *args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def gro_coords(path):
    lines = open(path).read().splitlines()
    n = int(lines[1])
    xyz = [
        [float(a[20:28]) * 10, float(a[28:36]) * 10, float(a[36:44]) * 10]
        for a in lines[2 : 2 + n]
    ]
    return xyz, lines[-1].split()


@needs_cpptraj
def test_namd_path_writes_full_gro_for_wrapped_residues(tmp_path):
    lines, xyz = waters(10_005)
    pdb = write(
        tmp_path / "w.pdb",
        CRYST1.replace("120.00", " 90.00")
        + "MODEL        1\n"
        + "".join(lines)
        + "TER\nENDMDL\n",
    )
    psf = str(tmp_path / "w.psf")
    gt = subprocess.run(
        [
            sys.executable,
            os.path.join(PYDIR, "generate_topology.py"),
            "-s",
            pdb,
            "-o",
            psf,
        ],
        capture_output=True,
        text=True,
    )
    assert gt.returncode == 0, gt.stderr
    r = run(
        tmp_path,
        "--top",
        psf,
        "--coord",
        pdb,
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stderr
    assert "Coordinate mismatch" not in r.stdout + r.stderr
    gro = tmp_path / "out" / "full.gro"
    assert gro.is_file(), r.stdout + r.stderr
    got, box = gro_coords(gro)
    assert len(got) == 30_015
    assert close(got, xyz, 1e-3 * 10)
    assert box == ["5.00000", "6.00000", "7.00000"]


@needs_cpptraj
def test_namd_path_outputs_unchanged_for_a_plain_pdb(tmp_path):
    """ca.psf + ca3.dcd + ca.pdb: what test_submitted_mmcif compares the
    mmCIF path against. The gro still carries ca.pdb's coordinates."""
    r = run(
        tmp_path,
        "--top",
        os.path.join(NOBOX, "ca.psf"),
        "--traj",
        os.path.join(NOBOX, "ca3.dcd"),
        "--coord",
        os.path.join(MM, "ca.pdb"),
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stderr
    got, _ = gro_coords(tmp_path / "out" / "full.gro")
    want, _ = c.pdb_coordinates(os.path.join(MM, "ca.pdb"))
    assert close(got, want, 1e-2)


# --- a structure whose atom count is not the topology's (#105) --------------------
# It was a warning and no full.gro, which mdr-process reported as "failed to
# create full.gro, minimal.gro".
def ca_with(tmp_path, natoms, name, fmt):
    """ca.pdb's first CA beads as `fmt`; past its 94, beads are repeated"""
    from parmed import Atom, Structure

    src = pmd.load_file(os.path.join(MM, "ca.pdb"))
    s = Structure()
    for i in range(natoms):
        s.add_atom(Atom(name="CA", atomic_number=6), "ALA", i + 1, "A")
    s.coordinates = [src.coordinates[i % 94] + i // 94 for i in range(natoms)]
    s.box = [30, 30, 30, 90, 90, 90]
    path = str(tmp_path / name)
    s.save(path, format=fmt)
    return path


def run_namd(tmp_path, coord, psf=None, traj=True):
    return run(
        tmp_path,
        "--top",
        psf or os.path.join(NOBOX, "ca.psf"),
        *(["--traj", os.path.join(NOBOX, "ca3.dcd")] if traj else []),
        "--coord",
        coord,
        "--outdir",
        str(tmp_path / "out"),
    )


@needs_cpptraj
@pytest.mark.parametrize("natoms", [1, 93, 95])
@pytest.mark.parametrize(
    "name, fmt",
    [
        ("s.pdb", "pdb"),
        ("s.crd", "charmmcrd"),
        ("s.rst7", "rst7"),
        ("s.ncrst", "ncrst"),
        ("s.gro", "gro"),
        ("s.cif", "cif"),
    ],
)
def test_namd_path_refuses_a_wrong_atom_count(tmp_path, natoms, name, fmt):
    r = run_namd(tmp_path, ca_with(tmp_path, natoms, name, fmt))
    assert r.returncode == 1, r.stdout + r.stderr
    # the submitted name, also for an mmCIF, which is read from a copy
    assert (
        f"{name} has {natoms} atoms, but the topology ca.psf has 94"
        in r.stderr
    )
    # it stops before the trajectory is converted
    assert not (tmp_path / "out" / "full.xtc").exists()


@needs_cpptraj
@pytest.mark.parametrize(
    "name, fmt",
    [
        ("s.pdb", "pdb"),
        ("s.crd", "charmmcrd"),
        ("s.rst7", "rst7"),
        ("s.ncrst", "ncrst"),
        ("s.gro", "gro"),
        ("s.cif", "cif"),
    ],
)
def test_namd_path_accepts_the_right_atom_count(tmp_path, name, fmt):
    r = run_namd(tmp_path, ca_with(tmp_path, 94, name, fmt))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "but the topology" not in r.stdout + r.stderr
    for out in ["full.gro", "minimal.gro", "full.xtc", "minimal.xtc"]:
        assert (tmp_path / "out" / out).is_file(), out


@needs_cpptraj
def test_namd_path_refuses_mdr00022148s_cor_with_another_psf(tmp_path):
    """A real .cor, 294 beads, beside a 94-bead topology"""
    r = run_namd(tmp_path, os.path.join(COR, "A6NDU8_ca.cor"))
    assert r.returncode == 1
    assert (
        "A6NDU8_ca.cor has 294 atoms, but the topology ca.psf has 94"
        in r.stderr
    )


@needs_cpptraj
def test_namd_path_refuses_a_wrong_atom_count_with_no_trajectory(tmp_path):
    r = run_namd(
        tmp_path, ca_with(tmp_path, 93, "s.rst7", "rst7"), traj=False
    )
    assert r.returncode == 1
    assert "s.rst7 has 93 atoms, but the topology ca.psf has 94" in r.stderr


@needs_cpptraj
def test_amber_path_does_not_read_the_submitted_atom_count(tmp_path):
    """With a prmtop the coordinates come from the trajectory's first frame,
    so a restart of another size changes nothing: the run still succeeds."""
    import MDAnalysis as mda
    import numpy as np

    top = os.path.join(HERE, "inputs", "chamber.parm7")
    natoms = len(pmd.load_file(top).atoms)
    u = mda.Universe.empty(natoms, trajectory=True)
    u.atoms.positions = np.random.default_rng(1).uniform(0, 30, (natoms, 3))
    dcd = str(tmp_path / "two.dcd")
    with mda.Writer(dcd, n_atoms=natoms) as w:
        for _ in range(2):
            w.write(u.atoms)
    assert natoms != 93
    r = run(
        tmp_path,
        "--top",
        top,
        "--traj",
        dcd,
        "--coord",
        ca_with(tmp_path, 93, "s.rst7", "rst7"),
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "out" / "full.gro").is_file()


# --- real data: zenodo 11780149 (the files in #73) -------------------------------
# Downloads 6 MB. Skipped unless MDREPO_NETWORK_TESTS=1.
KCNJ11 = "https://zenodo.org/records/11780149/files/KCNJ11_qty_water.pdb"


@pytest.mark.skipif(
    os.environ.get("MDREPO_NETWORK_TESTS") != "1",
    reason="downloads from Zenodo; set MDREPO_NETWORK_TESTS=1",
)
@needs_cpptraj
def test_kcnj11_full_gro_matches_the_deposited_pdb(tmp_path):
    import urllib.request

    pdb = str(tmp_path / "KCNJ11_qty_water.pdb")
    urllib.request.urlretrieve(KCNJ11, pdb)
    xyz, box = c.pdb_coordinates(pdb)
    assert len(xyz) == 79_366
    assert box[:3] == [92.556, 92.556, 92.556]
    with pytest.raises(pmd.exceptions.PDBError, match="Coordinate mismatch"):
        pmd.load_file(pdb)

    psf = str(tmp_path / "KCNJ11_qty_water.psf")
    gt = subprocess.run(
        [
            sys.executable,
            os.path.join(PYDIR, "generate_topology.py"),
            "-s",
            pdb,
            "-o",
            psf,
        ],
        capture_output=True,
        text=True,
    )
    assert gt.returncode == 0, gt.stderr
    r = run(
        tmp_path,
        "--top",
        psf,
        "--coord",
        pdb,
        "--outdir",
        str(tmp_path / "out"),
    )
    assert r.returncode == 0, r.stderr
    got, gbox = gro_coords(tmp_path / "out" / "full.gro")
    assert len(got) == 79_366
    assert close(got, xyz, 1e-3 * 10)
    assert gbox == ["9.25560", "9.25560", "9.25560"]
