"""The GROMACS minimal files are built without reading a PDB (mdrepo-rs#141)

minimal.pdb, minimal.xtc and minimal.gro used to start from full.pdb:
trjconv took the minimal atoms' coordinates from it, editconf rotated them
to the principal axes into minimal.pdb, and minimal.xtc was fitted onto that
PDB. A full.pdb whose coordinates do not fit the PDB's columns (past
9,999.999 Å, or below -999.999 Å) was read wrong without an error, so
minimal.pdb and the fit were garbage while the script exited 0.

Now the frame comes from full.xtc, by position, and the rotated reference is
a .g96 (fixed columns, GROMACS's single precision). minimal.pdb is written
from it as an output only. fit_xtc.py, the fallback fit, reads the .g96.

Systems are built with the helpers of test_gromacs_without_water.py.
"""

import io
import os
import sys
import warnings

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.dirname(HERE)
sys.path.insert(0, PYDIR)
sys.path.insert(0, HERE)

import cpptraj_gmx_traj_manipulation as c  # noqa: E402
import fit_xtc  # noqa: E402
import test_gromacs_without_water as gw  # noqa: E402

needs_gmx = gw.needs_gmx

# 10 atoms without water: xtc compresses frames of more than 9 atoms to
# 0.001 nm, as in every real system (see the last real-run test)
LAYOUT = ["LIG"] * 4 + ["NA", "CL"] + ["SOL"] * 3
N_LIG = 4
BOND = 1.529  # Å, LIG C1-C2 in molecule_atoms
XTC_STEP = 0.011  # Å: full.xtc keeps each coordinate in 0.01 Å steps


def gro_atoms(path):
    """(name, resname, xyz Å) of a .gro"""
    lines = open(path).read().splitlines()
    n = int(lines[1])
    return [
        (
            line[10:15].strip(),
            line[5:10].strip(),
            np.array(
                [float(line[20:28]), float(line[28:36]), float(line[36:44])]
            )
            * 10.0,
        )
        for line in lines[2 : 2 + n]
    ]


def g96_names(path):
    out, inside = [], False
    for line in open(path):
        key = line.strip()
        if key == "POSITION":
            inside = True
        elif key == "END" and inside:
            break
        elif inside:
            out.append((line[12:17].strip(), line[6:11].strip()))
    return out


def xtc_frames(path):
    import MDAnalysis as mda

    return [
        ts.positions.astype(np.float64).copy()
        for ts in mda.coordinates.XTC.XTCReader(str(path))
    ]


def lig_bond_lengths(xyz):
    """C1-C2 of each LIG; the minimal atoms are the LIGs (ions and water
    are dropped), C1 and C2 in turn."""
    return [
        float(np.linalg.norm(xyz[i + 1] - xyz[i]))
        for i in range(0, len(xyz), 2)
    ]


def write_traj_times(path, atoms, keep, times, box, shift=None):
    """An .xtc of `keep` with the given frame times; in frame k, kept atom
    i is moved by shift[k][i] (nm) when given."""
    import MDAnalysis as mda

    kept = [i for i in range(len(atoms)) if i in keep]
    xyz = np.array([atoms[i][2] for i in kept]) * 10.0
    u = mda.Universe.empty(len(kept), trajectory=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mda.Writer(str(path), len(kept)) as w:
            for k, t in enumerate(times):
                u.trajectory.ts.time = t
                u.dimensions = [box * 10] * 3 + [90] * 3
                move = 0.0
                if shift and k in shift:
                    move = np.zeros_like(xyz)
                    for i, d in shift[k].items():
                        move[i] = np.array(d) * 10.0
                u.atoms.positions = xyz + move
                w.write(u.atoms)
    return str(path)


def process_tpr(
    tmp_path, traj_box=gw.BOX, times=(0.0, 10.0, 20.0), shift=None
):
    """LAYOUT with a .tpr built in a 3 nm box; the trajectory (every atom
    but water) carries `traj_box`, which is the box trjconv centres in."""
    atoms = gw.build(tmp_path, LAYOUT)
    tpr = gw.grompp(tmp_path)
    traj = write_traj_times(
        tmp_path / "traj.xtc",
        atoms,
        set(gw.not_water(atoms)),
        times,
        traj_box,
        shift,
    )
    r = gw.run(
        tmp_path,
        "--top",
        tpr,
        "--tpr",
        tpr,
        "--traj",
        traj,
        "--outdir",
        "out",
    )
    return r, atoms, tmp_path / "out"


# --- the bash ------------------------------------------------------------------


def minimal_bash():
    f = io.StringIO()
    c.write_minimal_commands(f, "/nonexistent", lipid_present=False)
    return f.getvalue()


def test_the_minimal_bash_reads_no_pdb():
    text = minimal_bash()
    assert "full.pdb" not in text
    assert "-s $OUTDIR/minimal.pdb" not in text
    assert "-f $OUTDIR/minimal_temp.pdb" not in text
    assert "-f $OUTDIR/min_princ.pdb" not in text


def test_the_minimal_frame_is_frame_1_of_full_xtc_by_position():
    text = minimal_bash()
    assert "printf '[ frames ]\\n1\\n' > $OUTDIR/first_frame.ndx" in text
    assert (
        "$GMX trjconv -s $STRUCT_REF -f $OUTDIR/full.xtc "
        "-n $OUTDIR/index_minimal.ndx -o $OUTDIR/minimal_temp.gro "
        "-fr $OUTDIR/first_frame.ndx" in text
    )


def test_the_rotation_and_fit_use_the_g96():
    text = minimal_bash()
    assert (
        "editconf -f $OUTDIR/minimal_temp.gro -o $OUTDIR/min_princ.g96 -princ"
        in text
    )
    assert (
        "editconf -f $OUTDIR/min_princ.g96 -o $OUTDIR/minimal.g96 -rotate 0 0 90"
        in text
    )
    assert (
        "trjconv -s $OUTDIR/minimal.g96 -f $OUTDIR/minimal_temp.xtc" in text
    )
    # minimal.pdb is written from it, after the rotation, as an output
    written = text.index(
        "editconf -f $OUTDIR/minimal.g96 -o $OUTDIR/minimal.pdb"
    )
    assert written > text.index("-rotate 0 0 90")


def test_without_a_tpr_minimal_gro_comes_from_the_g96():
    text = minimal_bash()  # no full.tpr in /nonexistent
    assert (
        "$GMX trjconv -s $OUTDIR/minimal.g96 -f $OUTDIR/minimal.xtc "
        "-o $OUTDIR/minimal.gro -dump 0" in text
    )


def test_the_lipid_files_are_built_the_same_way(tmp_path):
    script = c.write_gromacs_bash(
        str(tmp_path / "missing.tpr"),
        str(tmp_path / "traj.xtc"),
        str(tmp_path / "missing.tpr"),
        None,
        str(tmp_path / "out"),
        True,
        "/bin/false",  # full.gro from the .tpr fails: only a warning
    )
    text = open(script).read()
    assert "full.pdb" not in text.split("STRUCT_REF=$TOP")[1]
    assert (
        "-n $OUTDIR/index.ndx -o $OUTDIR/minimal_lipid_temp.gro "
        "-fr $OUTDIR/first_frame.ndx" in text
    )
    assert "-o $OUTDIR/minimal_lipid.g96 -rotate 0 0 90" in text
    assert (
        "trjconv -s $OUTDIR/minimal_lipid.g96 -f $OUTDIR/minimal_lipid_temp.xtc"
        in text
    )
    assert (
        "rm -f $OUTDIR/minimal_lipid_temp.xtc $OUTDIR/minimal_lipid_temp.gro "
        "$OUTDIR/minlip_princ.g96" in text
    )


# --- real runs -----------------------------------------------------------------


@needs_gmx
def test_a_full_pdb_past_its_columns_still_gives_a_right_minimal(tmp_path):
    """A 2,100 nm box: trjconv centres the molecules near 1,050 nm, so
    full.pdb's coordinates run together (10496.98610500.000...). Before
    #141 minimal.pdb read them as other numbers and minimal.xtc's first
    frame had both LIG bonds at 0 Å; the script still exited 0."""
    r, atoms, out = process_tpr(tmp_path, traj_box=2100.0)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    # the case is real: full.pdb cannot be read by columns
    first = next(l for l in open(out / "full.pdb") if l.startswith("ATOM"))
    assert " " not in first[30:54]  # x, y, z run together

    ref = fit_xtc.g96_positions(str(out / "minimal.g96"))
    assert len(ref) == 2 * N_LIG
    assert lig_bond_lengths(ref) == pytest.approx(
        [BOND] * N_LIG, abs=XTC_STEP
    )
    assert np.abs(ref).max() > 9999  # past the PDB's columns, kept here

    for k, xyz in enumerate(xtc_frames(out / "minimal.xtc")):
        assert lig_bond_lengths(xyz) == pytest.approx(
            [BOND] * N_LIG, abs=0.02
        ), k
        # fitted onto the reference: the rigid molecules land on it
        assert np.abs(xyz - ref).max() < 0.02, k


@needs_gmx
def test_minimal_pdb_is_the_g96_written_out(tmp_path):
    r, atoms, out = process_tpr(tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ref = fit_xtc.g96_positions(str(out / "minimal.g96"))
    pdb = gw.pdb_xyz(out / "minimal.pdb")
    assert np.abs(pdb - ref).max() <= 0.0006  # the PDB's 0.001 Å rounding
    assert [n for n, _ in gw.pdb_atoms(out / "minimal.pdb")] == [
        n for n, _ in g96_names(out / "minimal.g96")
    ]
    assert (
        gw.pdb_atoms(out / "minimal.pdb")
        == [("C1", "LIG"), ("C2", "LIG")] * N_LIG
    )


@needs_gmx
def test_the_frame_is_the_first_even_when_another_is_nearer_t0(tmp_path):
    """Frame 2 has t = 0, and in it the last LIG is moved 0.5 nm; `-dump 0`
    would take it. The minimal frame must be frame 1 (here t = 100 ps), as
    the mmCIF's coordinates are frame 1 of full.xtc."""
    last = 2 * N_LIG - 2  # its C1, C2 among the kept atoms
    shift = {1: {last: (0.5, 0.5, 0.5), last + 1: (0.5, 0.5, 0.5)}}
    r, atoms, out = process_tpr(tmp_path, times=(100.0, 0.0), shift=shift)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    temp = np.array([a[2] for a in gro_atoms(out / "minimal_temp.gro")])
    full = xtc_frames(out / "full.xtc")
    n = 2 * N_LIG
    assert np.abs(temp - full[0][:n]).max() < 0.001  # the same numbers
    assert np.abs(temp - full[1][:n]).max() > 1.0


@needs_gmx
def test_every_output_but_minimal_gro_matches_the_old_route(tmp_path):
    """The old route, run by hand with the same gmx commands on full.pdb,
    gives the same minimal.pdb; minimal.xtc differs by at most one xtc
    step (0.01 Å) from the more precise reference."""
    old_route_matches(tmp_path, LAYOUT, exact=True)


@needs_gmx
def test_with_nine_atoms_or_fewer_the_gro_rounds_to_0_01_angstrom(tmp_path):
    """xtc keeps raw floats for a frame of 9 atoms or fewer, which the
    .gro rounds to 0.001 nm (0.005 Å at most); every bigger frame is
    already in 0.001 nm steps, so the .gro loses nothing."""
    old_route_matches(
        tmp_path, ["LIG", "LIG", "NA", "CL", "SOL"], exact=False
    )


def old_route_matches(tmp_path, layout, exact):
    atoms = gw.build(tmp_path, layout)
    tpr = gw.grompp(tmp_path)
    traj = write_traj_times(
        tmp_path / "traj.xtc",
        atoms,
        set(gw.not_water(atoms)),
        (0.0, 10.0, 20.0),
        gw.BOX,
    )
    r = gw.run(
        tmp_path,
        "--top",
        tpr,
        "--tpr",
        tpr,
        "--traj",
        traj,
        "--outdir",
        "out",
    )
    out = tmp_path / "out"
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    import subprocess

    tpr = str(tmp_path / "topol.tpr")
    n = (
        sum(1 for l in open(out / "index_minimal.ndx") if l.startswith("["))
        - 1
    )

    def gmx(*args, stdin=""):
        p = subprocess.run(
            ["gmx", *args],
            input=stdin,
            capture_output=True,
            text=True,
            cwd=out,
        )
        assert p.returncode == 0, p.stderr[-2000:]

    gmx("trjconv", "-s", tpr, "-f", "full.pdb", "-n", "index_minimal.ndx",
        "-o", "old_temp.pdb", "-dump", "0", stdin=f"{n}\n")  # fmt: skip
    gmx(
        "editconf",
        "-f",
        "old_temp.pdb",
        "-o",
        "old_princ.pdb",
        "-princ",
        stdin="1\n",
    )
    gmx(
        "editconf",
        "-f",
        "old_princ.pdb",
        "-o",
        "old_minimal.pdb",
        "-rotate",
        "0",
        "0",
        "90",
    )
    old, new = gw.pdb_xyz(out / "old_minimal.pdb"), gw.pdb_xyz(
        out / "minimal.pdb"
    )
    if exact:
        assert np.array_equal(old, new)
        assert (
            open(out / "old_minimal.pdb").read().splitlines()[2:]
            == open(out / "minimal.pdb").read().splitlines()[2:]
        )  # after the TITLE/REMARK header
    else:
        assert 0 < np.abs(old - new).max() <= 0.0051
    gmx("trjconv", "-s", "old_minimal.pdb", "-f", "minimal_temp.xtc",
        "-o", "old_minimal.xtc", "-fit", "rot+trans", stdin="0\n0\n")  # fmt: skip
    for a, b in zip(
        xtc_frames(out / "old_minimal.xtc"), xtc_frames(out / "minimal.xtc")
    ):
        assert np.abs(a - b).max() <= (0.011 if exact else 0.06)


@needs_gmx
def test_a_gro_with_no_top_takes_the_cpptraj_route(tmp_path):
    """No .tpr can be built (no .top): cpptraj wraps, full.pdb is the
    names source ($STRUCT_REF), and the minimal files still come from
    full.xtc through the .g96."""
    atoms = gw.build(tmp_path, LAYOUT)
    sub = tmp_path / "gro_only"
    sub.mkdir()
    os.rename(tmp_path / "conf.gro", sub / "conf.gro")
    traj = gw.write_traj(sub / "traj.xtc", atoms, set(range(len(atoms))))
    r = gw.run(sub, "--top", "conf.gro", "--traj", traj, "--outdir", "out")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = sub / "out"
    assert "cpptraj -i" in open(out / "process_gmx.sh").read()
    ref = fit_xtc.g96_positions(str(out / "minimal.g96"))
    assert lig_bond_lengths(ref) == pytest.approx(
        [BOND] * N_LIG, abs=XTC_STEP
    )
    assert [n for n, _ in gw.pdb_atoms(out / "minimal.pdb")] == [
        "C1",
        "C2",
    ] * N_LIG
    for xyz in xtc_frames(out / "minimal.xtc"):
        assert np.abs(xyz - ref).max() < 0.02
    names = [a[0] for a in gro_atoms(out / "minimal.gro")]
    assert names == ["C1", "C2"] * N_LIG


# --- fit_xtc.py and the .g96 ---------------------------------------------------


def write_g96(path, xyz_nm, block="POSITION"):
    lines = ["TITLE", "t", "END", block]
    for i, (x, y, z) in enumerate(xyz_nm, 1):
        if block == "POSITION":
            lines.append(
                f"{1:5d} {'LIG':<5} {'C' + str(i):<5}{i:7d}{x:15.9f}{y:15.9f}{z:15.9f}"
            )
        else:
            lines.append(f"{x:15.9f}{y:15.9f}{z:15.9f}")
    lines += ["END", "BOX", "   3.0   3.0   3.0", "END"]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_g96_positions_reads_columns_that_run_together(tmp_path):
    xyz = np.array([[-1050.0, 1049.698974609, 1050.0], [0.1, -0.2, 0.3]])
    p = write_g96(tmp_path / "a.g96", xyz)
    assert "1-1050.000000000" in open(p).read()  # no space to split on
    assert np.allclose(fit_xtc.g96_positions(p), xyz * 10.0)


def test_g96_positions_reads_positionred(tmp_path):
    xyz = np.array([[1.0, 2.0, 3.0], [-4.5, 5.25, -6.125]])
    p = write_g96(tmp_path / "a.g96", xyz, block="POSITIONRED")
    assert np.allclose(fit_xtc.g96_positions(p), xyz * 10.0)


def test_g96_positions_refuses_a_file_with_no_positions(tmp_path):
    p = tmp_path / "a.g96"
    p.write_text("TITLE\nt\nEND\nBOX\n 3 3 3\nEND\n")
    with pytest.raises(SystemExit, match="no POSITION block"):
        fit_xtc.g96_positions(str(p))


def unit_traj(tmp_path, ref_nm, frames=3):
    """Frames of `ref_nm` rotated about z and moved; box kept."""
    import MDAnalysis as mda

    ref = np.asarray(ref_nm) * 10.0
    u = mda.Universe.empty(len(ref), trajectory=True)
    path = str(tmp_path / "in.xtc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mda.Writer(path, len(ref)) as w:
            for k in range(frames):
                th = np.radians(20 * (k + 1))
                rot = np.array(
                    [
                        [np.cos(th), -np.sin(th), 0],
                        [np.sin(th), np.cos(th), 0],
                        [0, 0, 1],
                    ]
                )
                u.trajectory.ts.time = 10.0 * k
                u.dimensions = [40, 40, 40, 90, 90, 90]
                u.atoms.positions = ref @ rot.T + [k, 2 * k, -k]
                w.write(u.atoms)
    return path


def test_fit_onto_a_g96_undoes_the_rigid_motion(tmp_path):
    ref_nm = np.array(
        [[0.1, 0.2, 0.3], [0.5, 0.1, 0.2], [0.3, 0.6, 0.1], [0.2, 0.2, 0.9]]
    )
    g96 = write_g96(tmp_path / "ref.g96", ref_nm)
    traj = unit_traj(tmp_path, ref_nm)
    out = str(tmp_path / "out.xtc")
    assert fit_xtc.fit(g96, traj, out) == 3
    for xyz in xtc_frames(out):
        assert np.abs(xyz - ref_nm * 10.0).max() < 0.02


def test_fit_refuses_a_reference_of_another_size(tmp_path):
    ref_nm = np.array([[0.1, 0.2, 0.3], [0.5, 0.1, 0.2], [0.3, 0.6, 0.1]])
    traj = unit_traj(tmp_path, ref_nm)
    g96 = write_g96(tmp_path / "ref.g96", ref_nm[:2])
    with pytest.raises(SystemExit, match="has 3 atoms"):
        fit_xtc.fit(g96, traj, str(tmp_path / "out.xtc"))
