"""Tests for a GROMACS trajectory saved without its water (#79)

The trajectory holds fewer atoms than the .tpr. Before #79 the bash script
applied a make_ndx group numbered over the .tpr to the trajectory, which is
numbered over its own atoms, and the group also left out ions and lipids:
trjconv failed when water was not the last block (MDR00070849 and every
other GROMACS sim in MDR-108 batches b10-b14), full.xtc lost the ions when
it was, and a crystal water ahead of other molecules paired coordinates
with the wrong atoms. Now match_tpr_to_trajectory writes a .tpr of exactly
the trajectory's atoms and everything after uses it.

The systems here are built with gmx: LIG (two carbons, one bond), Na+, Cl-
and SPC/E waters (oplsaa), in several layouts.
"""

import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.dirname(HERE)
sys.path.insert(0, PYDIR)

import cpptraj_gmx_traj_manipulation as c  # noqa: E402

SCRIPT = os.path.join(PYDIR, "cpptraj_gmx_traj_manipulation.py")

needs_gmx = pytest.mark.skipif(
    shutil.which("gmx") is None, reason="gmx not on PATH"
)

TOP_HEAD = """#include "oplsaa.ff/forcefield.itp"
#include "oplsaa.ff/spce.itp"
#include "oplsaa.ff/ions.itp"

[ moleculetype ]
LIG 3

[ atoms ]
1 opls_135 1 LIG C1 1 -0.18 12.011
2 opls_135 1 LIG C2 1  0.18 12.011

[ bonds ]
1 2 1 0.1529 224262.4

[ system ]
test

[ molecules ]
"""

BOX = 3.0  # nm


def molecule_atoms(kind, origin):
    """(resname, atom name, xyz in nm) of one molecule placed at `origin`."""
    x, y, z = origin
    if kind == "LIG":
        return [("LIG", "C1", (x, y, z)), ("LIG", "C2", (x + 0.1529, y, z))]
    if kind == "SOL":
        return [
            ("SOL", "OW", (x, y, z)),
            ("SOL", "HW1", (x + 0.1, y, z)),
            ("SOL", "HW2", (x - 0.033, y + 0.094, z)),
        ]
    if kind in ("NA", "CL"):
        return [(kind, kind, (x, y, z))]
    raise ValueError(kind)


def build(tmp_path, layout):
    """Write topol.top and conf.gro for `layout` (molecule kinds in order)
    and return the atoms as (resname, name, xyz nm)."""
    atoms = []
    for i, kind in enumerate(layout):
        origin = (
            0.5 + 0.45 * (i % 5),
            0.5 + 0.45 * ((i // 5) % 5),
            1.0 + 0.4 * (i // 25),
        )
        atoms += [(kind, *a[1:]) for a in molecule_atoms(kind, origin)]
    blocks = []
    for kind in layout:
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1] += 1
        else:
            blocks.append([kind, 1])
    top = TOP_HEAD + "".join(f"{k} {n}\n" for k, n in blocks)
    (tmp_path / "topol.top").write_text(top)
    lines = ["test", f"{len(atoms):5d}"]
    resnum, last = 0, None
    count = {"LIG": 2, "SOL": 3, "NA": 1, "CL": 1}
    seen = 0
    for i, (res, name, (x, y, z)) in enumerate(atoms):
        if seen == 0:
            resnum += 1
            seen = count[res]
        seen -= 1
        lines.append(
            f"{resnum % 100000:5d}{res:<5}{name:>5}{(i + 1) % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
        )
    lines.append(f"{BOX:10.5f}{BOX:10.5f}{BOX:10.5f}")
    (tmp_path / "conf.gro").write_text("\n".join(lines) + "\n")
    return atoms


def grompp(tmp_path):
    mdp = tmp_path / "x.mdp"
    mdp.write_text("integrator = md\nnsteps = 0\n")
    r = subprocess.run(
        ["gmx", "grompp", "-f", str(mdp), "-c", "conf.gro", "-p", "topol.top",
         "-o", "topol.tpr", "-maxwarn", "10"],
        cwd=tmp_path, capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-3000:]
    return str(tmp_path / "topol.tpr")


def write_traj(path, atoms, keep, frames=2, move=None):
    """An .xtc of the atoms whose index is in `keep`, in order; `move`
    maps an atom index to an xyz (nm) to put it elsewhere."""
    import MDAnalysis as mda

    xyz = np.array([a[2] for i, a in enumerate(atoms) if i in keep]) * 10.0
    kept = [i for i in range(len(atoms)) if i in keep]
    for i, p in (move or {}).items():
        xyz[kept.index(i)] = np.array(p) * 10.0
    u = mda.Universe.empty(len(kept), trajectory=True)
    u.dimensions = [BOX * 10] * 3 + [90] * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mda.Writer(str(path), len(kept)) as w:
            for f in range(frames):
                u.atoms.positions = xyz + 0.01 * f
                w.write(u.atoms)
    return str(path)


def not_water(atoms):
    return [i for i, a in enumerate(atoms) if a[0] != "SOL"]


def run(cwd, *args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def pdb_atoms(path):
    return [
        (line[12:16].strip(), line[17:21].strip())
        for line in open(path)
        if line.startswith(("ATOM  ", "HETATM"))
    ]


def pdb_xyz(path):
    return np.array(
        [
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            for line in open(path)
            if line.startswith(("ATOM  ", "HETATM"))
        ]
    )


def lig_bonds(path):
    """Each LIG's C1-C2 distance in a PDB, angstroms."""
    atoms = pdb_atoms(path)
    xyz = pdb_xyz(path)
    out = []
    for i, (name, res) in enumerate(atoms):
        if res == "LIG" and name == "C1":
            out.append(float(np.linalg.norm(xyz[i + 1] - xyz[i])))
    return out


def process(
    tmp_path, layout, keep=None, move=None, use_tpr=False, tpr_as_top=False
):
    """Build `layout`, write a trajectory of `keep` (default: everything
    but water), run the script. Returns (result, atoms, outdir).
    `use_tpr`: a .tpr as --top and --tpr; `tpr_as_top`: as --top only,
    the way mdr-process passes a submitted .tpr topology."""
    atoms = build(tmp_path, layout)
    keep = not_water(atoms) if keep is None else keep
    traj = write_traj(tmp_path / "traj.xtc", atoms, set(keep), move=move)
    args = ["--traj", traj, "--outdir", "out"]
    if tpr_as_top:
        args = ["--top", grompp(tmp_path)] + args
    elif use_tpr:
        tpr = grompp(tmp_path)
        args = ["--top", tpr, "--tpr", tpr] + args
    else:
        args = ["--top", "topol.top", "--coord", "conf.gro"] + args
    return run(tmp_path, *args), atoms, tmp_path / "out"


def names(atoms, keep):
    return [(atoms[i][1], atoms[i][0]) for i in keep]


# --- kept_atom_choices --------------------------------------------------------
def test_choices_in_order():
    res = ["LIG", "LIG", "SOL", "SOL", "SOL", "NA", "POPC", "CL"]
    got = list(c.kept_atom_choices(res))
    assert got == [
        ("water", [0, 1, 5, 6, 7]),
        ("water and ions", [0, 1, 6]),
        ("water, ions and lipids", [0, 1]),
    ]


def test_choices_know_every_water_name():
    for w in c.KNOWN_WATER:
        assert next(c.kept_atom_choices([w, "LIG"]))[1] == [1]


def test_choices_with_nothing_to_drop():
    assert [k for _, k in c.kept_atom_choices(["LIG", "LIG"])] == [[0, 1]] * 3


# --- the generated bash -------------------------------------------------------
def test_bash_refuses_a_count_mismatch(tmp_path):
    tpr = tmp_path / "x.tpr"
    tpr.write_text("")
    script = c.write_gromacs_bash(
        str(tpr),
        str(tmp_path / "t.xtc"),
        str(tpr),
        None,
        str(tmp_path),
        False,
        "gmx",
    )
    text = open(script).read()
    assert (
        'if [ -n "$TRAJ_NATOMS" ] && [ "$TRAJ_NATOMS" != "$TOP_NATOMS" ]; then'
        in text
    )
    assert "exit 1" in text
    assert "index_prestripped" not in text
    assert "PRESTRIPPED" not in text


# --- end to end ---------------------------------------------------------------
@needs_gmx
def test_water_last_keeps_the_ions(tmp_path):
    """LIG, NA, CL, then water: full kept only LIG before #79."""
    r, atoms, out = process(
        tmp_path, ["LIG", "NA", "CL", "SOL", "SOL", "SOL"]
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "holds 4 of the 13 atoms" in r.stdout
    assert "(without water)" in r.stdout
    assert pdb_atoms(out / "full.pdb") == names(atoms, not_water(atoms))
    assert lig_bonds(out / "full.pdb") == [pytest.approx(1.529, abs=0.02)]
    assert os.path.isfile(out / "trajectory_atoms.tpr")


@needs_gmx
def test_water_first_is_processed(tmp_path):
    """Water, then LIG, NA, CL: trjconv failed before #79."""
    r, atoms, out = process(
        tmp_path, ["SOL", "SOL", "SOL", "LIG", "NA", "CL"]
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert pdb_atoms(out / "full.pdb") == names(atoms, not_water(atoms))
    assert lig_bonds(out / "full.pdb") == [pytest.approx(1.529, abs=0.02)]


@needs_gmx
def test_a_crystal_water_between_molecules(tmp_path):
    """LIG, one water, LIG, NA, CL, two waters: before #79 the second LIG
    took the coordinates of other atoms."""
    layout = ["LIG", "SOL", "LIG", "NA", "CL", "SOL", "SOL"]
    r, atoms, out = process(tmp_path, layout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert pdb_atoms(out / "full.pdb") == names(atoms, not_water(atoms))
    assert lig_bonds(out / "full.pdb") == [pytest.approx(1.529, abs=0.02)] * 2


@needs_gmx
def test_minimal_is_the_ligand(tmp_path):
    r, atoms, out = process(
        tmp_path, ["SOL", "SOL", "LIG", "NA", "CL", "SOL"]
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert pdb_atoms(out / "minimal.pdb") == [("C1", "LIG"), ("C2", "LIG")]
    assert lig_bonds(out / "minimal.pdb") == [pytest.approx(1.529, abs=0.02)]


@needs_gmx
def test_every_converted_file_has_the_trajectory_s_atoms(tmp_path):
    r, atoms, out = process(
        tmp_path, ["SOL", "LIG", "SOL", "NA", "CL", "SOL"]
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert c.check_atom_counts(str(out)) == []
    assert c.gro_atom_count(str(out / "full.gro")) == 4
    assert c.xtc_atom_count(str(out / "full.xtc")) == 4


@needs_gmx
def test_a_trajectory_without_water_and_ions(tmp_path):
    layout = ["SOL", "LIG", "NA", "CL", "SOL"]
    atoms = build(tmp_path, layout)
    keep = [i for i, a in enumerate(atoms) if a[0] == "LIG"]
    r, atoms, out = process(tmp_path, layout, keep=keep)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "(without water and ions)" in r.stdout
    assert pdb_atoms(out / "full.pdb") == [("C1", "LIG"), ("C2", "LIG")]


@needs_gmx
def test_with_a_submitted_tpr(tmp_path):
    r, atoms, out = process(
        tmp_path, ["SOL", "LIG", "NA", "CL", "SOL"], use_tpr=True
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert pdb_atoms(out / "full.pdb") == names(atoms, not_water(atoms))


def table_rows(path):
    """(name, resname) per row of an atom table"""
    import atom_table

    return [
        (r.name, r.resname) for r in atom_table.read_table(str(path)).rows
    ]


@needs_gmx
def test_a_tpr_given_only_as_the_topology_is_matched(tmp_path):
    """mdr-process passes a submitted .tpr as --top and never --tpr. It
    is still matched to a trajectory saved without water (it failed:
    "The trajectory has N atoms and the .tpr M"), and the atom tables
    are written (there were none, mdrepo-rs#141)"""
    r, atoms, out = process(
        tmp_path, ["SOL", "LIG", "NA", "CL", "SOL"], tpr_as_top=True
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert os.path.exists(out / "trajectory_atoms.tpr")
    assert "holds" in r.stdout
    kept = names(atoms, not_water(atoms))
    assert pdb_atoms(out / "full.pdb") == kept
    assert "Wrote full.atoms.tsv" in r.stdout
    assert table_rows(out / "full.atoms.tsv") == kept
    assert os.path.exists(out / "minimal.atoms.tsv")


@needs_gmx
def test_a_tpr_topology_with_every_atom_writes_the_tables(tmp_path):
    layout = ["LIG", "NA", "CL", "SOL"]
    atoms = build(tmp_path, layout)
    r, atoms, out = process(
        tmp_path, layout, keep=list(range(len(atoms))), tpr_as_top=True
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert not os.path.exists(out / "trajectory_atoms.tpr")
    assert "holds" not in r.stdout
    assert len(table_rows(out / "full.atoms.tsv")) == len(atoms)
    assert "differ" not in r.stdout


@needs_gmx
def test_a_top_upload_gets_its_tables_from_the_tpr_grompp_makes(tmp_path):
    """Unchanged by the .tpr-as-topology rule: a .top + .gro upload is
    matched and tabled through the .tpr grompp makes from them"""
    r, atoms, out = process(tmp_path, ["LIG", "NA", "CL", "SOL"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    kept = names(atoms, not_water(atoms))
    assert pdb_atoms(out / "full.pdb") == kept
    assert table_rows(out / "full.atoms.tsv") == kept


@needs_gmx
def test_every_atom_takes_the_usual_route(tmp_path):
    layout = ["LIG", "NA", "CL", "SOL"]
    atoms = build(tmp_path, layout)
    r, atoms, out = process(tmp_path, layout, keep=list(range(len(atoms))))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert not os.path.exists(out / "trajectory_atoms.tpr")
    assert "holds" not in r.stdout
    assert len(pdb_atoms(out / "full.pdb")) == len(atoms)


@needs_gmx
def test_a_count_no_atom_set_has_is_refused(tmp_path):
    layout = ["LIG", "NA", "CL", "SOL", "SOL"]
    r, atoms, out = process(tmp_path, layout, keep=[0, 1, 2])
    assert r.returncode != 0
    assert "traj.xtc has 3 atoms and" in r.stderr
    assert "without water 4, without water and ions 2" in r.stderr
    assert not os.path.exists(out / "full.xtc")


@needs_gmx
def test_more_atoms_than_the_tpr_is_refused(tmp_path):
    layout = ["LIG", "SOL"]
    atoms = build(tmp_path, layout)
    tpr = grompp(tmp_path)
    big = atoms + [("SOL", "OW", (2.0, 2.0, 2.0))]
    traj = write_traj(tmp_path / "traj.xtc", big, set(range(len(big))))
    r = run(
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
    assert r.returncode != 0
    assert "has 6 atoms, more than the 5 of topol.tpr" in r.stderr


@needs_gmx
def test_the_right_count_with_the_wrong_atoms_is_refused(tmp_path):
    """Four atoms, as many as LIG, NA, CL, but C2 sits 1.2 nm from C1:
    the trajectory's atoms are not the .tpr's."""
    layout = ["LIG", "NA", "CL", "SOL", "SOL"]
    atoms = build(tmp_path, layout)
    r, atoms, out = process(tmp_path, layout, move={1: (1.7, 0.5, 1.0)})
    assert r.returncode != 0
    assert "100% of its bonds are longer than 3.0 A" in r.stderr
    assert not os.path.exists(out / "full.xtc")


@needs_gmx
def test_long_bond_share(tmp_path):
    import MDAnalysis as mda

    atoms = build(tmp_path, ["LIG", "LIG", "SOL"])
    tpr = grompp(tmp_path)
    keep = set(range(len(atoms)))
    good = write_traj(tmp_path / "good.xtc", atoms, keep)
    bad = write_traj(
        tmp_path / "bad.xtc", atoms, keep, move={1: (2.0, 2.0, 2.0)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert c.long_bond_share(mda.Universe(tpr, good)) == 0.0
        # two LIG bonds and the water's two O-H (MDAnalysis reads SETTLE
        # as bonds); one is long
        assert c.long_bond_share(mda.Universe(tpr, bad)) == pytest.approx(
            0.25
        )


def test_long_bond_share_without_bonds():
    import MDAnalysis as mda

    u = mda.Universe.empty(2, trajectory=True)
    assert c.long_bond_share(u) is None


@needs_gmx
def test_trajectory_atom_count(tmp_path):
    atoms = build(tmp_path, ["LIG", "SOL"])
    traj = write_traj(tmp_path / "t.xtc", atoms, {0, 1, 2})
    assert c.trajectory_atom_count(traj) == 3


@needs_gmx
def test_a_pdb_trajectory_without_water(tmp_path):
    """gmx dump prints no atom count for a .pdb trajectory; the count comes
    from MDAnalysis and the bash does not refuse it."""
    import MDAnalysis as mda

    layout = ["SOL", "LIG", "NA", "CL", "SOL"]
    atoms = build(tmp_path, layout)
    keep = not_water(atoms)
    xtc = write_traj(tmp_path / "t.xtc", atoms, set(keep), frames=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe.empty(len(keep), n_residues=len(keep),
                               atom_resindex=list(range(len(keep))), trajectory=True)  # fmt: skip
        u.add_TopologyAttr("names", [atoms[i][1] for i in keep])
        u.add_TopologyAttr("resnames", [atoms[i][0] for i in keep])
        u.load_new(xtc)
        u.atoms.write(str(tmp_path / "traj.pdb"))
    r = run(
        tmp_path,
        "--top", "topol.top", "--coord", "conf.gro",
        "--traj", "traj.pdb", "--outdir", "out",
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert pdb_atoms(tmp_path / "out" / "full.pdb") == names(atoms, keep)
