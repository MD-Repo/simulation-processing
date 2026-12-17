"""get_rmsd_rmsf.py and sample_trajectory.py without a PDB (mdrepo-rs#141
part 3): atom_table.universe() builds the Universe from the atom table and
the xtc, or from the xtc alone.

Checked on real data 2026-12-16: the 7 engine end-to-end uploads plus
MISATO, and yesterday's 330 test simulations, give byte-identical
rmsd_rmsf.json and sampled.xtc either way.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import atom_table  # noqa: E402
import get_rmsd_rmsf as g  # noqa: E402

RMSD = os.path.join(HERE, "get_rmsd_rmsf.py")
SAMPLE = os.path.join(HERE, "sample_trajectory.py")
MASS = {"C": 12.011, "N": 14.007, "O": 15.999, "P": 30.974, "Ca": 40.078,
        "Na": 22.990}  # fmt: skip


def system(tmp_path, records, frames=5):
    """A table, a pdb and an xtc of the same atoms. `records` are (name,
    resname, resnum, element) or (name, resname, resnum, element, icode,
    chain); atoms move a little and differently in every frame."""
    import MDAnalysis as mda

    rows, residue, last = [], -1, None
    for i, rec in enumerate(records):
        name, resname, resnum, element = rec[:4]
        icode, chain = (rec[4], rec[5]) if len(rec) > 4 else ("", "A")
        if (resname, resnum, icode, chain) != last:
            residue += 1
            last = (resname, resnum, icode, chain)
        rows.append(
            atom_table.AtomRow(
                i, i, name, resname, resnum, icode, residue, chain, chain,
                1, element, 0, 0.0, MASS[element],
            )
        )  # fmt: skip
    table = tmp_path / "minimal.atoms.tsv"
    atom_table.write_table(atom_table.Table(rows, "topology", ""), str(table))

    n = len(rows)
    rng = np.random.default_rng(7)
    base = np.array(
        [[3.8 * i, 1.0 * (i % 3), 0.5 * (i % 2)] for i in range(n)]
    )
    u = mda.Universe.empty(n, n_residues=residue + 1,
                           atom_resindex=[r.residue_index for r in rows],
                           trajectory=True)  # fmt: skip
    u.add_TopologyAttr("names", [r.name for r in rows])
    u.add_TopologyAttr("elements", [r.element for r in rows])
    first = {}
    for r in rows:
        first.setdefault(r.residue_index, r)
    u.add_TopologyAttr("resnames", [first[k].resname for k in sorted(first)])
    u.add_TopologyAttr("resids", [first[k].resnum for k in sorted(first)])
    u.add_TopologyAttr("icodes", [first[k].icode for k in sorted(first)])
    u.add_TopologyAttr("chainIDs", [r.chain for r in rows])
    u.dimensions = [80, 80, 80, 90, 90, 90]
    u.atoms.positions = base
    pdb = tmp_path / "minimal.pdb"
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u.atoms.write(str(pdb))
        xtc = tmp_path / "minimal.xtc"
        with mda.Writer(str(xtc), n) as w:
            for f in range(frames):
                u.atoms.positions = base + rng.normal(0, 0.3, (n, 3))
                w.write(u.atoms)
    return str(table), str(pdb), str(xtc)


def protein(n_res=4):
    out = []
    for resid in range(1, n_res + 1):
        out += [("N", "ALA", resid, "N"), ("CA", "ALA", resid, "C"),
                ("C", "ALA", resid, "C"), ("O", "ALA", resid, "O")]  # fmt: skip
    return out


def run(*args):
    return subprocess.run([sys.executable, *args], capture_output=True,
                          text=True, cwd=HERE)  # fmt: skip


# --- atom_table.universe ------------------------------------------------------
def test_the_universe_carries_the_tables_atoms(tmp_path):
    recs = protein(2) + [("NA", "NA", 9, "Na")]
    table, _, xtc = system(tmp_path, recs)
    u = atom_table.universe(xtc, table)
    assert len(u.atoms) == 9 and len(u.residues) == 3
    assert list(u.atoms.names) == [r[0] for r in recs]
    assert list(u.residues.resnames) == ["ALA", "ALA", "NA"]
    assert list(u.residues.resids) == [1, 2, 9]
    assert len(u.trajectory) == 5
    assert u.atoms.masses[1] == pytest.approx(12.011)


def test_insertion_codes_and_chains_keep_residues_apart(tmp_path):
    recs = [("CA", "ALA", 1, "C", "", "A"), ("CA", "GLY", 1, "C", "A", "A"),
            ("CA", "ALA", 1, "C", "", "B")]  # fmt: skip
    table, _, xtc = system(tmp_path, recs)
    u = atom_table.universe(xtc, table)
    assert len(u.residues) == 3
    assert list(u.residues.icodes) == ["", "A", ""]
    assert sorted(set(u.segments.segids)) == ["A", "B"]


def test_coordinates_are_the_xtcs(tmp_path):
    import MDAnalysis as mda

    table, pdb, xtc = system(tmp_path, protein(2))
    a, b = atom_table.universe(xtc, table), mda.Universe(pdb, xtc)
    for ta, tb in zip(a.trajectory, b.trajectory):
        assert np.array_equal(a.atoms.positions, b.atoms.positions)


def test_a_table_of_another_size_is_refused(tmp_path):
    table, _, _ = system(tmp_path, protein(2))
    other = tmp_path / "o"
    other.mkdir()
    _, _, xtc = system(other, protein(3))
    with pytest.raises(ValueError, match="has 8 atoms and .* 12"):
        atom_table.universe(xtc, table)


def test_without_a_table_only_the_coordinates(tmp_path):
    _, _, xtc = system(tmp_path, protein(2))
    u = atom_table.universe(xtc)
    assert len(u.atoms) == 8 and len(u.trajectory) == 5


# --- get_rmsd_rmsf.py ---------------------------------------------------------
def test_calcium_ions_are_not_alpha_carbons_in_a_table(tmp_path):
    """review TQ-03, as test_get_rmsd_rmsf does it on a PDB"""
    recs = protein(3) + [("CA", "CA", 4, "Ca"), ("CA", "CA", 5, "Ca")]
    table, _, xtc = system(tmp_path, recs)
    atoms = g.analysis_atoms(atom_table.universe(xtc, table))
    assert len(atoms) == 3 and set(atoms.resnames) == {"ALA"}


def test_nucleic_acids_are_measured_on_phosphorus_in_a_table(tmp_path):
    recs = []
    for resid, res in enumerate(("DC", "DG", "DC"), start=1):
        recs += [("P", res, resid, "P"), ("C4'", res, resid, "C")]
    table, _, xtc = system(tmp_path, recs + [("NA", "NA", 9, "Na")])
    atoms = g.analysis_atoms(atom_table.universe(xtc, table))
    assert len(atoms) == 3 and set(atoms.names) == {"P"}


def test_a_coarse_grained_table_uses_every_atom(tmp_path):
    table, _, xtc = system(
        tmp_path, [("BB", "B1", 1, "C"), ("BB", "B2", 2, "C")]
    )
    assert len(g.analysis_atoms(atom_table.universe(xtc, table))) == 2


def test_the_table_and_the_pdb_give_the_same_json(tmp_path):
    table, pdb, xtc = system(tmp_path, protein(5) + [("NA", "NA", 9, "Na")])
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for out, how in ((a, ["-s", pdb]), (b, ["-a", table])):
        r = run(RMSD, *how, "-t", xtc, "-o", str(out))
        assert r.returncode == 0, r.stderr
        assert "on 5 protein CA atoms" in r.stdout
    assert a.read_bytes() == b.read_bytes()
    assert len(json.loads(a.read_text())["rmsf"]) == 5


def test_structure_and_atoms_are_one_or_the_other(tmp_path):
    table, pdb, xtc = system(tmp_path, protein(2))
    both = run(RMSD, "-s", pdb, "-a", table, "-t", xtc, "-o", "/dev/null")
    neither = run(RMSD, "-t", xtc, "-o", "/dev/null")
    assert both.returncode == 2 and "not allowed with" in both.stderr
    assert (
        neither.returncode == 2 and "one of the arguments" in neither.stderr
    )


def test_a_mismatched_table_fails_the_script(tmp_path):
    table, _, _ = system(tmp_path, protein(2))
    other = tmp_path / "o"
    other.mkdir()
    _, _, xtc = system(other, protein(3))
    r = run(RMSD, "-a", table, "-t", xtc, "-o", str(tmp_path / "x.json"))
    assert r.returncode != 0 and "has 8 atoms" in r.stderr
    assert not (tmp_path / "x.json").exists()


# --- sample_trajectory.py -----------------------------------------------------
@pytest.mark.parametrize("frames", [3, 150])
def test_sampling_without_a_structure_writes_the_same_file(tmp_path, frames):
    _, pdb, xtc = system(tmp_path, protein(3), frames=frames)
    a, b = tmp_path / "a.xtc", tmp_path / "b.xtc"
    r1 = run(SAMPLE, "-t", xtc, "-s", pdb, "-o", str(a))
    r2 = run(SAMPLE, "-t", xtc, "-o", str(b))
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr
    assert a.read_bytes() == b.read_bytes()


def test_sampling_a_missing_trajectory_still_fails_clearly(tmp_path):
    r = run(
        SAMPLE,
        "-t",
        str(tmp_path / "nope.xtc"),
        "-o",
        str(tmp_path / "s.xtc"),
    )
    assert r.returncode != 0
    assert not (tmp_path / "s.xtc").exists()


# --- RMSF stored whole, with residues (mdrepo-rs#169) -------------------------
def test_rmsf_is_not_thinned(tmp_path):
    """2,500 residues used to be cut to 1,250; now every one is kept. RMSD
    is still decimated, which only matters past 1,000 frames."""
    # CA only: four atoms a residue would put the fixture's x past the
    # PDB writer's 9999.999 limit
    recs = [("CA", "ALA", i, "C") for i in range(1, 2501)]
    table, _, xtc = system(tmp_path, recs, frames=3)
    out = tmp_path / "o.json"
    r = run(RMSD, "-a", table, "-t", xtc, "-o", str(out))
    assert r.returncode == 0, r.stderr
    vals = json.loads(out.read_text())
    assert len(vals["rmsf"]) == 2500
    assert vals["rmsf_residues"]["numbers"] == list(range(1, 2501))
    assert len(vals["rmsd"]) == 3


def test_residues_for_two_chains_and_an_insertion_code(tmp_path):
    """Chains and insertion codes come through, from a table and a PDB"""
    recs = [("CA", "ALA", 1, "C", "", "A"), ("CA", "GLY", 1, "C", "A", "A"),
            ("CA", "SER", 2, "C", "", "A"), ("CA", "ALA", 1, "C", "", "B"),
            ("CA", "LYS", 2, "C", "", "B")]  # fmt: skip
    table, pdb, xtc = system(tmp_path, recs)
    for how in (["-a", table], ["-s", pdb]):
        out = tmp_path / "o.json"
        r = run(RMSD, *how, "-t", xtc, "-o", str(out))
        assert r.returncode == 0, r.stderr
        vals = json.loads(out.read_text())
        assert vals["rmsf_residues"] == {
            "chains": ["A", "A", "A", "B", "B"],
            "numbers": [1, 1, 2, 1, 2],
            "insertion_codes": ["", "A", "", "", ""],
            "names": ["ALA", "GLY", "SER", "ALA", "LYS"],
        }, how
        assert len(vals["rmsf"]) == 5


def test_rmsf_and_its_residues_are_the_same_length(tmp_path):
    table, _, xtc = system(tmp_path, protein(7) + [("NA", "NA", 9, "Na")])
    out = tmp_path / "o.json"
    r = run(RMSD, "-a", table, "-t", xtc, "-o", str(out))
    assert r.returncode == 0, r.stderr
    vals = json.loads(out.read_text())
    n = len(vals["rmsf"])
    assert n == 7
    assert all(len(v) == n for v in vals["rmsf_residues"].values())
