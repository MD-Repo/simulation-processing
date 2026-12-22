"""mol_id.py on an mmCIF (mdrepo-rs#141): the same ligands as from the PDB,
and from a system placed past what a PDB's coordinate columns hold.

Run from `simulation-processing/python`:

    ./.venv/bin/python -m pytest tests/test_mol_id_mmcif.py -q
"""

import json
import pathlib
import subprocess
import sys

import gemmi
import numpy as np
import pytest

import mol_id

HERE = pathlib.Path(__file__).parent
INPUTS = HERE / "inputs/ligands"
VORAPAXAR = INPUTS / "vorapaxar_namd_frame.pdb"
# Where gmx puts a system in a large box: past the 8.3f columns' 9999.999
FAR = (10500.0, -2300.0, 12000.0)


def _mmcif(
    pdb: pathlib.Path, out: pathlib.Path, shift=(0.0, 0.0, 0.0)
) -> str:
    """`pdb` as an mmCIF, every atom moved by `shift`"""
    st = gemmi.read_structure(str(pdb))
    st.setup_entities()
    for model in st:
        for chain in model:
            for res in chain:
                for atom in res:
                    atom.pos = gemmi.Position(
                        atom.pos.x + shift[0],
                        atom.pos.y + shift[1],
                        atom.pos.z + shift[2],
                    )
    st.make_mmcif_document().write_file(str(out))
    return str(out)


def _one(result):
    return result[0] if isinstance(result, list) else result


def _key(result):
    r = _one(result)
    return (r["smiles"], r["formula"], r["inchikey"], r["charge"])


def test_an_mmcif_is_known_by_its_content(tmp_path):
    path = _mmcif(VORAPAXAR, tmp_path / "minimal.mmcif")
    assert mol_id.detect_format(path) == "MMCIF"


def test_a_small_mmcif_with_hetatm_rows_is_not_read_as_a_pdb(tmp_path):
    """A ligand's mmCIF rows start "HETATM", the PDB's own record name
    (mdr-process writes them so). Within the first 4 KiB they used to make
    the file a PDB, and MDAnalysis then read the mmCIF as one."""
    path = pathlib.Path(_mmcif(VORAPAXAR, tmp_path / "x.cif"))
    text = "\n".join(
        "HETATM" + line[4:] if line.startswith("ATOM ") else line
        for line in path.read_text().splitlines()
    )
    path.write_text(text + "\n")
    head = path.read_bytes()[:4096].decode()
    assert any(line.startswith("HETATM") for line in head.splitlines())
    assert mol_id.detect_format(str(path)) == "MMCIF"
    from_pdb = mol_id.structure_to_smiles(str(VORAPAXAR), resname="VPX")
    assert _key(mol_id.structure_to_smiles(str(path), resname="VPX")) == _key(
        from_pdb
    )


def test_a_pdb_is_still_a_pdb():
    assert mol_id.detect_format(str(VORAPAXAR)) == "PDB"


def test_an_mmcif_named_like_a_pdb_is_read_as_an_mmcif(tmp_path):
    from_pdb = mol_id.structure_to_smiles(str(VORAPAXAR), resname="VPX")
    path = _mmcif(VORAPAXAR, tmp_path / "structure.pdb")
    assert mol_id.detect_format(path) == "MMCIF"
    assert _key(mol_id.structure_to_smiles(path, resname="VPX")) == _key(
        from_pdb
    )


def test_an_mmcif_gives_what_its_pdb_gives(tmp_path):
    from_pdb = mol_id.structure_to_smiles(str(VORAPAXAR), resname="VPX")
    path = _mmcif(VORAPAXAR, tmp_path / "minimal.mmcif")
    from_cif = mol_id.structure_to_smiles(path, resname="VPX")
    assert _key(from_cif) == _key(from_pdb)
    assert _one(from_cif)["formula"] == "C29H33FN2O4"


def test_a_system_past_the_pdb_columns_gives_the_same_ligand(tmp_path):
    """Before, the ligand was written to a temporary PDB at its own
    coordinates, MDAnalysis refused 10500 A, and the run failed."""
    from_pdb = mol_id.structure_to_smiles(str(VORAPAXAR), resname="VPX")
    path = _mmcif(VORAPAXAR, tmp_path / "far.mmcif", FAR)
    assert _key(mol_id.structure_to_smiles(path, resname="VPX")) == _key(
        from_pdb
    )


def test_a_negative_shift_past_the_columns_gives_the_same_ligand(tmp_path):
    from_pdb = mol_id.structure_to_smiles(str(VORAPAXAR), resname="VPX")
    path = _mmcif(VORAPAXAR, tmp_path / "far.mmcif", (-5000.0, 0.0, 0.0))
    assert _key(mol_id.structure_to_smiles(path, resname="VPX")) == _key(
        from_pdb
    )


def test_the_command_line_reads_an_mmcif_past_the_columns(tmp_path):
    """As mdr-process runs it (`smiles-from-structure FILE -v`): exit 0 and
    the same JSON as from the PDB."""

    def run(path):
        out = subprocess.run(
            [
                sys.executable,
                "mol_id.py",
                "smiles-from-structure",
                path,
                "-v",
            ],
            cwd=HERE.parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.stdout)

    far = _mmcif(VORAPAXAR, tmp_path / "far.mmcif", FAR)
    assert run(far) == run(str(VORAPAXAR))


def test_positions_that_fit_are_left_exactly_as_they_are():
    p = np.array(
        [[-999.999, 0.0, 9999.999], [1.25, -3.5, 7.0]], dtype=np.float32
    )
    assert mol_id._pdb_range(p) is p


def test_no_positions_are_left_as_they_are():
    p = np.zeros((0, 3), dtype=np.float32)
    assert mol_id._pdb_range(p) is p


@pytest.mark.parametrize(
    "shift", [FAR, (-1500.0, 0.0, 0.0), (0.0, 0.0, 10000.5)]
)
def test_positions_past_the_columns_move_by_whole_angstroms(shift):
    base = np.array(
        [[1.234, 2.345, 3.456], [2.734, 2.345, 3.456], [1.234, 4.111, 0.5]],
        dtype=np.float64,
    )
    p = base + np.array(shift)
    moved = mol_id._pdb_range(p)
    assert moved.min() >= mol_id._PDB_MIN and moved.max() <= mol_id._PDB_MAX
    step = p - moved
    # one whole-Angstrom shift for every atom
    assert np.allclose(step, np.round(step), atol=1e-9)
    assert np.allclose(step, step[0])
    # the distances, and so the bonds read back, are unchanged
    d = lambda x: np.linalg.norm(x[:, None] - x[None], axis=-1)  # noqa: E731
    assert np.allclose(d(moved), d(p), atol=1e-9)
    # rounded to a PDB's 0.001 A, the values move by the same whole step
    assert np.allclose(np.round(p, 3) - np.round(moved, 3), step, atol=1e-6)


def test_a_molecule_wider_than_the_columns_is_refused():
    p = np.array([[0.0, 0.0, 0.0], [12000.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="spans more than"):
        mol_id._pdb_range(p)


def test_reading_far_coordinates_leaves_the_selection_where_it_was(tmp_path):
    import MDAnalysis as mda

    u = mda.Universe(_mmcif(VORAPAXAR, tmp_path / "far.mmcif", FAR))
    sel = u.select_atoms("resname VPX")
    before = sel.positions.copy()
    mol = mol_id._read_coords(sel)
    assert mol.NumAtoms() == len(sel)
    assert np.array_equal(sel.positions, before)
