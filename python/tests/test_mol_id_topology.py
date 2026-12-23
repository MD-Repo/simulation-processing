"""mol_id.py with a topology's bonds and hydrogens (--psf, --hydrogens).

MISATO keeps heavy atoms only, so its ligands' bond orders were a guess from
one frame's distances and angles. Its topology has the bonds, and shows the
hydrogens in its repartitioned masses.

Run from `simulation-processing/python`:

    ./.venv/bin/python -m pytest tests/test_mol_id_topology.py -q
"""

import json
import pathlib
import subprocess
import sys

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import mol_id

HERE = pathlib.Path(__file__).parent

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
SULFONAMIDE = "Cc1ccc(cc1)S(=O)(=O)NNC(=O)C"
FARNESOL = "CC(C)=CCC/C(C)=C/CC/C(C)=C/CO"
AMP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
# MDR00013766's ligand, which the whole-molecule search refuses
AMIDE = "[NH3+]CC(=O)NC1CC[NH+](CC1)Cc1c[nH]c2ccccc12"
PEPTIDE = "N[C@@H](C)C(=O)" + "N[C@@H](CC(=O)[O-])C(=O)" * 9 + "O"


class Files:
    """`smiles` as MISATO holds it: heavy atoms, a psf, hydrogen counts"""

    def __init__(self, smiles, folder, distort=None, resname="MOL"):
        m = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(m, randomSeed=7) == 0
        AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        pos = m.GetConformer().GetPositions()
        if distort:
            distort(m, pos)
        heavy = [a for a in m.GetAtoms() if a.GetAtomicNum() != 1]
        self.names = [f"{a.GetSymbol()}{k}" for k, a in enumerate(heavy, 1)]
        place = {a.GetIdx(): k for k, a in enumerate(heavy, 1)}
        self.bonds = [
            (place[b.GetBeginAtomIdx()], place[b.GetEndAtomIdx()])
            for b in m.GetBonds()
            if b.GetBeginAtomIdx() in place and b.GetEndAtomIdx() in place
        ]
        self.counts = {
            place[a.GetIdx()]: a.GetTotalNumHs(includeNeighbors=True)
            for a in heavy
        }
        self.folder = folder
        self.pdb = folder / "minimal.pdb"
        lines = [
            f"HETATM{k:5d} {n:<4} {resname:<3} A   1    "
            f"{pos[a.GetIdx()][0]:8.3f}{pos[a.GetIdx()][1]:8.3f}"
            f"{pos[a.GetIdx()][2]:8.3f}  1.00  0.00          "
            f"{a.GetSymbol():>2}"
            for k, (n, a) in enumerate(zip(self.names, heavy), 1)
        ]
        self.pdb.write_text("\n".join(lines + ["END", ""]))
        self.psf = self.write_psf(self.names)
        self.hydrogens = folder / "minimal.hydrogens.tsv"
        self.hydrogens.write_text(
            "".join(f"{k}\t{n}\n" for k, n in self.counts.items() if n)
        )

    def write_psf(self, names, bonds=None):
        bonds = self.bonds if bonds is None else bonds
        path = self.folder / "minimal.psf"
        lines = ["PSF EXT", "", "         1 !NTITLE", "* test", ""]
        lines.append(f"{len(names):10d} !NATOM")
        lines += [
            f"{k:10d} A 1 MOL {n} X 0.000000 12.0110 0"
            for k, n in enumerate(names, 1)
        ]
        lines += ["", f"{len(bonds):10d} !NBOND: bonds"]
        lines += [f"{i:10d}{j:10d}" for i, j in bonds]
        path.write_text("\n".join(lines + ["", "         0 !NTHETA", ""]))
        return path

    def read(self, psf=True, hydrogens=True):
        return mol_id.structure_to_smiles(
            str(self.pdb),
            psf=str(self.psf) if psf else None,
            hydrogens=str(self.hydrogens) if hydrogens else None,
        )[0]


def _key(smiles):
    """The InChIKey of the neutral form, which is what a summary holds"""
    neutral = mol_id._neutral_form(smiles)
    return mol_id._inchikey_from_smiles(
        smiles if neutral is None else mol_id._canonical_smiles(neutral)
    )


@pytest.mark.parametrize(
    "smiles", [ASPIRIN, SULFONAMIDE, FARNESOL, AMP, AMIDE]
)
def test_heavy_atoms_with_the_topology_give_the_molecule(smiles, tmp_path):
    got = Files(smiles, tmp_path).read()
    assert got["inchikey"] == _key(smiles)
    assert got["settled"] is True


def _stretch(m, pos):
    """The tolyl methyl (atom 0) pulled 1 A off its ring: past any distance
    rule for a bond"""
    pos[0] += pos[0] - pos[1]
    assert m.GetBondBetweenAtoms(0, 1) is not None


def test_a_distorted_frame_does_not_change_the_bonds(tmp_path):
    files = Files(SULFONAMIDE, tmp_path, distort=_stretch)
    assert files.read(psf=False, hydrogens=False)["inchikey"] != _key(
        SULFONAMIDE
    )
    assert files.read()["inchikey"] == _key(SULFONAMIDE)


def test_bonds_without_hydrogens_still_give_the_skeleton(tmp_path):
    from compare_smiles import skeleton

    files = Files(SULFONAMIDE, tmp_path, distort=_stretch)
    got = files.read(hydrogens=False)
    assert got["skeleton_smiles"] == skeleton(SULFONAMIDE)
    assert got["settled"] is False


def test_without_a_psf_nothing_changes(tmp_path):
    got = Files(ASPIRIN, tmp_path).read(psf=False, hydrogens=False)
    assert "skeleton_smiles" not in got and "settled" not in got


@pytest.mark.parametrize("smiles", [FARNESOL, PEPTIDE, AMIDE, AMP])
def test_the_search_goes_in_pieces(smiles, tmp_path, monkeypatch):
    """Farnesol holds the E/Z marks, the peptide its chiral centres. The
    peptide's nine carboxylates are past the whole search's iterations."""
    real, sizes = mol_id._best_bond_orders, []

    def spy(rw, *args):
        sizes.append(rw.GetNumAtoms())
        return real(rw, *args)

    monkeypatch.setattr(mol_id, "_best_bond_orders", spy)
    got = Files(smiles, tmp_path).read()
    assert (got["inchikey"], got["settled"]) == (_key(smiles), True)
    assert len(sizes) > 1
    whole = Chem.AddHs(Chem.MolFromSmiles(smiles)).GetNumAtoms()
    assert max(sizes) < whole


BENZIMIDAZOLE = "Oc1ccccc1-c1nc2ccc(C(N)=[NH2+])cc2[nH]1"
# MDR00005727
NAPHTHAMIDINE = "O=C(Nc1ccccc1)c1ccc2cc(C(N)=[NH2+])ccc2c1"
GUANIDINE = "COC(=O)C[C@H]1CCCN(C1)C(N)=[NH2+]"


@pytest.mark.parametrize("smiles", [BENZIMIDAZOLE, GUANIDINE, NAPHTHAMIDINE])
def test_the_usual_resonance_form_is_taken(smiles, tmp_path):
    got = Files(smiles, tmp_path).read()
    assert (got["inchikey"], got["settled"]) == (_key(smiles), True)


def _stretch_amidine(m, pos):
    """Both C-N bonds of the amidinium at 1.45 A, as a frame may hold them"""
    (match,) = m.GetSubstructMatches(
        Chem.MolFromSmarts("[CX3](=[NH2+])[NH2]")
    )
    c = pos[match[0]].copy()
    for n in match[1:]:
        pos[n] = c + (pos[n] - c) * 1.45 / 1.33


def test_a_stretched_double_bond_is_still_one(tmp_path):
    files = Files(BENZIMIDAZOLE, tmp_path, distort=_stretch_amidine)
    got = files.read()
    assert (got["inchikey"], got["settled"]) == (_key(BENZIMIDAZOLE), True)


def test_a_piece_that_will_not_settle_refuses_the_molecule(tmp_path):
    files = Files(ASPIRIN, tmp_path)
    # A hydrogen on the ester's oxygen, which has two carbons already
    assert files.names[3] == "O4" and files.counts[4] == 0
    with files.hydrogens.open("a") as fh:
        fh.write("4\t1\n")
    got = files.read()
    assert got["settled"] is False
    assert got["skeleton_smiles"]


def test_an_unsettled_ligand_is_no_worse_than_before(tmp_path):
    """Foscarnet has no hydrogen, so there is nothing to settle it from"""
    files = Files("[O-]C(=O)P(=O)([O-])[O-]", tmp_path)
    before = files.read(psf=False, hydrogens=False)
    got = files.read()
    assert got["settled"] is False
    assert (got["smiles"], got["charge"]) == (
        before["smiles"],
        before["charge"],
    )


@pytest.mark.parametrize("change", ["names", "count", "serial", "missing"])
def test_files_of_other_atoms_are_not_used(change, tmp_path, capsys):
    files = Files(ASPIRIN, tmp_path)
    plain = files.read(psf=False, hydrogens=False)
    capsys.readouterr()
    if change == "names":
        files.write_psf(files.names[::-1])
    elif change == "count":
        files.write_psf(files.names + ["C99"])
    elif change == "serial":
        files.hydrogens.write_text("99\t1\n")
    else:
        files.hydrogens.unlink()
    assert files.read() == plain
    assert "topology not used" in capsys.readouterr().err


def test_the_command_line(tmp_path):
    files = Files(AMP, tmp_path)
    cmd = [sys.executable, str(HERE.parent / "mol_id.py")]
    out = subprocess.run(
        cmd
        + ["smiles-from-structure", str(files.pdb), "-v"]
        + ["--psf", str(files.psf), "--hydrogens", str(files.hydrogens)],
        capture_output=True,
        text=True,
        check=True,
    )
    (got,) = json.loads(out.stdout)
    assert got["inchikey"] == _key(AMP)
    assert got["resname"] == "MOL"
