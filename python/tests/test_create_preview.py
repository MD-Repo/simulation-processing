"""create_preview.py: what the page is given (#42)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from MDAnalysis.lib.formats.libmdaxdr import XTCFile  # noqa: E402

import create_preview  # noqa: E402


def write_xtc(path, frames):
    box = np.eye(3, dtype=np.float32) * 50
    with XTCFile(str(path), "w") as f:
        for i, xyz in enumerate(frames):
            f.write(xyz, box, i, float(i * 10), 1000.0)


def test_only_the_first_frame_is_passed(tmp_path):
    rng = np.random.default_rng(1)
    frames = [
        rng.uniform(0, 50, (300, 3)).astype(np.float32) for _ in range(20)
    ]
    traj = tmp_path / "sampled.xtc"
    write_xtc(traj, frames)

    data = create_preview.first_frame_xtc(str(traj))
    out = tmp_path / "out.xtc"
    out.write_bytes(data)
    with XTCFile(str(out)) as f:
        got = [f.read() for _ in range(len(f))]

    assert len(got) == 1
    np.testing.assert_allclose(got[0].x, frames[0], atol=1e-3)
    assert got[0].time == 0.0
    assert len(data) < traj.stat().st_size / 10


def test_no_offsets_cache_is_left_beside_the_trajectory(tmp_path):
    traj = tmp_path / "sampled.xtc"
    write_xtc(traj, [np.zeros((10, 3), dtype=np.float32)] * 3)
    create_preview.first_frame_xtc(str(traj))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sampled.xtc"]


# -- the structure's format (mdrepo-rs#141) ---------------------------------

import shutil  # noqa: E402
import subprocess  # noqa: E402

import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "create_preview.py")


@pytest.mark.parametrize(
    "path, expected",
    [
        ("minimal.pdb", "pdb"),
        ("minimal.mmcif", "mmcif"),
        ("x.cif", "mmcif"),
        ("x.ent", "pdb"),
        ("/a/b.c/MINIMAL.MMCIF", "mmcif"),
        ("Minimal.Pdb", "pdb"),
        ("./rel/dir.mmcif/minimal.pdb", "pdb"),
    ],
)
def test_structure_format_by_extension(path, expected):
    assert create_preview.structure_format(path) == expected


@pytest.mark.parametrize(
    "path",
    [
        "minimal.gro",
        "minimal",
        "minimal.pdb.gz",
        "minimal.mmcif.part",
        "x.bcif",
    ],
)
def test_structure_format_refuses_others(path):
    with pytest.raises(ValueError, match="Unknown structure file type"):
        create_preview.structure_format(path)


def test_the_page_is_given_the_format_not_a_fixed_pdb():
    js = create_preview.LOAD_JS
    assert "'pdb'" not in js
    assert "format: 'pdb'" not in js
    assert "{structure, format, xtcB64}" in js
    assert "model: { kind: 'model-data', data: structure, format }" in js
    assert "loadStructureFromData(structure, format)" in js


def test_cli_refuses_an_unknown_structure_before_rendering(tmp_path):
    gro = tmp_path / "minimal.gro"
    gro.write_text("x\n")
    out = tmp_path / "thumb.png"
    proc = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--structure",
            str(gro),
            "--trajectory",
            str(tmp_path / "none.xtc"),
            "--out-file",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "Unknown structure file type" in proc.stderr
    assert not out.exists()


def run_get_args(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["create_preview.py", *argv])
    return create_preview.get_args()


def test_format_from_the_extension_when_not_given(monkeypatch):
    args = run_get_args(
        monkeypatch, ["-s", "minimal.mmcif", "-t", "s.xtc", "-o", "t.png"]
    )
    assert args.format == "mmcif"
    args = run_get_args(
        monkeypatch, ["-s", "minimal.pdb", "-t", "s.xtc", "-o", "t.png"]
    )
    assert args.format == "pdb"


def test_a_given_format_wins_over_the_extension(monkeypatch):
    # a structure under a name that says nothing (a temporary file)
    args = run_get_args(
        monkeypatch,
        ["-s", "structure.tmp", "-f", "mmcif", "-t", "s.xtc", "-o", "t.png"],
    )
    assert args.format == "mmcif"
    args = run_get_args(
        monkeypatch,
        ["-s", "minimal.mmcif", "--format", "pdb", "-t", "x", "-o", "t.png"],
    )
    assert args.format == "pdb"


def test_an_unknown_format_is_refused(monkeypatch):
    with pytest.raises(SystemExit) as err:
        run_get_args(
            monkeypatch,
            ["-s", "minimal.pdb", "-f", "gro", "-t", "s.xtc", "-o", "t.png"],
        )
    assert err.value.code == 2


# A three-residue peptide fragment, the same atoms as a PDB and an mmCIF
ATOMS = [
    # (serial, name, resname, chain, resseq, x, y, z, element)
    (1, "N", "ALA", "A", 1, 0.000, 0.000, 0.000, "N"),
    (2, "CA", "ALA", "A", 1, 1.458, 0.000, 0.000, "C"),
    (3, "C", "ALA", "A", 1, 2.009, 1.420, 0.000, "C"),
    (4, "O", "ALA", "A", 1, 1.251, 2.390, 0.000, "O"),
    (5, "CB", "ALA", "A", 1, 1.988, -0.773, -1.199, "C"),
    (6, "N", "GLY", "A", 2, 3.332, 1.536, 0.000, "N"),
    (7, "CA", "GLY", "A", 2, 3.970, 2.845, 0.000, "C"),
    (8, "C", "GLY", "A", 2, 5.474, 2.700, 0.000, "C"),
    (9, "O", "GLY", "A", 2, 6.020, 1.600, 0.000, "O"),
    (10, "N", "SER", "A", 3, 6.150, 3.840, 0.000, "N"),
    (11, "CA", "SER", "A", 3, 7.600, 3.900, 0.000, "C"),
    (12, "C", "SER", "A", 3, 8.100, 5.330, 0.000, "C"),
    (13, "O", "SER", "A", 3, 7.330, 6.290, 0.000, "O"),
    (14, "CB", "SER", "A", 3, 8.150, 3.120, 1.190, "C"),
    (15, "OG", "SER", "A", 3, 9.560, 3.150, 1.190, "O"),
]


def write_pdb(path):
    lines = [
        f"ATOM  {s:5d} {n:<4s} {r:3s} {c}{q:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"  1.00  0.00          {e:>2s}"
        for s, n, r, c, q, x, y, z, e in ATOMS
    ]
    path.write_text("\n".join(lines + ["END", ""]))


def write_mmcif(path):
    head = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    rows = [
        f"ATOM {s} {e} {n} {r} {c} 1 {q} {x:.3f} {y:.3f} {z:.3f} {q} {c} 1"
        for s, n, r, c, q, x, y, z, e in ATOMS
    ]
    path.write_text("\n".join(head + rows + ["#", ""]))


def can_render():
    if not shutil.which("Xvfb"):
        return False
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            return os.path.exists(p.chromium.executable_path)
    except Exception:  # noqa: BLE001 - no browser, no render test
        return False


@pytest.mark.skipif(not can_render(), reason="no Xvfb or Playwright Chromium")
@pytest.mark.parametrize(
    "name, fmt",
    [
        ("minimal.pdb", None),
        ("minimal.mmcif", None),
        ("minimal.mmcif", "mmcif"),
        ("structure.tmp", "mmcif"),
    ],
)
def test_renders_a_structure_without_a_trajectory(tmp_path, name, fmt):
    from PIL import Image

    structure = tmp_path / name
    (write_pdb if name.endswith(".pdb") else write_mmcif)(structure)
    given = ["--format", fmt] if fmt else []
    out = tmp_path / "thumbnail.png"
    proc = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--structure",
            str(structure),
            "--trajectory",
            str(tmp_path / "missing.xtc"),
            "--out-file",
            str(out),
            "-H",
            "200",
            "-w",
            "200",
            *given,
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "CREATE_PREVIEW_SEM_DIR": str(tmp_path / "sem")},
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    image = Image.open(out).convert("RGBA")
    # the Mol* canvas inside the 200 px page, a pixel or two short of it
    assert all(190 <= side <= 200 for side in image.size), image.size
    drawn = sum(1 for px in image.getdata() if px[3] > 0)
    assert drawn > 100, "nothing was drawn"


# --- chain colors, as the site's viewer draws them --------------------------------
# Mol*'s "many-distinct" list starts green, orange. Mol* 4 started a
# trajectory's colors as far into it as the model has chains, so a thumbnail
# changed color with the chain count; Mol* 5 starts at the first.
GREEN, ORANGE = (0x1B, 0x9E, 0x77), (0xD9, 0x5F, 0x02)
CA_PDB = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "inputs", "mmcif", "ca.pdb"
)


def ca_chains(path, chain_ids):
    """ca.pdb's 94 CA atoms once per chain ID, 40 A apart, TER between"""
    atoms = [l for l in open(CA_PDB) if l.startswith("ATOM")]
    out = []
    for i, chain in enumerate(chain_ids):
        for l in atoms:
            x = float(l[30:38]) + 40 * i
            out.append(f"{l[:21]}{chain}{l[22:30]}{x:8.3f}{l[38:]}")
        out.append("TER\n")
    path.write_text("".join(out + ["END\n"]))


def write_ca_xtc(path, pdb):
    import MDAnalysis as mda

    u = mda.Universe(str(pdb))
    u.dimensions = [100, 100, 100, 90, 90, 90]
    with mda.Writer(str(path), n_atoms=u.atoms.n_atoms) as w:
        w.write(u.atoms)


def hue_shares(png):
    """The share of the colored pixels within 10 degrees of green, orange"""
    import colorsys

    from PIL import Image

    def hue(rgb):
        return colorsys.rgb_to_hsv(*(v / 255 for v in rgb))

    hues = [
        h * 360
        for h, s, v in (
            hue(px[:3])
            for px in Image.open(png).convert("RGBA").getdata()
            if px[3] > 128
        )
        if s > 0.35 and v > 0.2
    ]
    assert hues, "nothing was drawn in color"
    return [
        sum(abs(h - hue(c)[0] * 360) < 10 for h in hues) / len(hues)
        for c in (GREEN, ORANGE)
    ]


@pytest.mark.skipif(not can_render(), reason="no Xvfb or Playwright Chromium")
@pytest.mark.parametrize("trajectory", [True, False])
@pytest.mark.parametrize(
    "chain_ids, colors",
    [("A", 1), ("AB", 2), ("  ", 2)],
    ids=["one chain", "two chains", "two chains with a blank ID"],
)
def test_chains_take_molstars_colors_in_order(
    tmp_path, chain_ids, colors, trajectory
):
    pdb, xtc = tmp_path / "minimal.pdb", tmp_path / "sampled.xtc"
    ca_chains(pdb, chain_ids)
    if trajectory:
        write_ca_xtc(xtc, pdb)
    out = tmp_path / "thumbnail.png"
    proc = subprocess.run(
        [sys.executable, SCRIPT, "-s", pdb, "-t", xtc, "-o", out],
        capture_output=True,
        text=True,
        env={**os.environ, "CREATE_PREVIEW_SEM_DIR": str(tmp_path / "sem")},
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    green, orange = hue_shares(out)
    if colors == 1:
        assert green > 0.95
    else:
        # the rest is blended pixels at the edges
        assert green > 0.25 and orange > 0.25 and green + orange > 0.9
