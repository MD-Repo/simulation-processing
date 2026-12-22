"""Fit a trajectory onto a reference structure, every atom weighted equally,
keeping each frame's box and time as they were.

The fallback for `gmx trjconv -fit rot+trans` when GROMACS has no mass for an
atom of the reference PDB (#32): Martini beads, the dummy atoms of an
alchemical topology. It writes what that command writes -- coordinates
rotated and translated onto the reference, frame times and boxes untouched --
except that the fit is unweighted, since the masses are what is missing.
cpptraj's `rms` was tried first and rotates the box with the coordinates, so
a rhombic dodecahedron of 5.73 x 5.73 x 4.05 nm came out 0.24 x 4.32 x 4.34.

The reference is the .g96 write_rotated_reference_commands writes (any other
structure file MDAnalysis reads works too). MDAnalysis has no .g96 reader, so
its POSITION block is read here.

usage: fit_xtc.py REFERENCE.g96 IN.xtc OUT.xtc
"""

import sys

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.align import rotation_matrix


def g96_positions(path):
    """Å coordinates of a .g96's POSITION (or POSITIONRED) block.

    GROMACS writes nm in fixed columns, "%5d %-5s %-5s%7d" then three
    "%15.9f" (POSITIONRED: only the three numbers), and a value of 1,000 nm
    or more fills its 15 columns with no space before it, so the columns are
    read, not split on spaces."""
    xyz, block = [], None
    with open(path) as fh:
        for line in fh:
            key = line.strip()
            if key in ("POSITION", "POSITIONRED"):
                block = key
            elif key == "END" and block:
                break
            elif block and not line.startswith("#"):
                at = 24 if block == "POSITION" else 0
                xyz.append(
                    [
                        float(line[at + 15 * k : at + 15 * (k + 1)])
                        for k in range(3)
                    ]
                )
    if not xyz:
        raise SystemExit(f"{path} has no POSITION block")
    return np.array(xyz, dtype=np.float64) * 10.0


def fit(reference, trajectory, out):
    g96 = reference.lower().endswith(".g96")
    if g96:
        ref = g96_positions(reference)
        n_atoms = mda.coordinates.XTC.XTCReader(trajectory).n_atoms
    else:
        ref = mda.Universe(reference).atoms.positions.astype(np.float64)
        n_atoms = mda.Universe(reference, trajectory).atoms.n_atoms
    if n_atoms != len(ref):
        raise SystemExit(
            f"{trajectory} has {n_atoms} atoms, {reference} {len(ref)}"
        )
    if g96:
        u = mda.Universe.empty(n_atoms, trajectory=True)
        u.load_new(trajectory, format="XTC")
    else:
        u = mda.Universe(reference, trajectory)
    ref_centre = ref.mean(axis=0)
    ref = ref - ref_centre
    frames = 0
    with mda.Writer(out, u.atoms.n_atoms) as w:
        for ts in u.trajectory:
            box = None if ts.dimensions is None else ts.dimensions.copy()
            x = u.atoms.positions.astype(np.float64)
            x = x - x.mean(axis=0)
            r, _ = rotation_matrix(x, ref)
            u.atoms.positions = x @ np.asarray(r).T + ref_centre
            ts.dimensions = box
            w.write(u.atoms)
            frames += 1
    return frames


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[-1])
    n = fit(*argv)
    print(f"[*] fitted {n} frames of {argv[1]} onto {argv[0]}, unweighted")


if __name__ == "__main__":
    main(sys.argv[1:])
