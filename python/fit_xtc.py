"""Fit a trajectory onto a reference structure, every atom weighted equally,
keeping each frame's box and time as they were.

The fallback for `gmx trjconv -fit rot+trans` when GROMACS has no mass for an
atom of the reference PDB (#32): Martini beads, the dummy atoms of an
alchemical topology. It writes what that command writes -- coordinates
rotated and translated onto the reference, frame times and boxes untouched --
except that the fit is unweighted, since the masses are what is missing.
cpptraj's `rms` was tried first and rotates the box with the coordinates, so
a rhombic dodecahedron of 5.73 x 5.73 x 4.05 nm came out 0.24 x 4.32 x 4.34.

usage: fit_xtc.py REFERENCE.pdb IN.xtc OUT.xtc
"""

import sys

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.align import rotation_matrix


def fit(reference, trajectory, out):
    ref = mda.Universe(reference).atoms.positions.astype(np.float64)
    ref_centre = ref.mean(axis=0)
    ref = ref - ref_centre

    u = mda.Universe(reference, trajectory)
    if u.atoms.n_atoms != len(ref):
        raise SystemExit(
            f"{trajectory} has {u.atoms.n_atoms} atoms, {reference} {len(ref)}"
        )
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
