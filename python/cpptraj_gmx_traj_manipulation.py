#!/usr/bin/env python3

import sys

# mdr-process 0.34.0+ runs this under SCRIPT_DIR's uv environment (Python
# 3.13+, ParmEd 4.3.1) with a standalone cpptraj. Until then it ran under the
# `simproc` conda env's Python 3.7.12; say so plainly if an old host still does.
if sys.version_info < (3, 13):
    sys.exit(
        f"cpptraj_gmx_traj_manipulation.py needs Python 3.13+ (the uv "
        f"environment), not {sys.version.split()[0]} at {sys.executable}: "
        "install mdr-process 0.34.0 or later"
    )

import os  # noqa: E402
import argparse
import shutil
import struct
import warnings
import subprocess
import numpy as np
import parmed as pmd
import atom_table
import submitted_mmcif
from subprocess import getstatusoutput
from typing import NamedTuple

warnings.filterwarnings("ignore")


# --------------------------------------------------
def get_args():
    """Get command-line arguments"""

    parser = argparse.ArgumentParser(
        description="Convert Amber/NAMD/CHARMM/GROMACS files to GROMACS format"
    )
    parser.add_argument("-t", "--top", required=True, help="Topology file")
    parser.add_argument(
        "-c",
        "--coord",
        help="Coordinate file (PDB/CRD/GRO, or mmCIF: .cif/.mmcif, maybe .gz)",
    )
    parser.add_argument("-f", "--traj", help="Trajectory file (NC/DCD/XTC)")
    parser.add_argument("-r", "--tpr", help="TPR file")
    parser.add_argument("-g", "--gmx", help="GMX exe")
    parser.add_argument(
        "-o", "--outdir", default="processed", help="Output directory"
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    return args


# --------------------------------------------------
def generate_tpr_from_top(gro_file, top_file, outdir, gmx_path):
    """Generate a TPR file from a structure file (.gro or .pdb) and a .top.

    A TPR is what lets `trjconv -pbc mol` make molecules whole: the
    alternative, cpptraj with the coordinate PDB as topology, takes its
    bonds from distances, so a molecule broken across the box is two
    molecules to it and autoimage leaves it broken (review SEQ-4, F6,
    CONV-14: barnase+barstar in 10 fragments). grompp reads a .pdb as -c
    as readily as a .gro.

    Args:
        gro_file: Path to the .gro or .pdb structure file
        top_file: Path to .top topology file (text format)
        outdir: Output directory for generated files
        gmx_path: Path to gmx executable

    Returns:
        Path to generated TPR file, or None if generation fails
    """
    tpr_path = os.path.join(outdir, "generated.tpr")
    mdp_path = os.path.join(outdir, "minimal.mdp")

    # Create minimal MDP file
    with open(mdp_path, "w") as f:
        f.write("; Minimal MDP for TPR generation (no simulation)\n")
        f.write("integrator = md\n")
        f.write("nsteps = 0\n")

    # Run grompp to generate TPR
    cmd = [
        gmx_path,
        "grompp",
        "-f",
        mdp_path,
        "-c",
        gro_file,
        "-p",
        top_file,
        "-o",
        tpr_path,
        "-maxwarn",
        "10",
    ]

    verbose(f"Generating TPR file from {os.path.basename(top_file)}...")
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(top_file) or ".",
    )

    if result.returncode == 0 and os.path.isfile(tpr_path):
        verbose(f"Generated TPR file: {tpr_path}")
        return tpr_path
    else:
        warn(f"Failed to generate TPR: {result.stderr}")
        return None


# --------------------------------------------------
def find_matching_top_file(gro_file):
    """Find a .top file that matches the given .gro file.

    Searches for .top files with similar naming patterns in the same directory.

    Args:
        gro_file: Path to .gro file

    Returns:
        Path to matching .top file, or None if not found
    """
    gro_dir = os.path.dirname(gro_file) or "."
    gro_base = os.path.basename(gro_file)
    gro_stem = os.path.splitext(gro_base)[0]

    # Try exact match first (same name, different extension)
    exact_match = os.path.join(gro_dir, gro_stem + ".top")
    if os.path.isfile(exact_match):
        return exact_match

    # Look for .top files in the same directory
    top_files = [f for f in os.listdir(gro_dir) if f.endswith(".top")]

    if not top_files:
        return None

    # Prefer files with similar naming pattern
    # e.g., for "1hyo_gromacs_cleaned.gro", prefer "1hyo_gromacs_cleaned.top"
    for top_file in top_files:
        top_stem = os.path.splitext(top_file)[0]
        # Check if stems share a common prefix
        if gro_stem.startswith(top_stem) or top_stem.startswith(gro_stem):
            return os.path.join(gro_dir, top_file)

    # If only one .top file exists, use it
    if len(top_files) == 1:
        return os.path.join(gro_dir, top_files[0])

    # Return None if ambiguous
    return None


# --------------------------------------------------
def find_matching_struct_for_top(base_files: list[str], ext: str):
    """Find a structure file (.tpr or .gro) alongside a topology or trajectory file.

    Args:
        base_files: List of path to topology/trajectory files
        ext: Extension to search for (e.g. ".tpr" or ".gro")

    Returns:
        Path to matching file, or None if not found
    """

    for base_file in base_files:
        base_dir = os.path.dirname(base_file) or "."
        base_stem = os.path.splitext(os.path.basename(base_file))[0]

        # Try exact stem match first
        exact_match = os.path.join(base_dir, base_stem + ext)
        if os.path.isfile(exact_match):
            return exact_match

        # Fall back to any file with that extension in the same directory
        candidates = [f for f in os.listdir(base_dir) if f.endswith(ext)]
        if len(candidates) == 1:
            return os.path.join(base_dir, candidates[0])

    return None


# --------------------------------------------------
# A trajectory saved without its water (simulation-processing#79)
#
# Submitters often save a GROMACS trajectory without the water, so it holds
# fewer atoms than the .tpr. Until #79 the bash script handled that with a
# make_ndx group numbered over the .tpr and applied to the trajectory, which
# is numbered over its own atoms: trjconv failed when water was not the last
# block, and otherwise full.xtc lost the ions and lipids the submitter kept,
# or paired coordinates with the wrong atoms. Now the atoms the trajectory
# holds are found here, a .tpr of exactly those atoms is written, and every
# later step uses it, so all numbering is the trajectory's.

# A bond longer than this in frame 1 (nearest periodic image) means the
# trajectory's atoms are not the topology's
LONG_BOND = 3.0
# More than this share of long bonds refuses the trajectory
MAX_LONG_BONDS = 0.01


def trajectory_atom_count(path):
    """The number of atoms in a trajectory file, read by MDAnalysis."""
    import MDAnalysis as mda

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reader = mda.coordinates.core.get_reader_for(path)(path)
        try:
            return reader.n_atoms
        finally:
            reader.close()


def kept_atom_choices(resnames):
    """The atom sets a submitter may have kept, most likely first: the .tpr
    without water, then also without ions, then also without lipids. Each
    is (what was left out, 0-based atom indices in .tpr order)."""
    water = set(KNOWN_WATER)
    ions = water | set(KNOWN_IONS)
    lipids = ions | set(KNOWN_LIPIDS)
    for label, drop in (
        ("water", water),
        ("water and ions", ions),
        ("water, ions and lipids", lipids),
    ):
        yield label, [i for i, r in enumerate(resnames) if r not in drop]


def long_bond_share(universe):
    """The share of the topology's bonds longer than LONG_BOND in the
    current frame, measured to the nearest periodic image when there is a
    box; None when the topology has no bonds."""
    from MDAnalysis.lib.distances import calc_bonds

    try:
        bonds = universe.bonds.indices
    except Exception:
        return None
    if len(bonds) == 0:
        return None
    pos = universe.atoms.positions
    box = universe.dimensions
    if box is None or not usable_box(list(box)):
        box = None
    lengths = calc_bonds(pos[bonds[:, 0]], pos[bonds[:, 1]], box=box)
    return float((lengths > LONG_BOND).sum()) / len(lengths)


def match_tpr_to_trajectory(tpr_file, trajectory_file, outdir, gmx_path):
    """The .tpr to process `trajectory_file` with: `tpr_file` itself when
    the atom counts agree, else a .tpr of exactly the atoms the trajectory
    holds, written to `outdir`. Exits with the reason when no such set of
    atoms can be found, or frame 1 does not fit it."""
    import MDAnalysis as mda

    try:
        n_traj = trajectory_atom_count(trajectory_file)
    except Exception as e:
        warn(
            f"Could not count the atoms of {os.path.basename(trajectory_file)}: {e}"
        )
        return tpr_file
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(tpr_file)
    n_top = len(u.atoms)
    name = os.path.basename(trajectory_file)
    if n_traj == n_top:
        return tpr_file
    if n_traj > n_top:
        sys.exit(
            f"{name} has {n_traj} atoms, more than the {n_top} of "
            f"{os.path.basename(tpr_file)}"
        )

    tried = []
    for label, keep in kept_atom_choices([str(r) for r in u.atoms.resnames]):
        tried.append(f"without {label} {len(keep)}")
        if len(keep) == n_traj:
            break
    else:
        sys.exit(
            f"{name} has {n_traj} atoms and {os.path.basename(tpr_file)} "
            f"{n_top}; no set of the .tpr's atoms has that many ("
            + ", ".join(tried)
            + "). Upload a trajectory with every atom, or the .tpr it was "
            "written with."
        )

    ndx = os.path.join(outdir, "trajectory_atoms.ndx")
    with open(ndx, "w") as fh:
        fh.write("[ trajectory_atoms ]\n")
        for start in range(0, len(keep), 15):
            fh.write(
                " ".join(str(i + 1) for i in keep[start : start + 15]) + "\n"
            )
    reduced = os.path.join(outdir, "trajectory_atoms.tpr")
    rv = subprocess.run(
        [gmx_path, "convert-tpr", "-s", tpr_file, "-n", ndx, "-o", reduced],
        input="0\n",
        capture_output=True,
        text=True,
    )
    if rv.returncode != 0 or not os.path.isfile(reduced):
        sys.exit(
            f"gmx convert-tpr could not write {reduced}: {rv.stderr[-2000:]}"
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = mda.Universe(reduced, trajectory_file)
    share = long_bond_share(r)
    if share is not None and share > MAX_LONG_BONDS:
        sys.exit(
            f"{name} has the atom count of {os.path.basename(tpr_file)} "
            f"without {label} ({n_traj}), but {share:.0%} of its bonds are "
            f"longer than {LONG_BOND} A in frame 1, so its atoms are not those"
        )
    verbose(
        f"{name} holds {n_traj} of the {n_top} atoms of "
        f"{os.path.basename(tpr_file)} (without {label}); processing with "
        f"{os.path.basename(reduced)}"
    )
    return reduced


# --------------------------------------------------
def prepare_coordinates(coordinate_file, fmt, outdir):
    """The coordinate file every path below can read; an mmCIF is converted.

    A PDB, GRO or CRD is returned as it is. A submitted mmCIF (mdrepo-rs#141
    part 1) is decompressed and given the auth_* columns ParmEd reads names
    from (see submitted_mmcif), which is all cpptraj and ParmEd need on the
    AMBER and NAMD paths. GROMACS cannot read an mmCIF at all -- not grompp,
    not editconf -- so on that path it becomes a .gro, which grompp takes as
    -c and write_gromacs_bash copies to full.gro, exactly as it would a
    submitted .gro. A .gro holds every coordinate a PDB cannot (nm, 8.3f, to
    9999.999 nm), which is the point of accepting the mmCIF.

    Raises ValueError when the mmCIF cannot be used: it names the file, and
    failing here is better than every path below failing in its own way.
    """

    if not submitted_mmcif.is_mmcif(coordinate_file):
        return coordinate_file

    prepared, added, notes = submitted_mmcif.prepare(coordinate_file, outdir)
    changes = notes + (
        ["filled " + ", ".join(added) + " for ParmEd"] if added else []
    )
    if changes:
        verbose(f"{os.path.basename(coordinate_file)}: " + "; ".join(changes))
    if fmt != "gromacs":
        return prepared

    gro = os.path.join(outdir, "submitted_structure.gro")
    save_gro(pmd.load_file(prepared), gro)
    verbose(
        f"Wrote {os.path.basename(gro)} from {os.path.basename(coordinate_file)}"
    )
    return gro


# --------------------------------------------------
def main():
    """LFG"""

    args = get_args()
    fmt = detect_format(args.top, args.tpr)
    topology_file = args.top
    try:
        coordinate_file = prepare_coordinates(args.coord, fmt, args.outdir)
    except Exception as e:
        sys.exit(f"Cannot use the structure file {args.coord}: {e}")
    trajectory_file = args.traj
    tpr_file = args.tpr
    # A .tpr given as the topology is the .tpr: mdr-process passes the
    # submitted topology as --top and never --tpr, so without this a
    # .tpr upload got no atom tables (mdrepo-rs#141) and was never matched
    # to a water-free trajectory (#79)
    if (
        not tpr_file
        and topology_file
        and topology_file.lower().endswith(".tpr")
    ):
        tpr_file = topology_file

    if fmt == "gromacs":
        verbose("Detected GROMACS files. Running GROMACS workflow...")
        gmx_path = args.gmx or which("gmx")

        # Auto-generate TPR if not provided
        if not tpr_file and topology_file.endswith(".gro"):
            # topology is a .gro — find a matching .top and generate TPR
            top_file = find_matching_top_file(topology_file)
            if top_file:
                verbose(f"No TPR provided. Found topology: {top_file}")
                tpr_file = generate_tpr_from_top(
                    topology_file, top_file, args.outdir, gmx_path
                )
                if not tpr_file:
                    warn(
                        "Could not generate TPR file. Some operations may fail."
                    )
            else:
                warn("No TPR provided and no matching .top file found.")
        elif not tpr_file and topology_file.endswith(".top"):
            # topology is a .top — look for a .tpr to use directly, or a .gro to generate one
            tpr_file = find_matching_struct_for_top(
                [topology_file, trajectory_file], ".tpr"
            )
            if tpr_file:
                verbose(f"Found TPR file alongside .top: {tpr_file}")
            else:
                # A .gro beside the .top, else the submitted coordinate file
                # (.pdb or .gro), else a .pdb beside the .top. A .top with a
                # .pdb used to go straight to the cpptraj path, which cannot
                # make molecules whole.
                struct_file = find_matching_struct_for_top(
                    [topology_file, trajectory_file], ".gro"
                )
                if (
                    not struct_file
                    and coordinate_file
                    and coordinate_file.lower().endswith((".pdb", ".gro"))
                    and os.path.isfile(coordinate_file)
                ):
                    struct_file = coordinate_file
                if not struct_file:
                    struct_file = find_matching_struct_for_top(
                        [topology_file, trajectory_file], ".pdb"
                    )
                if struct_file:
                    verbose(
                        f"No TPR found. Generating from {os.path.basename(topology_file)} + {os.path.basename(struct_file)}..."
                    )
                    tpr_file = generate_tpr_from_top(
                        struct_file, topology_file, args.outdir, gmx_path
                    )
                    if not tpr_file:
                        warn(
                            "Could not generate TPR file. Some operations may fail."
                        )
                else:
                    warn(
                        "No TPR, GRO or PDB found alongside .top file. Some operations may fail."
                    )

        if tpr_file and trajectory_file:
            matched = match_tpr_to_trajectory(
                tpr_file, trajectory_file, args.outdir, gmx_path
            )
            if matched != tpr_file:
                # The submitted structure still holds every atom; full.gro
                # comes from the matched .tpr instead
                tpr_file = matched
                coordinate_file = None

        lipid_present = detect_lipids_gromacs(
            topology_file, tpr_file, args.outdir, gmx_path
        )
        bash_script = write_gromacs_bash(
            topology_file,
            trajectory_file,
            tpr_file,
            coordinate_file,
            args.outdir,
            lipid_present,
            gmx_path,
        )

        verbose(f"Running GROMACS processing script: {bash_script}")
        rv, out = subprocess.getstatusoutput(bash_script)
        if rv == 0:
            verbose("GROMACS processing completed.")
            label_gromacs_pdbs(args.outdir, lipid_present)
            write_gromacs_atom_tables(tpr_file, args.outdir, lipid_present)
        else:
            sys.exit(f"Failed to run '{bash_script}':\n{out}")

    elif fmt == "namd":
        verbose("Detected NAMD/PSF topology. Processing trajectory...")
        process_namd_trajectory(
            topology_file,
            coordinate_file,
            trajectory_file,
            args.outdir,
            coordinate_name=args.coord and os.path.basename(args.coord),
        )
        verbose("NAMD trajectory processing completed.")

    elif fmt == "charmm":
        verbose("CHARMM support will be added later.")

    elif fmt == "amber":
        verbose("Detected Amber topology. Processing trajectory...")
        process_amber_trajectory(
            topology_file, coordinate_file, trajectory_file, args.outdir
        )
        verbose("Amber trajectory processing completed.")
    else:
        sys.exit("Unable to detect format")

    # A cpptraj failure now fails the run. Until 2026-08-11 it did not: every
    # call site warned and carried on, and this function returned normally, so
    # the script exited 0 having printed both "cpptraj full failed with exit
    # code 256" and "trajectory processing completed" (ticket 2175). The only
    # thing that caught it was mdr-process separately checking that the
    # expected outputs exist -- a check any other caller would have to
    # duplicate. The "completed" lines above are left as they were, because
    # they describe reaching the end of a workflow, not its success; this is
    # the verdict.
    if CPPTRAJ_FAILURES:
        sys.exit(
            "cpptraj failed during processing: "
            + "; ".join(CPPTRAJ_FAILURES)
            + " -- see the cpptraj output above for the reason"
        )

    mismatches = check_atom_counts(args.outdir)
    if mismatches:
        sys.exit(
            "the converted files do not describe the same atoms: "
            + "; ".join(mismatches)
        )


# --------------------------------------------------
def verbose(msg):
    print(f"[*] {msg}")


# --------------------------------------------------
def warn(msg):
    print(f"[!] {msg}", file=sys.stderr)


# Every cpptraj failure seen during this run. main() exits non-zero if this is
# non-empty. Before 2026-08-11 a failing cpptraj only produced a warn() and the
# script still exited 0 -- ticket 2175's log shows "cpptraj full failed with
# exit code 256" followed by "trajectory processing completed", and the only
# reason it was caught at all is that mdr-process separately checks the
# expected output files exist ("Command succeeded but failed to create ...").
# Anything downstream that did not verify outputs would have read it as success.
CPPTRAJ_FAILURES = []

# One machine-readable line for mdr-process, emitted exactly once per run. See
# report_time_axis() for the values and why "unknown" is not treated as absent.
TIME_AXIS_MARKER = "[mdrepo] source_has_time_axis="

# The frame spacing recovered from the source trajectory's own header, in ps,
# or "unknown". See source_sampling_ps() for why this is worth more than either
# the metadata declaration or anything measurable after conversion.
SAMPLING_MARKER = "[mdrepo] source_sampling_ps="

# One AKMA time unit in ps. CHARMM and NAMD write the integration timestep into
# the DCD header in AKMA units; multiplying by NSAVC gives the spacing between
# saved frames. Same constant MDAnalysis uses (1 / 20.45482949774598).
AKMA_TO_PS = 4.888821e-2


# --------------------------------------------------
def run_cpptraj(cppin, label, capture=True, fatal=True):
    """Run cpptraj on an input file, recording any failure

    Returns (returncode, combined output). Replaces the os.system calls this
    script used to make, for two reasons beyond capturing the text:

    os.system returns a *wait status*, not an exit code, which is why the old
    log line read "failed with exit code 256" for what was really exit code 1.
    And a failure recorded here makes the whole run exit non-zero at the end,
    rather than warning into a log nobody reads.

    Output is captured by default so callers can parse cpptraj's own trajin
    report. It is echoed to our stdout regardless, because it is the only
    diagnosis of a conversion failure and mdr-process quotes our stdout into
    the error it raises.

    `fatal=False` for the steps that have a designed fallback, and this
    distinction matters: the frame0 and conf extractions feed a parmed load
    guarded by `if os.path.isfile(...)` inside a try/except that explicitly
    tolerates the file being absent, and the conf path prefers the submitter's
    own coordinate file anyway. Those two were the calls previously sent to
    /dev/null with their status ignored, so treating them as fatal now would
    start failing directories that recover today. A non-fatal failure is still
    warned about; it just does not condemn the run.
    """

    result = subprocess.run(
        ["cpptraj", "-i", cppin],
        capture_output=capture,
        text=True,
    )
    out = ""
    if capture:
        out = (result.stdout or "") + (result.stderr or "")
        if out.strip():
            print(out, end="" if out.endswith("\n") else "\n")

    if result.returncode != 0:
        warn(f"cpptraj {label} failed with exit code {result.returncode}")
        if fatal:
            CPPTRAJ_FAILURES.append(f"{label} (exit {result.returncode})")
        else:
            warn(f"cpptraj {label} has a fallback; continuing")

    return result.returncode, out


# --------------------------------------------------
def trajectory_has_time_axis(cpptraj_output):
    """Whether cpptraj reported a `time` variable in the trajectory it read

    cpptraj's trajin report enumerates exactly what a file holds, e.g.

        '..._0.nc' is a NetCDF AMBER trajectory with coordinates, box, ...

    for MDR00048669's trajectory -- no `time` -- against `with coordinates,
    time, box` for one that has it. That report is free: the command already
    runs, and this only reads what it printed.

    Returns True, False, or None when no such line was found (a format whose
    report we cannot parse, which must not be mistaken for "no time axis").
    """

    for line in cpptraj_output.splitlines():
        if " is a " in line and " with " in line:
            contents = line.split(" with ", 1)[1]
            # The real line continues past the contents list with the parm and
            # box, e.g. "... with coordinates, box, Parm foo.prmtop (Truncated
            # octahedron box) (reading 1 of 5614)". Cut at " Parm " so a file
            # or path that happens to contain "time" cannot be read as a time
            # variable -- a false positive there would silently restore the
            # fabricated spacing this whole change exists to stop.
            contents = contents.split(" Parm ", 1)[0]
            # Split on periods as well as commas: some formats end the list
            # with a period ("with coordinates, time."), which would otherwise
            # leave the last field as "time." and never match.
            fields = [
                f.strip() for f in contents.replace(".", ",").split(",")
            ]
            return "time" in fields
    return None


# --------------------------------------------------
def report_time_axis(has_time):
    """Emit the one marker line mdr-process reads

    `false` is a positive finding: cpptraj read the file and said it carries no
    time. That is the case worth acting on -- conversion to XTC stamps
    cpptraj's default 1 ps/frame onto the output, so by the time anything
    measures the converted file the fabricated spacing is indistinguishable
    from a real one.

    `unknown` means we could not tell, and mdr-process treats it as today's
    behaviour rather than as absence. Reporting absence we did not establish
    would fail directories over a parsing gap.
    """

    value = {True: "true", False: "false", None: "unknown"}[has_time]
    print(f"{TIME_AXIS_MARKER}{value}")


# --------------------------------------------------
def dcd_sampling_ps(path):
    """Frame spacing in ps from a DCD header, or None if it cannot be read

    DCD stores the integration timestep (DELTA) and the number of steps between
    saved frames (NSAVC), which is everything needed -- but cpptraj does not
    expose either, and reports a DCD as holding only `coords`. So a DCD lands
    in trajectory_has_time_axis()'s "unknown" bucket, conversion stamps 1
    ps/frame onto the XTC, and the fabricated spacing is measured back as
    though it were real. Reading the header here is what breaks that chain.

    Parsed by hand rather than with MDAnalysis, which reads this correctly:
    written when the script ran under the simproc env, which had no
    MDAnalysis, and kept because it reads 92 bytes and is pinned by tests
    (test_dcd_sampling.py). The layout is fixed and ancient; offsets below are
    from readdcd.h, the reference implementation MDAnalysis itself vendors:

        0..3    block size, always 84 -- also the endianness tell
        4..7    "CORD"
        8..11   NSET    number of frames
        12..15  ISTART  starting step
        16..19  NSAVC   steps between saved frames
        44..47  DELTA   timestep: float32 if CHARMM, float64 if X-PLOR
        84..87  CHARMM version, nonzero for CHARMM/NAMD files

    Returns None rather than raising for anything unexpected: failing to
    recover the spacing is a normal outcome that falls back to the declaration,
    not an error worth killing a conversion over.
    """

    try:
        with open(path, "rb") as fh:
            head = fh.read(92)
        if len(head) < 92:
            return None

        # Endianness comes from the leading 84, not from the platform: DCDs get
        # copied between machines and the magic is the only thing that says.
        for endian in ("<", ">"):
            if struct.unpack(endian + "i", head[0:4])[0] == 84:
                break
        else:
            return None

        if head[4:8] != b"CORD":
            return None

        nsavc = struct.unpack(endian + "i", head[16:20])[0]
        is_charmm = struct.unpack(endian + "i", head[84:88])[0] != 0

        # X-PLOR widens DELTA to a double over the same offset CHARMM uses for
        # a float. Reading the wrong width gives garbage, not a small error.
        if is_charmm:
            delta = struct.unpack(endian + "f", head[44:48])[0]
        else:
            delta = struct.unpack(endian + "d", head[44:52])[0]

        sampling_ps = delta * AKMA_TO_PS * nsavc
        if nsavc <= 0 or not (0 < sampling_ps < float("inf")):
            return None
        return sampling_ps
    except Exception as e:
        warn(f"Could not read DCD header from {path}: {e}")
        return None


# --------------------------------------------------
def source_sampling_ps(trajectory_file):
    """Frame spacing recovered from the source trajectory, or None

    Only DCD is handled, because DCD is the only format we ingest that carries
    the spacing in a header cpptraj declines to expose. Formats with a real
    time axis (NetCDF, XTC) survive conversion with their timing intact and are
    measured correctly downstream; formats without one have nothing to recover.
    """

    if not trajectory_file or not os.path.isfile(trajectory_file):
        return None
    if trajectory_file.lower().endswith(".dcd"):
        return dcd_sampling_ps(trajectory_file)
    return None


# --------------------------------------------------
def report_source_sampling(sampling_ps):
    """Emit the frame-spacing marker mdr-process reads

    `unknown` is the honest answer for every format we cannot recover, and
    mdr-process falls back to the metadata declaration or the measurement. Only
    a positive number here overrides those.
    """

    value = "unknown" if sampling_ps is None else repr(float(sampling_ps))
    print(f"{SAMPLING_MARKER}{value}")


# --------------------------------------------------
def time_action(sampling_ps):
    """cpptraj `time` action stamping a real frame spacing, or "" if unknown

    Without this, converting a source that cpptraj reports as coords-only
    writes an XTC whose frames are 1 ps apart -- a spacing nothing in the
    simulation ever had. That number does not just mislead our own duration
    arithmetic: full.xtc and minimal.xtc are published, so every downstream
    consumer inherits the fabricated time axis too.

    Emitted only when the spacing was actually recovered. Guessing here would
    reproduce the original bug with a different constant.
    """

    if sampling_ps is None:
        return ""
    return f"time time0 0 dt {sampling_ps}\n"


# --------------------------------------------------
def detect_format(top_file, tpr_file):
    exts = set(
        map(
            lambda f: os.path.splitext(f)[1].lower(),
            filter(None, [top_file, tpr_file]),
        )
    )

    if exts.intersection(set([".prmtop", ".parm7"])):
        return "amber"

    if exts.intersection(set([".psf"])):
        return "namd"

    if exts.intersection(set([".rtf", ".prm"])):
        return "charmm"

    # NB: A ".top" file is not sufficient for the topology
    # but the meta check should ensure that either a ".tpr"
    # or ".gro" file is also available.
    if exts.intersection(set([".top", ".tpr", ".gro"])):
        return "gromacs"

    return None


# --------------------------------------------------
def usable_box(box):
    """Whether `box` describes a real unit cell.

    Judged on the three lengths alone. A simulation run without a periodic
    box reports zero lengths with the default 90 degree angles, which is not
    a box but is not all zeros either, so a test over all six values calls it
    real. Everything downstream then believes there is a cell to work in:
    cpptraj is told to autoimage, and parmed is handed a zero-length cell it
    cannot turn into box vectors.
    """
    if box is None:
        return False
    return all(abs(v) > 1e-6 for v in list(box)[:3])


def has_box(frame):
    return usable_box(getattr(frame, "box", None))


class FirstFrame(NamedTuple):
    """What this script needs to know about a trajectory's first frame.

    `box` is [a, b, c, alpha, beta, gamma] in angstroms and degrees, or None
    when there is none: cpptraj wrote no box line, or could not read the
    frame at all (`frame_error` then says why). Pass the frame through
    has_box before trusting the box: a run without a periodic cell can still
    report zero lengths.
    """

    box: list[float] | None
    atom_names: set[str]
    residue_names: set[str]
    frame_error: str | None = None


def restart_box(lines):
    """The box of an Amber ASCII restart's lines, or None if it has none.

    Layout: a title, then "natoms [time]", then the coordinates six to a line
    (12 characters each), then velocities if written, then one box line.
    read_first_frame writes with `novelocity`, so anything after the
    coordinates is the box. Read by column, not by whitespace: a value of
    1,000 or more fills its 12 characters (F12.7) and touches the one before.
    """
    if len(lines) < 2 or not lines[1].split():
        raise ValueError("not an Amber restart: no atom count on line 2")
    natoms = int(lines[1].split()[0])
    rest = [
        line for line in lines[2 + (3 * natoms + 5) // 6 :] if line.strip()
    ]
    if not rest:
        return None
    line = rest[0].rstrip("\n")
    values = [float(line[i : i + 12]) for i in range(0, len(line) - 11, 12)]
    if len(values) < 3:
        raise ValueError(f"short box line in Amber restart: {line!r}")
    if len(values) < 6:
        values += [90.0] * (6 - len(values))
    return values[:6]


def info_names(path):
    """Column 2 (the name) of a cpptraj `atominfo` or `resinfo` table."""
    names = set()
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if len(fields) >= 2:
                names.add(fields[1])
    return names


def run_cpptraj_quiet(cppin, outputs):
    """Run cpptraj on `cppin`; return None if it made `outputs`, else why not.

    Not run_cpptraj: that echoes cpptraj's output into the log and records
    failures as fatal, and these reads were silent under pytraj.
    """
    for path in outputs:
        if os.path.exists(path):
            os.remove(path)
    result = subprocess.run(
        ["cpptraj", "-i", cppin], capture_output=True, text=True
    )
    missing = [os.path.basename(p) for p in outputs if not os.path.isfile(p)]
    if result.returncode == 0 and not missing:
        return None
    out = ((result.stdout or "") + (result.stderr or "")).strip()
    errors = [line for line in out.splitlines() if "Error" in line]
    return (
        f"exit {result.returncode}"
        + (f", no {', '.join(missing)}" if missing else "")
        + (": " + " | ".join(errors[:4]) if errors else "")
    )


def read_first_frame(topology_file, frames_file, outdir, conf_pdb=None):
    """Box and atom/residue names of `frames_file`'s first frame, via cpptraj.

    This replaces pytraj (iterload, then traj[0].box, traj.top.atoms and
    traj.top.residues, and write_traj for conf.pdb), the only reason the
    script needed the simproc conda env. pytraj is cpptraj's own reader and
    PDB writer behind Python bindings, so asking cpptraj directly reads the
    same topology and frame the same way.

    Two cpptraj runs, to keep pytraj's behaviour when only the frame is bad.
    pytraj loaded the topology on its own, so its atom and residue names held
    even when the trajectory could not be read (a format cpptraj does not
    know, or an atom count that disagrees with the topology); it then printed
    "Global index 0 is out of range" and handed back an empty frame with a
    zero box, i.e. "no box". So:

      - topology unreadable: RuntimeError, as pytraj raised;
      - frame unreadable: box None, `frame_error` set, conf.pdb not written.

    If `conf_pdb` is given, the frame is also written there as a PDB, as
    `pt.write_traj(conf_pdb, traj, frame_indices=[0], format="pdb")` did,
    plus include_ep. Byte-identical for an Amber prmtop without extra points. With a PSF or PDB topology cpptraj
    writes the frame's box as CRYST1 where pytraj took it from the topology
    (none, or zeros and nan); only the prmtop path writes conf.pdb.
    """
    stem = os.path.join(outdir, "first_frame")
    atoms = stem + "_atoms.dat"
    residues = stem + "_residues.dat"
    names_in = stem + "_names.in"
    with open(names_in, "w") as f:
        f.write(f"parm {topology_file}\n")
        f.write(f"atominfo * out {atoms}\n")
        f.write(f"resinfo * out {residues}\n")
    why = run_cpptraj_quiet(names_in, [atoms, residues])
    if why:
        raise RuntimeError(
            f"cpptraj could not read topology {topology_file} ({why})"
        )

    restart = stem + ".rst7"
    frame_in = stem + ".in"
    with open(frame_in, "w") as f:
        f.write(f"parm {topology_file}\n")
        f.write(f"trajin {frames_file} 1 1\n")
        f.write(f"trajout {restart} restart novelocity\n")
        if conf_pdb:
            # include_ep, as every PDB this script writes (test_atom_counts);
            # pytraj's write_traj left extra points out of conf.pdb.
            f.write(f"trajout {conf_pdb} pdb include_ep\n")
        f.write("run\n")
    why = run_cpptraj_quiet(frame_in, [restart])
    if why:
        warn(
            f"cpptraj could not read the first frame of {os.path.basename(frames_file)} "
            f"({why}); treating it as having no box"
        )
        return FirstFrame(None, info_names(atoms), info_names(residues), why)

    with open(restart) as fh:
        box = restart_box(fh.read().splitlines())
    return FirstFrame(box, info_names(atoms), info_names(residues))


def bounding_box(structure):
    """A cell big enough to hold `structure`, with 5 angstroms of clearance.

    The GRO format always wants the box line, even for a simulation that had
    no periodic box. Parmed writes one itself in that case, but takes the
    extent along the wrong axis -- per atom rather than per dimension -- so
    the numbers it puts there do not describe the molecule at all.

    Returns None if the structure has no coordinates to measure.
    """
    coords = getattr(structure, "coordinates", None)
    if coords is None:
        return None
    extent = coords.max(axis=0) - coords.min(axis=0) + 5.0
    return [
        float(extent[0]),
        float(extent[1]),
        float(extent[2]),
        90.0,
        90.0,
        90.0,
    ]


def keep_mask(structure, strip_residues):
    """A per-atom 0/1 mask over `structure`, 1 where the atom is kept.

    Parmed reads `structure[selection]` one of two ways: as a list of atom
    indices, or -- when the length of the selection happens to equal the atom
    count -- as a boolean mask. So a plain index list changes meaning the
    moment nothing is stripped: `[0, 1, 2, ...]` read as a mask deselects
    atom 0, because 0 is false, and the first atom of the structure silently
    disappears. A mask means the same thing at every length.
    """
    return [
        0 if atom.residue.name in strip_residues else 1
        for atom in structure.atoms
    ]


def check_gro(path, expected_atoms):
    """Raise unless `path` is a complete .gro holding `expected_atoms` atoms.

    Nothing anywhere read a .gro back after writing it, and that is how both
    of the 2026-09 defects reached 49,602 published simulations. One wrote
    every atom line and then died before the box line. The other wrote a
    correct count line, one atom, and then died inside parmed's molecule
    matching. Both produced a file that exists, has a plausible size, and is
    wrong. Neither the caller nor mdr-process looked inside.

    Three things are checked, and each one alone would have caught a real bug:

      the count line matches the structure   -- catches a lost atom, which is
                                                what made 2,959 files short by
                                                exactly one
      the atom lines present match the count -- catches a truncated write,
                                                which is what made 46,578
                                                files declare thousands and
                                                hold one
      a box line is there                    -- catches the ZeroDivisionError
                                                that fired after every atom
                                                line was already on disk

    This reads the file rather than trusting the writer, for the same reason
    push_sim_files.py reads objects back out of IRODS: the writer's opinion
    that it succeeded is not evidence.
    """
    with open(path) as fh:
        lines = fh.read().splitlines()

    if len(lines) < 3:
        raise ValueError(
            f"{path}: {len(lines)} lines, too short to be a .gro"
        )

    try:
        declared = int(lines[1].strip())
    except ValueError:
        raise ValueError(f"{path}: count line is {lines[1]!r}, not a number")

    if declared != expected_atoms:
        raise ValueError(
            f"{path}: declares {declared} atoms, structure has {expected_atoms}"
        )

    # A .gro is title + count + N atom lines + box, so a correct file has
    # N + 3 lines. Work out whether the last line is a box before counting,
    # because a file that lost only its box line otherwise reports as one
    # atom short, which sends the reader after the wrong bug.
    box = lines[-1].split()
    lengths = None
    if len(box) in (3, 9):
        try:
            lengths = [float(v) for v in box[:3]]
        except ValueError:
            lengths = None

    present = len(lines) - 3
    if present != declared:
        raise ValueError(
            f"{path}: declares {declared} atoms, holds {present} atom lines"
            + (
                ""
                if lengths is not None
                else ", and its last line is not a box"
            )
        )

    if lengths is None:
        raise ValueError(
            f"{path}: last line is {lines[-1]!r}, not a box line"
        )
    if not all(abs(v) > 1e-6 for v in lengths):
        raise ValueError(f"{path}: box line has a zero length: {lengths}")


def save_gro(structure, path):
    """Write `structure` to `path` as a .gro, with a box line that is real.

    `combine="all"` is required, not an optimisation. Without it parmed's
    GRO writer calls `struct.split()` to group atoms into moleculetypes, and
    that loop raises `RuntimeError: Could not find <Atom ...>` MID-WRITE for
    any structure whose bonded groups it cannot match -- after the count line
    and a handful of atom lines are already on disk. That is how 46,578
    released `minimal.gro` files came to declare thousands of atoms and hold
    one. `combine="all"` skips the split entirely (`gromacsgro.py:257`), and
    parmed's own docstring is explicit that only the default may reorder
    atoms: every other value leaves the order alone, which is what we want,
    because the order is the topology's.

    Verified against 40 released simulations: byte-identical to the default
    wherever the default succeeds (27 of 27), and succeeds on all 13 where
    the default raises. Reprocessing does NOT fix these files without it --
    proved on MDR00021551, where a clean reprocess still wrote no .gro at
    all.

    A failed write is not left behind. Parmed writes the box last, so a write
    that dies there leaves a file holding every atom line and no box line --
    one that looks complete, passes a size check, and is not a valid .gro.
    """
    if not usable_box(getattr(structure, "box", None)):
        structure.box = bounding_box(structure)
    if os.path.isfile(path):
        os.remove(path)
    try:
        structure.save(path, format="gro", combine="all")
        check_gro(path, len(structure.atoms))
    except Exception:
        if os.path.isfile(path):
            os.remove(path)
        raise


# --------------------------------------------------
def box_action(box_present):
    """The cpptraj line that settles the box: `autoimage` or `box nobox`

    With a unit cell, `autoimage`. The full trajectory has always had this;
    the stripped one never did, and the stripped one is what becomes
    minimal.xtc and then the sampled.xtc video. So a complex whose chains sit
    in different periodic images -- an FXR ligand-binding domain and its
    coactivator peptide, say -- was written to the video with the peptide
    flung to the far side of the box, jumping a whole box vector between
    frames. Nothing was wrong with the simulation or with full.xtc. Only the
    video.

    Without one, `box nobox`, so cpptraj writes a zero box. Writing nothing
    is not the same: cpptraj still carries whatever cell it read with the
    trajectory into every output frame. MDR00105222 (a CA-only PSF + DCD with
    no periodic cell) came out of the standalone cpptraj 6.4.4 build with
    [inf, inf, 0, 2.06, -inf, -inf, ...] as the box of all 20,000 frames of
    full.xtc and minimal.xtc; simproc's build of the same version happened to
    write zeros. Found 2026-11-09, after simproc was retired (#35).
    """

    if not box_present:
        return "box nobox\n"
    return "autoimage\n"


# --------------------------------------------------
def process_stripped_trajectory(
    topology_file,
    trajectory_file,
    outdir,
    strip_mask,
    prefix,
    fit_mask=None,
    sampling_ps=None,
    box_present=False,
):
    """Process a stripped trajectory with principal rotation workflow.

    Workflow:
    1. Extract first frame, strip atoms, rotate to principal components, rotate 90° Z
    2. Superimpose full trajectory to rotated reference

    Args:
        topology_file: Path to topology file (prmtop, psf, etc.)
        trajectory_file: Path to trajectory file (nc, xtc, dcd, etc.)
        outdir: Output directory
        strip_mask: cpptraj strip mask (e.g., ':WAT,HOH,NA,CL')
        prefix: Output file prefix (e.g., 'minimal' or 'minimal_lipid')
        sampling_ps: Frame spacing recovered from the source, stamped onto the
            output so the published trajectory carries a real time axis
        box_present: Whether the source carries a unit cell, enabling the
            autoimage that keeps a multi-chain complex whole (see below)

    Returns:
        tuple: (xtc_path, pdb_path, ref_path) or (None, None, None) on failure
    """

    if fit_mask is None:
        fit_mask = backbone_fit_mask({"CA", "C", "N"})
    output_xtc = os.path.join(outdir, f"{prefix}.xtc")
    output_pdb = os.path.join(outdir, f"{prefix}.pdb")
    ref_pdb = os.path.join(outdir, f"{prefix}_ref.pdb")
    base_cppin = os.path.join(outdir, f"cpptraj_{prefix}")

    # Step 1: Extract first frame, strip, rotate to principal components, then orient vertically
    # principal dorotation aligns longest axis with X, we want it along Y (vertical)
    # rotate z 90: X→Y (long axis now vertical)
    # rotate x -90: adjust if needed to get proper front-facing orientation
    verbose(f"  Creating rotated reference structure for {prefix}...")
    cppin_ref = base_cppin + "_ref.in"
    with open(cppin_ref, "w") as f:
        f.write(f"parm {topology_file}\n")
        f.write(f"trajin {trajectory_file} 1 1\n")
        # Before strip, so the imaging sees whole molecules and a real box.
        # The principal axes are measured from this frame; a chain sitting in
        # the wrong periodic image drags them off and tilts the whole video.
        f.write(box_action(box_present))
        f.write(f"strip {strip_mask}\n")
        f.write(f"principal {fit_mask} dorotation\n")
        f.write("rotate z 90\n")
        f.write("rotate x -90\n")
        f.write(f"trajout {ref_pdb} pdb include_ep\n")
        f.write("run\n")
    rv, _ = run_cpptraj(cppin_ref, f"{prefix} reference")
    if rv != 0:
        return None, None, None
    fix_pdb_element_symbols(ref_pdb)

    # Step 2: Process full trajectory, RMS fit to rotated reference
    # Load reference with stripped topology, load traj with full topology and strip on-the-fly
    verbose(f"  Superimposing {prefix} trajectory to rotated reference...")
    cppin_traj = base_cppin + ".in"
    with open(cppin_traj, "w") as f:
        f.write(f"parm {topology_file} [full]\n")
        f.write(f"parm {topology_file} [stripped]\n")
        f.write(f"parmstrip {strip_mask} parmindex 1\n")
        f.write(f"reference {ref_pdb} parm [stripped] [rotref]\n")
        f.write(f"trajin {trajectory_file} parm [full]\n")
        # MUST precede both strip and rms. Imaging needs the unrotated box:
        # `rms` rewrites coordinates into the reference's frame, after which
        # the stored box vectors no longer describe the periodic lattice and
        # imaging silently does the wrong thing. Stripping first would also
        # remove the solvent that tells autoimage which molecules are mobile.
        f.write(box_action(box_present))
        f.write(f"strip {strip_mask}\n")
        f.write(f"rms ref [rotref] {fit_mask}\n")
        f.write(time_action(sampling_ps))
        f.write(f"trajout {output_xtc} xtc\n")
        f.write(f"trajout {output_pdb} pdb include_ep onlyframes 1\n")
        f.write("run\n")
    rv, _ = run_cpptraj(cppin_traj, prefix)
    if rv != 0:
        return None, None, None
    fix_pdb_element_symbols(output_pdb)

    return output_xtc, output_pdb, ref_pdb


# --------------------------------------------------
def detect_lipids_gromacs(topfile, tpr_file, outdir, gmx_path):
    """Detect if Lipids are present using make_ndx output"""

    verbose("Detecting lipids in GROMACS system...")
    ndx_path = os.path.join(outdir, "index.ndx")

    if tpr_file:
        topfile = tpr_file

    try:
        subprocess.run(
            [gmx_path, "make_ndx", "-f", topfile, "-o", ndx_path],
            input="q\n",
            text=True,
            capture_output=True,
            check=True,
        )
        with open(ndx_path, "r") as f:
            content = f.read()
        if "Lipid" in content:
            verbose("Lipid group detected.")
            return True
        else:
            verbose("No Lipid group detected.")
            return False
    except subprocess.CalledProcessError as e:
        warn(f"Error detecting lipids: {e}")
        return False


# --------------------------------------------------
def generate_group_string(ions, lipids=None):
    """Create compact GROMACS trjconv group string"""

    group_str = "_".join(ions)
    if lipids:
        group_str += "_" + "_".join(lipids)
    return group_str


# --------------------------------------------------
def is_pdb(path):
    """True for a file named as a PDB (.pdb or .ent, any case)."""

    return bool(path) and path.lower().endswith((".pdb", ".ent"))


def pdb_coordinates(path):
    """The coordinates and box of a PDB file, read by column and nothing else.

    Returns (coordinates, box): an N x 3 list of floats in file order from
    the first model, and the CRYST1 cell as [a, b, c, alpha, beta, gamma]
    (None without a CRYST1 line).

    Only columns 31-54 of ATOM/HETATM lines and the CRYST1 line are read.
    Atom serials, names, residue names and numbers and chain IDs are not, so
    serials past 99,999, residue numbers that wrap at 9,999, a missing chain
    ID or a 5-letter residue name do not matter (mdrepo-rs#141 decision 2:
    from a submitted PDB we take only coordinates; the rest comes from the
    topology). ParmEd's PDB reader keys atoms on the raw residue number and
    refuses a wrapped file with "Coordinate mismatch in model 1"
    (simulation-processing#73).

    Raises ValueError naming the file and line when a coordinate is not a
    number in its columns (`********`, a shifted column) or there are no
    atoms.
    """

    coords, box = [], None
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            record = line[:6]
            if record in ("ATOM  ", "HETATM"):
                try:
                    coords.append(
                        [
                            float(line[30:38]),
                            float(line[38:46]),
                            float(line[46:54]),
                        ]
                    )
                except ValueError:
                    raise ValueError(
                        f"{os.path.basename(path)} line {lineno}: "
                        f"coordinates not numbers in columns 31-54: {line[30:54]!r}"
                    ) from None
            elif record == "CRYST1" and box is None and not coords:
                try:
                    box = [
                        float(line[6:15]),
                        float(line[15:24]),
                        float(line[24:33]),
                        float(line[33:40]),
                        float(line[40:47]),
                        float(line[47:54]),
                    ]
                except ValueError:
                    box = None
            elif record == "ENDMDL" and coords:
                break
    if not coords:
        raise ValueError(f"{os.path.basename(path)}: no ATOM or HETATM lines")
    return coords, box


def read_coordinates(path):
    """(coordinates, box) of a coordinate file: a PDB by column
    (pdb_coordinates), anything else (mmCIF, crd, rst7) through ParmEd.

    The coordinates are one (atoms, 3) array. ParmEd gives a structure
    (mmCIF, gro) as (atoms, 3) but a coordinate file (CHARMM .crd/.cor,
    AMBER .rst7/.ncrst) as (frames, atoms, 3), one frame; taken whole, its
    length was the frame count, 1, never the atom count, so the NAMD path
    set no coordinates and wrote no full.gro (MDR00022148, a .psf + .cor,
    since a58c03d)."""

    if is_pdb(path):
        return pdb_coordinates(path)
    f = pmd.load_file(path)
    xyz = getattr(f, "coordinates", None)
    if xyz is None:
        raise ValueError(f"{os.path.basename(path)} has no coordinates")
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim == 3:
        if xyz.shape[0] < 1:
            raise ValueError(f"{os.path.basename(path)} has no frames")
        xyz = xyz[0]
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(
            f"{os.path.basename(path)}: coordinates of shape {xyz.shape}"
        )
    return xyz, getattr(f, "box", None)


# --------------------------------------------------
def write_atom_tables(structure, outdir, has_lipid):
    """Write full.atoms.tsv and minimal.atoms.tsv (and minimal_lipid.atoms.tsv
    with lipids) from the topology, for each .xtc that exists, and compare
    each with its .pdb (mdrepo-rs#141 part 2). Nothing reads the tables yet,
    so a failure or a difference is a warning, never a failed run."""
    variants = {}
    for prefix, strip in (
        ("full", None),
        ("minimal", set(KNOWN_WATER + KNOWN_IONS + KNOWN_LIPIDS)),
        ("minimal_lipid", set(KNOWN_WATER + KNOWN_IONS)),
    ):
        if prefix == "minimal_lipid" and not has_lipid:
            continue
        if os.path.isfile(os.path.join(outdir, f"{prefix}.xtc")):
            variants[prefix] = strip
    if structure is None or not variants:
        return
    try:
        found = atom_table.write_tables(structure, outdir, variants)
    except Exception as e:
        warn(f"Could not write the atom tables: {e}")
        return
    report_atom_tables(found)


def report_atom_tables(found):
    for prefix, diffs in found.items():
        if diffs:
            warn(
                f"{prefix}.atoms.tsv and {prefix}.pdb differ: "
                + "; ".join(diffs)
            )
        else:
            verbose(f"Wrote {prefix}.atoms.tsv")


def last_ndx_group(path, choose=None):
    """The atom numbers of the last group of the index file at `path` (the
    one make_ndx just added, as the bash takes it), or of the last group
    whose name `choose` accepts. None when there is no such group."""
    groups = atom_table.read_ndx(path)
    if choose is not None:
        groups = [g for g in groups if choose(g[0])]
    return groups[-1][1] if groups else None


def gromacs_atom_variants(outdir, top_atoms, lipid_present):
    """Which atoms each GROMACS output holds, as write_tables wants them,
    taken from the index files the bash script used, so the tables hold
    exactly the atoms gmx wrote. Raises ValueError when they cannot be
    known."""
    xtc_atoms = xtc_atom_count(os.path.join(outdir, "full.xtc"))
    prestripped = xtc_atoms < top_atoms
    if xtc_atoms > top_atoms:
        raise ValueError(
            f"full.xtc has {xtc_atoms} atoms, the .tpr {top_atoms}"
        )
    variants = {"full": None}
    if prestripped:
        # write_gromacs_bash: full.xtc is the last group of
        # index_prestripped.ndx, numbered over the .tpr
        full = last_ndx_group(os.path.join(outdir, "index_prestripped.ndx"))
        if full is None or len(full) != xtc_atoms:
            raise ValueError(
                f"full.xtc has {xtc_atoms} atoms, its index group "
                f"{0 if full is None else len(full)}"
            )
        variants["full"] = full
    # write_minimal_commands: the last group of index_minimal.ndx, numbered
    # over $STRUCT_REF, which holds full.xtc's atoms
    ndx = os.path.join(outdir, "index_minimal.ndx")
    if os.path.isfile(os.path.join(outdir, "minimal.xtc")) and os.path.isfile(
        ndx
    ):
        minimal = last_ndx_group(ndx)
        if minimal is not None:
            variants["minimal"] = minimal
    # LIPID_GROUP in write_gromacs_bash: the last group of index.ndx whose
    # name has a "!" and no "Water". index.ndx is numbered over the .tpr,
    # so it only describes full.xtc's atoms when nothing was stripped.
    ndx = os.path.join(outdir, "index.ndx")
    if (
        lipid_present
        and not prestripped
        and os.path.isfile(os.path.join(outdir, "minimal_lipid.xtc"))
        and os.path.isfile(ndx)
    ):
        lipid = last_ndx_group(
            ndx, lambda name: "Water" not in name and "!" in name
        )
        if lipid is not None:
            variants["minimal_lipid"] = lipid
    return variants


def write_gromacs_atom_tables(tpr_file, outdir, lipid_present):
    """The GROMACS counterpart of write_atom_tables: the topology is the
    .tpr, read with MDAnalysis (ParmEd cannot read one). Without a .tpr the
    only topology is the submitted structure itself, so no table."""
    if not os.path.isfile(os.path.join(outdir, "full.xtc")):
        return
    if not tpr_file or not os.path.isfile(tpr_file):
        verbose("No .tpr, so no atom tables")
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u, residues = atom_table.read_tpr(tpr_file)
        variants = gromacs_atom_variants(outdir, len(u.atoms), lipid_present)
        found = atom_table.write_tables(
            atom_table.from_universe(u, residues), outdir, variants
        )
    except Exception as e:
        warn(f"Could not write the atom tables: {e}")
        return
    report_atom_tables(found)


# --------------------------------------------------
def process_amber_trajectory(
    topology_file, coordinate_file, trajectory_file, outdir
):
    """Process Amber trajectory files to generate full and minimal variants"""

    if trajectory_file:
        frames_file = trajectory_file
    elif coordinate_file:
        frames_file = coordinate_file
    else:
        warn("No trajectory or coordinates loaded; exiting.")
        return

    # Frame 0 also goes to conf.pdb, as pt.write_traj(frame_indices=[0]) did.
    conf_pdb = os.path.join(outdir, "conf.pdb")
    first_frame = read_first_frame(
        topology_file, frames_file, outdir, conf_pdb=conf_pdb
    )
    # Hoisted out of the full-trajectory branch below: the stripped
    # trajectories need the same answer, and re-deriving it there would let
    # the two paths disagree about whether there is a cell to image in.
    box_present = has_box(first_frame)
    fit_mask = backbone_fit_mask(first_frame.atom_names)
    if fit_mask == "@*":
        verbose(
            "No backbone atoms (CA/C/N) found; using all atoms for RMS fit and principal rotation."
        )

    # Extract a PDB from trajectory that matches topology atom count (for parmed)
    # We trust the toplogy file instead of the uploaded pdb file because in amber MD simulation
    # the prmtop is built with LEaP/tleap which adds terminal atoms and ions.
    traj_pdb = os.path.join(outdir, "traj_frame0.pdb")
    cppin_frame0 = os.path.join(outdir, "cpptraj_frame0.in")
    with open(cppin_frame0, "w") as f:
        f.write(f"parm {topology_file}\n")
        f.write(f"trajin {trajectory_file} 1 1\n")
        f.write(f"trajout {traj_pdb} pdb include_ep\n")
        f.write("run\n")
    # This output used to go to /dev/null. It is the only place the source
    # trajectory is read before conversion rewrites its timing, so it is the
    # one chance to see whether it carries a time axis at all.
    _, frame0_out = run_cpptraj(
        cppin_frame0, "frame0 extraction", fatal=False
    )
    report_time_axis(trajectory_has_time_axis(frame0_out))

    # Recovered from the source header, not from cpptraj's report, because
    # cpptraj does not expose DCD timing at all. Everything below stamps this
    # onto the converted output so it carries a real time axis.
    sampling_ps = source_sampling_ps(trajectory_file)
    report_source_sampling(sampling_ps)
    if sampling_ps is not None:
        verbose(f"Recovered {sampling_ps} ps/frame from the source header")

    # Load structure with parmed for .gro file generation
    structure = None
    try:
        # Use the trajectory-extracted PDB which matches the topology
        xyz_source = (
            traj_pdb
            if os.path.isfile(traj_pdb)
            else coordinate_file if coordinate_file else None
        )
        if xyz_source and not is_pdb(xyz_source):
            # rst7/inpcrd/mmCIF: ParmEd as before (it also takes velocities)
            structure = pmd.load_file(topology_file, xyz=xyz_source)
        else:
            structure = pmd.load_file(topology_file)
        if xyz_source and is_pdb(xyz_source):
            # A PDB gives coordinates and box only (simulation-processing#73):
            # the prmtop owns every name and number
            xyz, box = pdb_coordinates(xyz_source)
            if len(xyz) != len(structure.atoms):
                raise ValueError(
                    f"{os.path.basename(xyz_source)} has {len(xyz)} atoms, "
                    f"the topology {len(structure.atoms)}"
                )
            structure.coordinates = xyz
            if box is not None:
                structure.box = box
        verbose("Loaded structure with parmed for .gro generation.")
    except (ValueError, Exception) as e:
        structure = None
        warn(f"Could not load structure with parmed: {e}")
        warn("Continuing without .gro file generation...")

    base_cppin = os.path.join(outdir, "cpptraj")
    full_xtc = os.path.join(outdir, "full.xtc")
    # full_cif = os.path.join(outdir, "full.cif")
    full_pdb = os.path.join(outdir, "full.pdb")
    full_gro = os.path.join(outdir, "full.gro")

    # if not all(map(file_exists, [full_xtc, full_cif, full_pdb])):
    if not all(map(file_exists, [full_xtc, full_pdb])):
        verbose("Generating full trajectory...")
        cppin_full = base_cppin + "_full.in"
        with open(cppin_full, "w") as f:
            f.write(f"parm {topology_file}\n")
            f.write(f"trajin {trajectory_file}\n")
            if box_present:
                verbose("Box detected. Using autoimage...")
            else:
                verbose("No box detected. Writing a zero box...")
            f.write(box_action(box_present))
            # RMS fit to first frame using backbone atoms (or all atoms for CG)
            f.write(f"rms first {fit_mask}\n")
            f.write(time_action(sampling_ps))
            f.write(f"trajout {full_xtc} xtc\n")
            # f.write(f"trajout {full_cif} cif onlyframes 1\n")
            f.write(f"trajout {full_pdb} pdb include_ep onlyframes 1\n")
            f.write("run\n")
        run_cpptraj(cppin_full, "full")
    else:
        verbose("Full trajectory files already exist, skipping...")

    # Generate full.gro from structure
    if structure is not None and not file_exists(full_gro):
        try:
            save_gro(structure, full_gro)
            verbose("Generated full.gro")
        except Exception as e:
            warn(f"Could not generate full.gro: {e}")

    # Minimal trajectory (strip water, ions, lipids)
    minimal_xtc = os.path.join(outdir, "minimal.xtc")
    minimal_pdb = os.path.join(outdir, "minimal.pdb")
    minimal_gro = os.path.join(outdir, "minimal.gro")
    strip_mask_minimal = ":" + ",".join(
        KNOWN_WATER + KNOWN_IONS + KNOWN_LIPIDS
    )

    if not all(map(file_exists, [minimal_xtc, minimal_pdb])):
        verbose(
            "Generating minimal trajectory (strip water, ions, lipids)..."
        )
        process_stripped_trajectory(
            topology_file,
            trajectory_file,
            outdir,
            strip_mask_minimal,
            "minimal",
            fit_mask=fit_mask,
            sampling_ps=sampling_ps,
            box_present=box_present,
        )

    # Generate minimal.gro from structure
    if structure is not None and not file_exists(minimal_gro):
        try:
            # Strip water, ions, and lipids from structure using efficient selection
            strip_residues = set(KNOWN_WATER + KNOWN_IONS + KNOWN_LIPIDS)
            # Select atoms to keep (not in strip list)
            minimal_struct = structure[keep_mask(structure, strip_residues)]
            save_gro(minimal_struct, minimal_gro)
            verbose("Generated minimal.gro")
        except Exception as e:
            warn(f"Could not generate minimal.gro: {e}")

    # Minimal lipid trajectory (strip water and ions only, keep lipids)
    has_lipid = bool(first_frame.residue_names & set(KNOWN_LIPIDS))
    strip_mask_minlip = ":" + ",".join(KNOWN_WATER + KNOWN_IONS)

    if has_lipid:
        minlip_xtc = os.path.join(outdir, "minimal_lipid.xtc")
        minlip_pdb = os.path.join(outdir, "minimal_lipid.pdb")
        minlip_gro = os.path.join(outdir, "minimal_lipid.gro")
        if not all(map(file_exists, [minlip_xtc, minlip_pdb])):
            verbose("Lipids detected. Generating minimal_lipid trajectory...")
            process_stripped_trajectory(
                topology_file,
                trajectory_file,
                outdir,
                strip_mask_minlip,
                "minimal_lipid",
                fit_mask=fit_mask,
                sampling_ps=sampling_ps,
                box_present=box_present,
            )

        # Generate minimal_lipid.gro from structure
        if structure is not None and not file_exists(minlip_gro):
            try:
                # Strip water and ions only (keep lipids) using efficient selection
                strip_residues = set(KNOWN_WATER + KNOWN_IONS)
                # Select atoms to keep (not in strip list)
                minlip_struct = structure[
                    keep_mask(structure, strip_residues)
                ]
                save_gro(minlip_struct, minlip_gro)
                verbose("Generated minimal_lipid.gro")
            except Exception as e:
                warn(f"Could not generate minimal_lipid.gro: {e}")
    else:
        verbose("No lipids detected; skipping minimal_lipid trajectory.")

    write_atom_tables(structure, outdir, has_lipid)


# --------------------------------------------------
def process_namd_trajectory(
    topology_file,
    coordinate_file,
    trajectory_file,
    outdir,
    coordinate_name=None,
):
    """Process NAMD trajectory files (PSF topology) to generate full and minimal variants

    `coordinate_name` is the submitted file's name for an error message, when
    `coordinate_file` is a converted copy of it (prepare_coordinates).

    Exits when the submitted coordinates do not have the topology's atom
    count (#105). That was a warning, and the only sign of it was the
    full.gro and minimal.gro that were then not written."""

    # For NAMD, we use cpptraj directly since pytraj may have issues with PSF
    # cpptraj can handle PSF files natively

    if not trajectory_file and not coordinate_file:
        warn("No trajectory or coordinates provided; exiting.")
        return

    # Determine input for trajectory processing
    traj_input = trajectory_file if trajectory_file else coordinate_file

    # Try to load trajectory to check for box and lipids
    # Use cpptraj to get topology info
    base_cppin = os.path.join(outdir, "cpptraj")

    # First, extract frame 0 to a temporary PDB to analyze the system
    traj_pdb = os.path.join(outdir, "traj_frame0.pdb")
    cppin_frame0 = os.path.join(outdir, "cpptraj_frame0.in")
    with open(cppin_frame0, "w") as f:
        f.write(f"parm {topology_file}\n")
        if trajectory_file:
            f.write(f"trajin {trajectory_file} 1 1\n")
        else:
            f.write(f"trajin {coordinate_file} 1 1\n")
        f.write(f"trajout {traj_pdb} pdb include_ep\n")
        f.write("run\n")
    _, frame0_out = run_cpptraj(cppin_frame0, "frame extraction", fatal=False)
    report_time_axis(trajectory_has_time_axis(frame0_out))

    # Recovered from the source header, not from cpptraj's report, because
    # cpptraj does not expose DCD timing at all. Everything below stamps this
    # onto the converted output so it carries a real time axis.
    sampling_ps = source_sampling_ps(trajectory_file)
    report_source_sampling(sampling_ps)
    if sampling_ps is not None:
        verbose(f"Recovered {sampling_ps} ps/frame from the source header")
    fix_pdb_element_symbols(traj_pdb)

    # Read the first frame to check box and lipids: from the trajectory
    # first (it has the box), then the extracted frame, then the coordinates.
    box_info = None
    try:
        if trajectory_file and os.path.isfile(trajectory_file):
            frames_file = trajectory_file
        elif os.path.isfile(traj_pdb):
            frames_file = traj_pdb
        elif coordinate_file:
            frames_file = coordinate_file
        else:
            # pytraj's version fell through to a NameError here and took the
            # except below; same outcome, said plainly.
            raise ValueError("no trajectory, extracted frame or coordinates")
        first_frame = read_first_frame(topology_file, frames_file, outdir)
        box_present = has_box(first_frame)
        if box_present:
            box_info = list(first_frame.box)  # [a, b, c, alpha, beta, gamma]
        has_lipid = bool(first_frame.residue_names & set(KNOWN_LIPIDS))
        fit_mask = backbone_fit_mask(first_frame.atom_names)
        if fit_mask == "@*":
            verbose(
                "No backbone atoms (CA/C/N) found; using all atoms for RMS fit and principal rotation."
            )
    except Exception as e:
        warn(f"Could not read the first frame with cpptraj: {e}")
        warn("Proceeding without box/lipid detection...")
        box_present = False
        has_lipid = False
        fit_mask = backbone_fit_mask({"CA", "C", "N"})

    # Write conf files
    conf_pdb = os.path.join(outdir, "conf.pdb")
    cppin_conf = os.path.join(outdir, "cpptraj_conf.in")
    with open(cppin_conf, "w") as f:
        f.write(f"parm {topology_file}\n")
        if trajectory_file:
            f.write(f"trajin {trajectory_file} 1 1\n")
        else:
            f.write(f"trajin {coordinate_file}\n")
        f.write(f"trajout {conf_pdb} pdb include_ep onlyframes 1\n")
        f.write("run\n")
    run_cpptraj(cppin_conf, "conf extraction", fatal=False)
    fix_pdb_element_symbols(conf_pdb)

    # Load full structure with parmed for .gro generation
    # For PSF files, we need to load topology and coordinates separately
    # Prefer original coordinate file over cpptraj-generated PDB (better formatting)
    full_structure = None
    try:
        full_structure = pmd.load_file(topology_file)
        # Prefer original coordinate file (has proper PDB formatting)
        coord_source = (
            coordinate_file
            if (coordinate_file and os.path.isfile(coordinate_file))
            else traj_pdb
        )
        if coord_source and os.path.isfile(coord_source):
            # Coordinates and box only: the psf owns every name and number
            xyz, coord_box = read_coordinates(coord_source)
            coord_natoms = len(xyz)
            if coord_natoms == len(full_structure.atoms):
                full_structure.coordinates = xyz
                # Copy box information from coordinate file if available
                if coord_box is not None:
                    full_structure.box = coord_box
                # If no box in coord file but we have box from trajectory, use that
                elif box_info is not None:
                    full_structure.box = box_info
            elif coord_source == coordinate_file:
                # SystemExit, so the `except` below does not catch it; before
                # the full trajectory is converted, which can take hours
                sys.exit(
                    f"{coordinate_name or os.path.basename(coordinate_file)} "
                    f"has {coord_natoms} atoms, but the topology "
                    f"{os.path.basename(topology_file)} has "
                    f"{len(full_structure.atoms)}: they must describe the "
                    "same atoms"
                )
            else:
                warn(
                    f"{os.path.basename(coord_source)} has {coord_natoms} "
                    "atoms, but the topology "
                    f"{os.path.basename(topology_file)} has "
                    f"{len(full_structure.atoms)}"
                )
        # Set box from trajectory if structure still has no box
        if (
            full_structure.box is None
            or all(v == 0 for v in full_structure.box[:3])
        ) and box_info is not None:
            full_structure.box = box_info
    except (ValueError, Exception) as e:
        warn(f"Could not load structure with parmed: {e}")
        full_structure = None

    # Generate full trajectory
    full_xtc = os.path.join(outdir, "full.xtc")
    full_pdb = os.path.join(outdir, "full.pdb")
    full_gro = os.path.join(outdir, "full.gro")

    if trajectory_file and not all(map(file_exists, [full_xtc, full_pdb])):
        verbose("Generating full trajectory...")
        cppin_full = base_cppin + "_full.in"
        with open(cppin_full, "w") as f:
            f.write(f"parm {topology_file}\n")
            f.write(f"trajin {trajectory_file}\n")
            if box_present:
                verbose("Box detected. Using autoimage...")
            else:
                verbose("No box detected. Writing a zero box...")
            f.write(box_action(box_present))
            # RMS fit to first frame using backbone atoms (or all atoms for CG)
            f.write(f"rms first {fit_mask}\n")
            f.write(time_action(sampling_ps))
            f.write(f"trajout {full_xtc} xtc\n")
            f.write(f"trajout {full_pdb} pdb include_ep onlyframes 1\n")
            f.write("run\n")
        run_cpptraj(cppin_full, "full")
        fix_pdb_element_symbols(full_pdb)
    elif not trajectory_file:
        verbose(
            "No trajectory file provided, skipping full trajectory generation..."
        )
    else:
        verbose("Full trajectory files already exist, skipping...")

    # Generate full.gro
    if full_structure is not None and not file_exists(full_gro):
        try:
            save_gro(full_structure, full_gro)
            verbose("Generated full.gro")
        except Exception as e:
            warn(f"Could not generate full.gro: {e}")

    # Minimal trajectory (strip water, ions, lipids)
    minimal_xtc = os.path.join(outdir, "minimal.xtc")
    minimal_pdb = os.path.join(outdir, "minimal.pdb")
    minimal_gro = os.path.join(outdir, "minimal.gro")
    strip_mask_minimal = ":" + ",".join(
        KNOWN_WATER + KNOWN_IONS + KNOWN_LIPIDS
    )

    if trajectory_file and not all(
        map(file_exists, [minimal_xtc, minimal_pdb])
    ):
        verbose(
            "Generating minimal trajectory (strip water, ions, lipids)..."
        )
        process_stripped_trajectory(
            topology_file,
            trajectory_file,
            outdir,
            strip_mask_minimal,
            "minimal",
            fit_mask=fit_mask,
            sampling_ps=sampling_ps,
            box_present=box_present,
        )
    elif not trajectory_file:
        verbose(
            "No trajectory file provided, skipping minimal trajectory generation..."
        )

    # Generate minimal.gro
    if full_structure is not None and not file_exists(minimal_gro):
        try:
            # Strip water, ions, and lipids from structure using efficient selection
            strip_residues = set(KNOWN_WATER + KNOWN_IONS + KNOWN_LIPIDS)
            # Select atoms to keep (not in strip list)
            minimal_struct = full_structure[
                keep_mask(full_structure, strip_residues)
            ]
            save_gro(minimal_struct, minimal_gro)
            verbose("Generated minimal.gro")
        except Exception as e:
            warn(f"Could not generate minimal.gro: {e}")

    # Minimal lipid trajectory (strip water and ions only, keep lipids)
    minlip_gro = os.path.join(outdir, "minimal_lipid.gro")
    strip_mask_minlip = ":" + ",".join(KNOWN_WATER + KNOWN_IONS)

    if has_lipid and trajectory_file:
        minlip_xtc = os.path.join(outdir, "minimal_lipid.xtc")
        minlip_pdb = os.path.join(outdir, "minimal_lipid.pdb")
        if not all(map(file_exists, [minlip_xtc, minlip_pdb])):
            verbose("Lipids detected. Generating minimal_lipid trajectory...")
            process_stripped_trajectory(
                topology_file,
                trajectory_file,
                outdir,
                strip_mask_minlip,
                "minimal_lipid",
                fit_mask=fit_mask,
                sampling_ps=sampling_ps,
                box_present=box_present,
            )

        # Generate minimal_lipid.gro
        if full_structure is not None and not file_exists(minlip_gro):
            try:
                # Strip water and ions only (keep lipids) using efficient selection
                strip_residues = set(KNOWN_WATER + KNOWN_IONS)
                # Select atoms to keep (not in strip list)
                minlip_struct = full_structure[
                    keep_mask(full_structure, strip_residues)
                ]
                save_gro(minlip_struct, minlip_gro)
                verbose("Generated minimal_lipid.gro")
            except Exception as e:
                warn(f"Could not generate minimal_lipid.gro: {e}")
    elif has_lipid:
        verbose(
            "Lipids detected but no trajectory file provided; skipping minimal_lipid."
        )
    else:
        verbose("No lipids detected; skipping minimal_lipid trajectory.")

    if trajectory_file:
        write_atom_tables(full_structure, outdir, has_lipid)


# --------------------------------------------------
def pdb_atoms(path):
    """The ATOM/HETATM records of the first MODEL of `path`, in order, as
    (line index, atom name, residue name, residue number, insertion code)
    with the names trimmed and upper-cased."""
    atoms = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            atoms.append(
                (
                    i,
                    line[12:16].strip().upper(),
                    line[17:21].strip().upper(),
                    line[22:26].strip(),
                    line[26:27],
                )
            )
    return atoms


def _same_residue_name(a, b):
    """Whether two writers' residue names are one residue's. GROMACS reads a
    4-character name cpptraj wrote in columns 17-20 from columns 18-21, so
    POPC comes back as OPC; a name that is a suffix of the other is the
    same residue."""
    return a == b or (a and b and (a.endswith(b) or b.endswith(a)))


def _same_atom(a, b, number=True):
    """Whether two atom records (from `pdb_atoms`) are the same atom: the
    same atom name and residue names that agree as `_same_residue_name`
    does, and with `number` the same residue number and insertion code.
    Not the number when the two files were numbered by different writers:
    GROMACS renumbers water, ions and every other single-residue molecule
    after the last chain residue (wrapping at 10000), so the submitter's
    ion 999 is GROMACS's 13."""
    return (
        a[1] == b[1]
        and (not number or (a[3] == b[3] and a[4] == b[4]))
        and _same_residue_name(a[2], b[2])
    )


def _with_columns(line, chain_id=None, element=None):
    """`line` with its chain ID (column 22) and element (columns 77-78)
    replaced where given. A line shorter than 78 columns is padded."""
    line = line.rstrip("\n")
    if chain_id is not None:
        line = line[:21] + chain_id + line[22:]
    if element is not None:
        line = line.ljust(78)
        line = line[:76] + element.rjust(2) + line[78:]
    return line + "\n"


def copy_pdb_columns(source_pdb, target_pdb, chain_id=True, element=True):
    """Rewrite `target_pdb`, a subset of `source_pdb`'s atoms in the same
    order (minimal.pdb from full.pdb), with the source's chain IDs and
    element symbols.

    The target's atoms are matched to the source's in order, each to the
    next source atom that is the same atom (`_same_atom`). A target atom
    that cannot be matched leaves the file untouched; returns whether the
    columns were copied.

    Elements are copied because `gmx editconf`, which rotates minimal.pdb
    to its principal axes, re-derives every element from the atom name:
    CL1 becomes C, BR1 becomes B, SE1 S and FE1 F, and mol_id then inferred
    a ligand's chlorine as a methyl (review F1; 52 of 206 corpus minimal.pdb
    files with CL* ligand atoms carried C). full.pdb is written by trjconv
    from the TPR's atomic numbers and is right; on the no-TPR path it is
    cpptraj's, from the coordinate PDB's own element column, which can be
    wrong too (DDD's Pro_lig.pdb writes CL1 as C), so `label_gromacs_pdbs`
    corrects full.pdb's halogens (`fix_halogen_elements`) before this runs.
    """

    if not (os.path.isfile(source_pdb) and os.path.isfile(target_pdb)):
        return False
    src = pdb_atoms(source_pdb)
    tgt = pdb_atoms(target_pdb)
    with open(source_pdb) as fh:
        src_lines = fh.read().splitlines()

    matched = []
    j = 0
    for atom in tgt:
        while j < len(src) and not _same_atom(src[j], atom):
            j += 1
        if j == len(src):
            warn(
                f"{os.path.basename(target_pdb)}: atom {atom[1]} {atom[2]} "
                f"{atom[3]} not found in order in {os.path.basename(source_pdb)}; "
                "its chain IDs and elements are left as written"
            )
            return False
        matched.append(src_lines[src[j][0]])
        j += 1

    changed = 0
    out = []
    with open(target_pdb) as fh:
        lines = fh.read().splitlines(keepends=True)
    by_line = {t[0]: k for k, t in enumerate(tgt)}
    for i, line in enumerate(lines):
        k = by_line.get(i)
        if k is None:
            out.append(line)
            continue
        src_line = matched[k]
        new_chain = src_line[21:22] if chain_id else None
        new_element = src_line[76:78].strip() if element else None
        if new_element == "":
            new_element = None
        new_line = _with_columns(
            line, chain_id=new_chain, element=new_element
        )
        if new_line != line:
            changed += 1
        out.append(new_line)
    with open(target_pdb, "w") as fh:
        fh.writelines(out)
    verbose(
        f"{os.path.basename(target_pdb)}: chain IDs and elements from "
        f"{os.path.basename(source_pdb)}, {changed} of {len(tgt)} atoms changed"
    )
    return True


HALOGEN_ELEMENTS = {"CL": ("C", "Cl"), "BR": ("B", "Br")}


def fix_halogen_elements(pdb_path):
    """Rewrite `pdb_path` with Cl/Br in the element column of each atom
    named CL*/BR* that the column calls C/B and that is bonded as a halogen
    is: to no hydrogen and at most one heavy atom of its own residue
    (distances under 1.3 and 2.3 Å). Returns the number of atoms changed.

    On the no-TPR GROMACS path full.pdb takes its elements from the
    submitter's coordinate PDB, and the DDD (DD-03B) Pro_lig.pdb writes
    chlorine as C and bromine as B in the raw tarballs ("CL1 LIG ... C"),
    so 2,257 public DDD sims carried them into full.pdb and minimal.pdb
    (2026-10-29 scan). The name alone is not enough: the same corpus has a
    CF3 carbon named CL1 (MDR00092758, four heavy neighbours), and sulfurs
    named SE1/SE2 (MDR00090909), which is why selenium is not touched.
    The submitter's own file is left as uploaded; only our output changes.
    """

    if not os.path.isfile(pdb_path):
        return 0
    with open(pdb_path) as fh:
        lines = fh.read().splitlines(keepends=True)

    residues = {}
    for i, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
            continue
        try:
            xyz = tuple(float(line[k : k + 8]) for k in (30, 38, 46))
        except ValueError:
            continue
        key = (line[17:21], line[21], line[22:27])
        residues.setdefault(key, []).append(
            (i, line[12:16].strip().upper(), line[76:78].strip().upper(), xyz)
        )

    changed = 0
    for atoms in residues.values():
        for i, name, element, xyz in atoms:
            wrong_right = HALOGEN_ELEMENTS.get(name[:2])
            if not wrong_right or element != wrong_right[0]:
                continue
            hydrogens = heavy = 0
            for j, _, other, oxyz in atoms:
                if j == i:
                    continue
                d = sum((a - b) ** 2 for a, b in zip(xyz, oxyz)) ** 0.5
                if other == "H" and d < 1.3:
                    hydrogens += 1
                elif other != "H" and d < 2.3:
                    heavy += 1
            if hydrogens == 0 and heavy <= 1:
                lines[i] = _with_columns(lines[i], element=wrong_right[1])
                changed += 1

    if changed:
        with open(pdb_path, "w") as fh:
            fh.writelines(lines)
        verbose(
            f"{os.path.basename(pdb_path)}: {changed} CL*/BR* atoms written as "
            "C/B set to Cl/Br"
        )
    return changed


def label_gromacs_pdbs(outdir, lipid_present):
    """Elements and chain IDs for the minimal PDBs the GROMACS script wrote:
    minimal.pdb (and minimal_lipid.pdb) take full.pdb's (`copy_pdb_columns`),
    so the pair reads back as the same chains.

    full.pdb keeps the chain IDs trjconv wrote from the TPR. Which chain IDs
    a published file carries is decided in one place for every path
    (GROMACS, Amber, NAMD/CHARMM): mdr-process `assign_chain_ids` (MDR-106,
    mdrepo-rs#61), after this script. The submitter's IDs used to be copied
    onto full.pdb here (`transfer_chain_ids`, GROMACS only); that rule now
    keeps a file's IDs only when each chain has its own letter, and letters
    every chain A, B, ... otherwise.

    Halogens full.pdb took from a wrong element column are corrected first
    (`fix_halogen_elements`), so minimal.pdb inherits the right ones.
    """

    full_pdb = os.path.join(outdir, "full.pdb")
    fix_halogen_elements(full_pdb)
    for name in ["minimal.pdb"] + (
        ["minimal_lipid.pdb"] if lipid_present else []
    ):
        copy_pdb_columns(full_pdb, os.path.join(outdir, name))


# --------------------------------------------------
def write_fit_commands(f, prefix):
    """The bash that fits $OUTDIR/<prefix>_temp.xtc onto the rotated
    $OUTDIR/<prefix>.g96 and writes $OUTDIR/<prefix>.xtc.

    The reference is a .g96, not the PDB (mdrepo-rs#141): it holds every
    atom, name and coordinate the PDB may not fit. GROMACS
    guesses masses from atom names for any structure file, so the fit is the
    one it did on the PDB.

    GROMACS fits first, weighting by mass. It reads masses for a PDB from its
    own atom-name database, so any atom it does not know stops it: Martini
    beads (GL1, BB) and the dummy atoms of an alchemical topology (DU in a
    CYZ residue) both end in "Masses were requested, but for some atom(s)
    masses could not be found" (#32). The masses are in the input .tpr, but a
    .tpr carries its own coordinates, so fitting onto one would lose the
    principal-axis orientation the reference was rotated to.

    So on that error only, fit_xtc.py does the same fit onto the same rotated
    reference, weighting every atom equally and leaving boxes and times as
    GROMACS does. Any other GROMACS failure still stops the script. Expects
    GMX and OUTDIR set."""

    ref = f"$OUTDIR/{prefix}.g96"
    temp = f"$OUTDIR/{prefix}_temp.xtc"
    out = f"$OUTDIR/{prefix}.xtc"
    log = f"$OUTDIR/{prefix}_fit.log"
    fitter = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "fit_xtc.py"
    )
    f.write("set +e\n")
    f.write(
        f"$GMX trjconv -s {ref} -f {temp} -o {out} -fit rot+trans "
        f"> {log} 2>&1 <<EOF\n0\n0\nEOF\n"
    )
    f.write("FIT_RC=$?\n")
    f.write("set -e\n")
    f.write(f"cat {log}\n")
    f.write('if [[ "$FIT_RC" -ne 0 ]]; then\n')
    f.write(f"  if ! grep -q 'Masses were requested' {log}; then\n")
    f.write('    exit "$FIT_RC"\n')
    f.write("  fi\n")
    f.write(
        "  echo '[!] GROMACS has no mass for some atoms; "
        f"fitting {prefix}.xtc unweighted'\n"
    )
    f.write(f"  rm -f {out}\n")
    f.write(f'  "{sys.executable}" "{fitter}" {ref} {temp} {out}\n')
    f.write("fi\n")
    f.write(f"rm -f {log}\n\n")


# --------------------------------------------------
def write_rotated_reference_commands(f, prefix, index, group, princ):
    """The bash that writes $OUTDIR/<prefix>.g96, the fit reference, and
    $OUTDIR/<prefix>.pdb from it: frame 1 of $OUTDIR/full.xtc, the index
    group <group> of <index>, rotated to its principal axes and then 90°
    about Z (longest axis vertical).

    The frame comes from full.xtc, not full.pdb (mdrepo-rs#141): no step
    reads a PDB, so a system the PDB cannot hold (over 99,999 atoms,
    coordinates past its columns, names past 4 characters) still gets a
    minimal trajectory. It is written as a .gro (names kept; full.xtc holds
    no more than its 0.001 nm) and rotated into .g96 files, which keep
    GROMACS's own single-precision result of the rotation (a .gro would
    round it to 0.01 Å; the PDB rounded it to 0.001 Å, and overflows past
    9,999.999 Å or below -999.999 Å). A frame index file picks frame 1 by
    position, where `-dump 0` picks the frame nearest t = 0.

    The PDB is an output only, as it was written before: the same editconf
    on the same coordinates, so the same file. Expects GMX, OUTDIR and
    STRUCT_REF set."""

    f.write("printf '[ frames ]\\n1\\n' > $OUTDIR/first_frame.ndx\n")
    f.write(
        f"echo '[*] Writing {prefix}_temp.gro from frame 1 of full.xtc'\n"
    )
    f.write(
        f"$GMX trjconv -s $STRUCT_REF -f $OUTDIR/full.xtc -n {index} "
        f"-o $OUTDIR/{prefix}_temp.gro -fr $OUTDIR/first_frame.ndx <<EOF\n"
    )
    f.write(f"{group}\nEOF\n\n")
    f.write(f"echo '[*] Rotating {prefix} to principal components'\n")
    f.write(
        f"echo 1 | $GMX editconf -f $OUTDIR/{prefix}_temp.gro "
        f"-o $OUTDIR/{princ}.g96 -princ >/dev/null 2>&1\n"
    )
    f.write(
        f"$GMX editconf -f $OUTDIR/{princ}.g96 "
        f"-o $OUTDIR/{prefix}.g96 -rotate 0 0 90 >/dev/null 2>&1\n"
    )
    f.write(
        f"$GMX editconf -f $OUTDIR/{prefix}.g96 "
        f"-o $OUTDIR/{prefix}.pdb >/dev/null 2>&1\n\n"
    )


# --------------------------------------------------
def write_minimal_commands(f, outdir, lipid_present):
    """The bash that writes minimal.pdb, minimal.xtc and minimal.gro from
    $STRUCT_REF (names) and $OUTDIR/full.xtc: every atom but water, the
    stripped ions (and lipids), rotated to principal axes, the trajectory
    fitted on it. write_gromacs_bash and rebuild_minimal.py (MISATO's minimal
    files, which lost their MOL ligand 2025-10-14..2026-04-29: #30) both use
    it, so a rebuild matches what processing writes. Expects GMX, OUTDIR and
    STRUCT_REF set."""

    # Create index groups for minimal (protein-only)
    # First, check if "non-Water" group exists and get its number
    f.write("echo '[*] Detecting available groups'\n")
    f.write(
        "BASE_GROUP_NUM=$(echo q | $GMX make_ndx -f $STRUCT_REF -o /dev/null 2>&1 "
        "| grep -E '^[[:space:]]*[0-9]+' | grep 'non-Water' "
        "| head -1 | awk '{print $1}')\n"
    )
    f.write('if [[ -z "$BASE_GROUP_NUM" ]]; then\n')
    f.write("  BASE_GROUP_NUM=0  # Use System if non-Water not found\n")
    f.write("fi\n\n")

    if lipid_present:
        f.write(
            "echo '[*] Creating index groups for minimal (protein-only)'\n"
        )
        f.write(
            "$GMX make_ndx -f $STRUCT_REF -o $OUTDIR/index_minimal.ndx <<EOF\n"
        )
        f.write(
            f'$BASE_GROUP_NUM & !r {" ".join(KNOWN_IONS + KNOWN_LIPIDS)}\nq\nEOF\n\n'
        )
    else:
        f.write(
            "echo '[*] Creating index groups (protein-only, no lipids)'\n"
        )
        f.write(
            "$GMX make_ndx -f $STRUCT_REF -o $OUTDIR/index_minimal.ndx <<EOF\n"
        )
        f.write(f'$BASE_GROUP_NUM & !r {" ".join(KNOWN_IONS)}\nq\nEOF\n\n')

    # Extract protein-only trajectory (temp)
    # Get the last group number from the index file (the one we just created)
    f.write(
        "echo '[*] Extracting protein-only trajectory (minimal_temp.xtc)'\n"
    )
    f.write(
        "MINIMAL_GROUP_NUM=$(grep -c '\\[ .* \\]' $OUTDIR/index_minimal.ndx)\n"
    )
    f.write(
        "MINIMAL_GROUP_NUM=$((MINIMAL_GROUP_NUM - 1))  # Groups are 0-indexed\n"
    )
    f.write(
        "$GMX trjconv -s $STRUCT_REF -f $OUTDIR/full.xtc -n $OUTDIR/index_minimal.ndx "
        "-o $OUTDIR/minimal_temp.xtc <<EOF\n"
    )
    f.write("$MINIMAL_GROUP_NUM\nEOF\n\n")

    write_rotated_reference_commands(
        f,
        "minimal",
        "$OUTDIR/index_minimal.ndx",
        "$MINIMAL_GROUP_NUM",
        "min_princ",
    )

    # Superimpose minimal trajectory using rotated structure
    f.write("echo '[*] Writing superimposed minimal.xtc'\n")
    write_fit_commands(f, "minimal")

    if os.path.isfile(os.path.join(outdir, "full.tpr")):
        f.write("echo '[*] Writing minimal.tpr'\n")
        f.write(
            "$GMX convert-tpr -s $OUTDIR/full.tpr -o $OUTDIR/minimal.tpr "
            "-n $OUTDIR/index_minimal.ndx <<EOF\n$MINIMAL_GROUP_NUM\nEOF\n\n"
        )
        f.write(
            "$GMX trjconv -s $OUTDIR/minimal.tpr -f $OUTDIR/minimal.xtc "
            "-o $OUTDIR/minimal.gro -dump 0 <<EOF\n0\nEOF\n\n"
        )
    else:
        # Dump frame 0 from the *fitted* minimal trajectory using the fitted ref
        f.write("echo '[*] Writing minimal.gro'\n")
        f.write(
            "$GMX trjconv -s $OUTDIR/minimal.g96 -f $OUTDIR/minimal.xtc "
            "-o $OUTDIR/minimal.gro -dump 0 <<EOF\n0\nEOF\n\n"
        )


# --------------------------------------------------
def write_gromacs_bash(
    topfile, trajfile, tpr_file, coord_file, outdir, lipid_present, gmx_path
):
    """Generate GROMACS bash script including PDB outputs"""

    script_path = os.path.join(outdir, "process_gmx.sh")

    if tpr_file:
        topfile = tpr_file

    if not os.path.isdir(outdir):
        os.makedirs(outdir)

    # Create full.gro for consistency across all MD software formats
    full_gro = os.path.join(outdir, "full.gro")
    if coord_file and coord_file.endswith(".gro"):
        shutil.copy(coord_file, full_gro)
    elif topfile.endswith(".gro"):
        shutil.copy(topfile, full_gro)
    elif topfile.endswith(".tpr"):
        cmd = f"{gmx_path} editconf -f {topfile} -o {full_gro}"
        rv, out = subprocess.getstatusoutput(cmd)
        if rv != 0:
            warn(f"Could not convert TPR to GRO: {cmd} failed '{out}'")

    with open(script_path, "w") as f:
        # f.write("#!/usr/bin/env bash\nset -euo pipefail\n\n")
        f.write("#!/usr/bin/env bash\nset -eu\n\n")
        f.write(
            "\n".join(
                [
                    f"GMX={gmx_path}",
                    f"TOP={topfile}",
                    f"TRAJ={trajfile}",
                    f"OUTDIR={outdir}",
                    "",
                ]
            )
        )
        f.write("[[ ! -d $OUTDIR ]] && mkdir -p $OUTDIR\n\n")

        if topfile.endswith(".tpr"):
            # TPR path: wrap with -pbc mol, dump the first frame. main()
            # matched the .tpr to the trajectory's atoms
            # (match_tpr_to_trajectory, #79); a mismatch left here is never
            # processed, since an index numbered over one cannot select
            # from the other.
            f.write("echo '[*] Checking the trajectory atom count'\n")
            f.write(
                "TRAJ_NATOMS=$($GMX dump -f $TRAJ 2>/dev/null "
                "| awk -F'natoms=' '/natoms=/{print $2+0; exit}')\n"
            )
            f.write(
                "TOP_NATOMS=$($GMX dump -s $TOP 2>/dev/null "
                "| awk '/natoms/{print $3+0; exit}')\n"
            )
            # gmx dump prints no count for some formats (a .pdb trajectory);
            # main() has counted those with MDAnalysis
            f.write(
                'if [ -n "$TRAJ_NATOMS" ] && [ "$TRAJ_NATOMS" != "$TOP_NATOMS" ]; then\n'
            )
            f.write(
                '  echo "The trajectory has $TRAJ_NATOMS atoms and the .tpr '
                '$TOP_NATOMS" >&2\n'
            )
            f.write("  exit 1\n")
            f.write("fi\n\n")

            f.write("echo '[*] Wrapping and centering trajectory'\n")
            f.write(
                "$GMX trjconv -s $TOP -f $TRAJ -o $OUTDIR/full.xtc "
                "-center -pbc mol -ur compact <<EOF\n"
                "1\n0\nEOF\n\n"
            )

            f.write("echo '[*] Dumping first wrapped frame to PDB'\n")
            f.write(
                "$GMX trjconv -s $TOP -f $OUTDIR/full.xtc -o $OUTDIR/full.pdb "
                "-dump 0 <<EOF\n"
                "0\nEOF\n\n"
            )
            f.write("STRUCT_REF=$TOP\n\n")

        else:
            # No-TPR path: use cpptraj autoimage (molecule-level PBC, same as -pbc mol)
            # with the coordinate PDB as topology, since cpptraj can't read GRO/TPR.
            if (
                coord_file
                and coord_file.endswith(".pdb")
                and os.path.isfile(coord_file)
            ):
                cpptraj_topo = coord_file
            else:
                cpptraj_topo = os.path.join(outdir, "topology.pdb")
                try:
                    orig_dir = os.getcwd()
                    os.chdir(os.path.dirname(os.path.abspath(topfile)))
                    try:
                        pmd.load_file(topfile).save(
                            cpptraj_topo, format="pdb", overwrite=True
                        )
                    finally:
                        os.chdir(orig_dir)
                    verbose("Generated PDB from GRO for cpptraj topology")
                except Exception as e:
                    warn(f"Could not generate PDB topology for cpptraj: {e}")
                    cpptraj_topo = None

            # Image only when there is a cell to image in, as the Amber and
            # NAMD paths do. This path cannot make a molecule broken across
            # the box whole (its bonds come from distances), which is why
            # main() now generates a TPR from a .top and any structure file
            # before falling back to it.
            box_present = True
            if cpptraj_topo:
                try:
                    box_present = has_box(
                        read_first_frame(cpptraj_topo, trajfile, outdir)
                    )
                except Exception as e:
                    warn(
                        f"Could not read the box of {trajfile}: {e}; imaging anyway"
                    )
            if not box_present:
                verbose("No box detected. Writing a zero box...")

            cppin_wrap = os.path.join(outdir, "cpptraj_wrap.in")
            full_xtc_path = os.path.join(outdir, "full.xtc")
            full_pdb_path = os.path.join(outdir, "full.pdb")
            with open(cppin_wrap, "w") as cf:
                cf.write(f"parm {cpptraj_topo}\n")
                cf.write(f"trajin {trajfile}\n")
                cf.write(box_action(box_present))
                cf.write(f"trajout {full_xtc_path} xtc\n")
                cf.write(
                    f"trajout {full_pdb_path} pdb include_ep onlyframes 1\n"
                )
                cf.write("run\n")

            f.write("echo '[*] Wrapping trajectory with cpptraj autoimage'\n")
            f.write(f"cpptraj -i {cppin_wrap}\n\n")
            # cpptraj outputs full.pdb atom-for-atom with full.xtc, so use it as reference.
            f.write("STRUCT_REF=$OUTDIR/full.pdb\n\n")

        write_minimal_commands(f, outdir, lipid_present)

        # Clean up temporary files
        # f.write(
        #    "rm -f $OUTDIR/minimal_temp.xtc $OUTDIR/minimal_temp.pdb $OUTDIR/min_princ.pdb\n\n"
        # )

        # Process lipid trajectory if lipids are present
        if lipid_present:
            # Extract protein+lipid trajectory (temp)
            f.write(
                "echo '[*] Extracting protein+lipid trajectory (temp minimal_lipid.xtc)'\n"
            )
            f.write(
                "LIPID_GROUP=$(grep -E '\\[ .* \\]' $OUTDIR/index.ndx | grep -v 'Water' | grep '!' | tail -1 | sed 's/\\[ //;s/ \\]//')\n"
            )
            f.write(
                "$GMX trjconv -s $STRUCT_REF -f $OUTDIR/full.xtc -n $OUTDIR/index.ndx "
                "-o $OUTDIR/minimal_lipid_temp.xtc <<EOF\n"
            )
            f.write("$LIPID_GROUP\nEOF\n\n")

            write_rotated_reference_commands(
                f,
                "minimal_lipid",
                "$OUTDIR/index.ndx",
                "$LIPID_GROUP",
                "minlip_princ",
            )

            # Superimpose minimal_lipid trajectory using rotated structure
            f.write("echo '[*] Writing superimposed minimal_lipid.xtc'\n")
            write_fit_commands(f, "minimal_lipid")

            # Clean up temporary files
            f.write(
                "rm -f $OUTDIR/minimal_lipid_temp.xtc $OUTDIR/minimal_lipid_temp.gro $OUTDIR/minlip_princ.g96\n\n"
            )

        f.write("echo '[*] GROMACS trajectory processing completed.'\n")

    os.chmod(script_path, 0o755)
    return script_path


# --------------------------------------------------
# Residues
#
# Every name mdr-process's sequence extraction reads as water
# (mdrepo-rs mdr-process/src/sequence.rs) is here too. Desmond names TIP3P
# T3P, and without it Zenodo 4501408's 20 staging deposits kept all their
# water in minimal.*: 190,491 of 221,089 atoms, which crashed the preview
# until #58 and then showed the protein buried in solvent (#59).
KNOWN_WATER = [
    "WAT",
    "HOH",
    "H2O",
    "DOD",
    "TIP",
    "TIP3",
    "TIP3P",
    "TP3",
    "T3P",
    "TIP4",
    "TIP4P",
    "T4P",
    "TIP5",
    "T5P",
    "OPC",
    "SPC",
    "SPCE",
    "SOL",
]
KNOWN_IONS = [
    "NA",
    "CL",
    "K",
    "SOD",
    "CLA",
    "NA+",
    "CL-",
    "K+",
    "Mg2+",
    "MG",  # Amber-style ion names
    "Na+",
    "Cl-",  # Case variants
]
# The ions the RMS fit and principal axes must not be measured on: the
# stripped ones above plus the other monatomic ions by the residue names
# Amber (`Ca2+`, and the older `CA`, `ZN`, `IOD`), CHARMM (POT, CAL, ZN2,
# CES, LIT, RUB, BAR, CAD) and GROMACS (CA, ZN, CU, `CA2+`, `ZN2+`, `CU2+`)
# give them. These stay in minimal.*: a bound Zn2+ or Ca2+ is part of the
# structure, and whether to strip more ions is a policy decision
# (review #8). But Amber's calcium is residue CA, atom CA, so left in the
# fit mask `@CA,C,N` a freely diffusing ion was fitted and measured as an
# alpha carbon (review CONV-3, TQ-03).
FIT_EXCLUDED_IONS = KNOWN_IONS + [
    "MG2+",
    "POT",
    "CA",
    "Ca2+",
    "CA2+",
    "CAL",
    "ZN",
    "Zn2+",
    "ZN2",
    "ZN2+",
    "LI",
    "Li+",
    "LIT",
    "RB",
    "Rb+",
    "RUB",
    "CS",
    "Cs+",
    "CES",
    "F",
    "F-",
    "BR",
    "Br-",
    "IOD",
    "I-",
    "SR",
    "Sr2+",
    "BA",
    "Ba2+",
    "BAR",
    "CD",
    "Cd2+",
    "CAD",
    "CU",
    "CU1",
    "Cu+",
    "Cu2+",
    "CU1+",
    "CU2+",
    "MN",
    "Mn2+",
    "NI",
    "Ni2+",
    "Fe2+",
    "Fe3+",
]
KNOWN_LIPIDS = [
    "DPPC",
    "POPC",
    "POPE",
    "DOPC",
    "DLPC",
    "DMPC",
    "DSPC",
    "CHOL",
]


# --------------------------------------------------
def pdb_atom_count(path):
    """ATOM/HETATM records in the first MODEL"""
    return len(pdb_atoms(path))


def gro_atom_count(path):
    """The count on a .gro's second line"""
    with open(path) as fh:
        fh.readline()
        return int(fh.readline().strip())


def xtc_atom_count(path):
    """The atom count from an XTC's first frame header: the magic 1995 and
    then natoms, both big-endian 32-bit integers"""
    with open(path, "rb") as fh:
        head = fh.read(8)
    if len(head) < 8:
        raise ValueError(f"{path}: too short to be an XTC")
    magic, natoms = struct.unpack(">ii", head)
    if magic != 1995:
        raise ValueError(f"{path}: magic {magic} is not an XTC's 1995")
    return natoms


def check_atom_counts(outdir, prefixes=("full", "minimal", "minimal_lipid")):
    """The ways the converted structure and trajectory files disagree on
    how many atoms there are, one line each; empty when they agree.

    For each prefix whose .pdb, .gro and .xtc all exist, the three counts
    must be equal: every consumer pairs the .pdb or .gro with the .xtc, and
    MDAnalysis refuses a pair that differs ("don't have the same number of
    atoms"). cpptraj dropped extra points (Amber TIP4P-Ew/OPC water sites,
    CHARMM lone pairs) from PDB output unless told `include_ep`, so a
    full.pdb could not be paired with its full.xtc, silently when the only
    sites were in stripped water (review CONV-2). Nothing checked, so the
    pair was published.
    """

    problems = []
    for prefix in prefixes:
        paths = {
            ext: os.path.join(outdir, f"{prefix}.{ext}")
            for ext in ("pdb", "gro", "xtc")
        }
        if not all(os.path.isfile(p) for p in paths.values()):
            continue
        try:
            counts = {
                "pdb": pdb_atom_count(paths["pdb"]),
                "gro": gro_atom_count(paths["gro"]),
                "xtc": xtc_atom_count(paths["xtc"]),
            }
        except (OSError, ValueError) as e:
            problems.append(f"{prefix}: {e}")
            continue
        if len(set(counts.values())) > 1:
            problems.append(
                f"{prefix}.pdb has {counts['pdb']} atoms, {prefix}.gro "
                f"{counts['gro']}, {prefix}.xtc {counts['xtc']}"
            )
    return problems


# --------------------------------------------------
def backbone_fit_mask(atom_names):
    """The cpptraj mask the RMS fit and principal axes are measured on

    The backbone CA, C and N of the polymer residues: not an ion named like
    one (Amber's calcium is residue CA, atom CA) and not a lipid (CHARMM's
    choline nitrogen is atom N). `@*` when there is no backbone to fit on,
    a coarse-grained model.
    """

    if not atom_names & {"CA", "C", "N"}:
        return "@*"
    return "@CA,C,N&!:" + ",".join(FIT_EXCLUDED_IONS + KNOWN_LIPIDS)


# --------------------------------------------------
def which(exe_name):
    """Find path of executable"""

    cmd = f"which {exe_name}"
    rv, out = getstatusoutput(cmd)
    if rv != 0:
        sys.exit(f"Failed to execute '{cmd}': {out}")

    return out


# --------------------------------------------------
def file_exists(path):
    """File exists and is nonzero size"""

    return os.path.isfile(path) and os.path.getsize(path) > 0


# --------------------------------------------------
def _element_from_atom_name(name):
    """Infer PDB element symbol from atom name; defaults to carbon."""
    if name and name[0] in "CNOSP":
        return name[0]
    if name and name[0] == "H":
        return "H"
    return "C"


# --------------------------------------------------
def fix_pdb_element_symbols(pdb_path):
    """Replace '??' element symbols in a cpptraj-written PDB with inferred elements.

    Occurs when cpptraj cannot determine element from atom name or mass (e.g.
    coarse-grained PSF topologies where all atoms are named 'A').
    """
    if not os.path.isfile(pdb_path):
        return
    lines = []
    changed = 0
    with open(pdb_path) as f:
        for line in f:
            if (line.startswith("ATOM") or line.startswith("HETATM")) and len(
                line
            ) > 78:
                if line[76:78] == "??":
                    element = _element_from_atom_name(line[12:16].strip())
                    line = line[:76] + element.rjust(2) + line[78:]
                    changed += 1
            lines.append(line)
    if changed:
        with open(pdb_path, "w") as f:
            f.writelines(lines)
        verbose(
            f"Fixed {changed} unknown element symbols in {os.path.basename(pdb_path)}"
        )


# --------------------------------------------------
if __name__ == "__main__":
    main()
