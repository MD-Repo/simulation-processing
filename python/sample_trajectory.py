#!/usr/bin/env python3
"""
Author : Ken Youens-Clark <kyclark@arizona.edu>
Date   : 2025-09-16
Purpose: Sample trajectory
"""

import argparse
import math
import os
import sys
from typing import NamedTuple, Optional

import MDAnalysis as mda

import atom_table

END_SAMPLE_FROM = 1000
TOTAL_FRAMES = 100


class Args(NamedTuple):
    """Command-line arguments"""

    trajectory: str
    structure: Optional[str]
    outfile: str


# --------------------------------------------------
def get_args() -> Args:
    """Get command-line arguments"""

    parser = argparse.ArgumentParser(
        description="Sample trajectory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-t",
        "--trajectory",
        help="Trajectory file",
        metavar="FILE",
        required=True,
    )

    parser.add_argument(
        "-s",
        "--structure",
        help="Structure file. Not needed: the trajectory holds all this "
        "uses (mdrepo-rs#141 part 3)",
        metavar="FILE",
        default=None,
    )

    parser.add_argument(
        "-o", "--outfile", help="Output file", metavar="FILE", required=True
    )

    args = parser.parse_args()

    return Args(
        trajectory=args.trajectory,
        structure=args.structure,
        outfile=args.outfile,
    )


# --------------------------------------------------
def load(structure: Optional[str], xtc: str) -> mda.Universe:
    """The trajectory, with the structure file when one is given; else from
    the xtc alone, which has every coordinate this writes"""

    if structure:
        return mda.Universe(structure, xtc)
    return atom_table.universe(xtc)


# --------------------------------------------------
def describe(path: str) -> str:
    """ "<path> (N bytes)" or a note that it is missing, for error output."""

    try:
        return f"{path} ({os.path.getsize(path):,} bytes)"
    except OSError as e:
        return f"{path} (UNREADABLE: {e})"


# --------------------------------------------------
def cleanup(path: str) -> None:
    """Remove a partial output, ignoring the case where it is not there."""

    try:
        os.unlink(path)
    except OSError:
        pass


# --------------------------------------------------
def die(message: str, args: Args, num_frames: int = -1) -> None:
    """Exit non-zero with enough context to act on.

    WHY THIS EXISTS. mdr-process reports a failed child as
    "Command failed: {cmd:?}\n{stderr}", so whatever this writes to stderr
    is the ONLY account of what went wrong that reaches the driver's
    record. This script previously wrote nothing of its own: 1m0o failed
    here on 2026-08-29 at rep_9 and its record carries an empty stderr, so
    the cause was never recoverable. Name the inputs and the frame count,
    because the inputs are what differ between the reps that work and the
    one that does not.
    """

    print(f"sample_trajectory.py: {message}", file=sys.stderr)
    print(f"  structure : {describe(args.structure)}", file=sys.stderr)
    print(f"  trajectory: {describe(args.trajectory)}", file=sys.stderr)
    print(f"  outfile   : {args.outfile}", file=sys.stderr)
    if num_frames >= 0:
        print(f"  frames    : {num_frames}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------
def frames_to_sample(num_frames: int) -> range:
    """
    The frame indices to keep: at most TOTAL_FRAMES, evenly spaced, from the
    first END_SAMPLE_FROM. The step rounds UP. It used to round down
    (`end // TOTAL_FRAMES`), so 101-199 frames gave a step of 1 and kept them
    all, and 999 kept 111: up to twice the cap (MDR00105114's preview has
    184 frames, Ken 2026-10-14).
    """

    end_frame = min(num_frames, END_SAMPLE_FROM)
    sample_rate = max(1, math.ceil(end_frame / TOTAL_FRAMES))
    return range(0, end_frame, sample_rate)


# --------------------------------------------------
def main() -> None:
    """Make a jazz noise here"""

    args = get_args()

    try:
        trajectory = load(args.structure, args.trajectory)
    except Exception as e:
        die(f"failed to load universe: {type(e).__name__}: {e}", args)

    num_frames = len(trajectory.trajectory)

    # A 0-frame trajectory reaches .write() as an empty frame list, which
    # fails somewhere inside MDAnalysis rather than here. Catch it where it
    # can still be explained.
    if num_frames == 0:
        die("trajectory has 0 frames; nothing to sample", args, num_frames)

    keep = frames_to_sample(num_frames)
    sampled_frames = trajectory.trajectory[keep.start : keep.stop : keep.step]

    # Write to a temporary name and rename only on success.
    #
    # WHY. Reading a damaged frame can kill this process with a HARDWARE
    # SIGNAL, not an exception -- 1m0o rep_9 dies with SIGFPE on frame 94
    # of 95, so no `except` above can run and nothing is printed. By then
    # some frames are already on disk. mdr-process skips this step whenever
    # the output file exists (process.rs sample_trajectory, "Sampled
    # trajectory exists"), so the half-written file made the NEXT run skip
    # the sampling and report success: 1m0o's leftover sampled.xtc holds 94
    # frames instead of 95, and a re-run would have imported it.
    #
    # A rename is atomic on the same filesystem, so either the whole
    # sample is there or nothing is, and a crash always fails the same way
    # twice instead of turning into a quiet success.
    # The temporary name must KEEP the .xtc extension -- MDAnalysis picks
    # its writer from the extension, so "sampled.xtc.partial" fails with
    # "No writer found for format". Leading dot keeps it out of the way,
    # and it stays in the same directory so the rename is atomic.
    out_dir, out_name = os.path.split(args.outfile)
    root, ext = os.path.splitext(out_name)
    tmp_out = os.path.join(out_dir, f".{root}.partial{ext}")
    try:
        trajectory.atoms.write(tmp_out, frames=sampled_frames)
    except Exception as e:
        cleanup(tmp_out)
        die(
            f"failed to write sample: {type(e).__name__}: {e}",
            args,
            num_frames,
        )

    # COUNT WHAT WAS WRITTEN, BEFORE IT IS MOVED INTO PLACE.
    #
    # A short sample is not hypothetical and it is not visible to any other
    # check we have. When this script died partway through with a SIGFPE on a
    # damaged frame it left a truncated sampled.xtc, and the old
    # skip-if-exists path then treated that file as already done and imported
    # it: bundle 1m0o holds 94 frames where its trajectory implies 95.
    #
    # screen_trajectory.py does NOT catch this. Verified 2026-09-18 on a
    # deliberately truncated sampled.xtc: the screen passed it, because
    # MDAnalysis stops at the last complete frame and reports a smaller count
    # without raising. The screen finds frames that are not data; this finds
    # frames that are not there. Neither substitutes for the other.
    #
    # Counted here rather than derived from the database, because the database
    # cannot answer it: `duration` covers all replicates in some rows and one
    # replicate in others, so a count derived from it is ambiguous. The
    # trajectory in hand is not.
    # COUNT BY ITERATING, NOT WITH len(). MDAnalysis builds an offset index of
    # where each frame STARTS, and a file truncated inside its last frame
    # still has that frame's start, so len() reports the full count. Measured
    # 2026-09-18 on a sampled.xtc cut 4,000 bytes short: len() said 100,
    # iterating read 99, and neither raised. Touching the coordinates is what
    # makes the reader go and get the bytes.
    want = len(sampled_frames)
    try:
        written = 0
        for step in load(args.structure, tmp_out).trajectory:
            _ = step.positions[0]
            written += 1
    except Exception as e:
        cleanup(tmp_out)
        die(
            f"wrote the sample but could not read it back: "
            f"{type(e).__name__}: {e}",
            args,
            num_frames,
        )

    if written != want:
        cleanup(tmp_out)
        die(
            f"sample holds {written} frames, expected {want} from "
            f"{num_frames} input frames at stride {keep.step}",
            args,
            num_frames,
        )

    try:
        os.replace(tmp_out, args.outfile)
    except OSError as e:
        cleanup(tmp_out)
        die(f"failed to move sample into place: {e}", args, num_frames)

    print(
        f"Wrote {want} of {num_frames} frames to '{args.outfile}' "
        f"(stride {keep.step}, verified by reading it back)"
    )


# --------------------------------------------------
if __name__ == "__main__":
    main()
