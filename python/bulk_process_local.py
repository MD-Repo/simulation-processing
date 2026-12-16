#!/usr/bin/env python3
"""
Author : Ken Youens-Clark <kyclark@arizona.edu>
Date   : 2026-08-27
Purpose: Phase B/D of the ddd/HANDOFF survey-first plan (see
         ddd/HANDOFF/README.md and the plan this implements). Where
         process_bundles2.py claims ONE bundle at a time from IRODS,
         processes it, and deletes the local copy to fit a disk-constrained
         box, this drives MANY bundles in parallel against tarballs already
         local at ddd/data/ -- this host has 26 TB free, so there's no more
         reason to fetch-and-delete one at a time.

         Two modes, controlled by --dry-run / --no-dry-run:

           --dry-run (default): runs "mdr-process process --dry-run" per
           bundle. Confirmed by reading mdr-process/src/process.rs: this
           executes the FULL pipeline (trajectory conversion, tarring,
           BLAST, ligand inference/checking) and only skips the DB import
           and file push. This is Phase B -- "process everything, find
           every problem, touch nothing" -- not a cheap stub.

           --no-dry-run: the real push. This is Phase D, run ONCE, only
           after ddd/HANDOFF's triage (Phase C) has settled which bundles
           are going. Unlike Phase B, this writes to the production DB the
           live ticket queue also writes to, so keep --parallel modest here
           even though the box has cores to spare -- see the plan's Phase D
           note.

         No drain_process_queue.py flock and no md_process_job pending-work
         check: this host doesn't share CPU/IRODS load with the
         ticket-processing box, so there's nothing here to yield to. (This
         was a decision, not an oversight -- see the plan.)

         Disk accounting, corrected 2026-08-28: the "keep everything, disk
         is no longer the constraint" design this script launched with was
         wrong. A finished bundle costs ~5.3 GB, not the ~2.2 GB estimated,
         so the full 6,784-bundle corpus wants ~35 TB against 23.8 TB free
         -- it would have hit ENOSPC at ~79% of the way through. So a
         SUCCEEDED bundle is now reaped down to its small artifacts (see
         KEEP_TOP / KEEP_PROCESSED): the multi-GB rep_*/ trees, the
         processed tars and the unpacked source trajectories go, and the
         metadata, the JSON/TSV evidence and Pro_lig.pdb stay. That is
         ~2.6 MB/bundle, ~18 GB for the whole corpus.

         FAILED bundles are handled by kind. A PUSH failure is kept: it is
         retryable for the price of a re-push, since push_sim_files.py skips
         any file whose md5 already matches, and reaping it forces a ~45
         minute reprocess instead. A DATA failure is reaped like a success --
         it needs the data fixed before a retry means anything. Keeping the
         push failures is affordable only because the circuit breaker bounds
         how many can pile up.

         Nothing is lost by reaping: ddd/data/<name>.tgz is untouched, so
         unpack_local() rebuilds any bundle from source, and Phase D
         re-processes from scratch regardless (in this tool processing IS
         the push -- there is no separate push step to feed).

         The IRODS-mirrored source tarball at ddd/data/<name>.tgz is NEVER
         touched, matching process_bundles2.py's own invariant for the
         original IRODS collection.

         Reuses process_bundles2.py's run_mdr_process() (timeout / kill /
         log-tail handling) and load_record()/append_record() (the
         append-only TSV retry mechanism) rather than reimplementing them.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import toml

import ligand_check
from common import stamp
from process_bundles2 import append_record, load_record, run_mdr_process

DATA_DIR_DEFAULT = "/media/volume/mdrepo_bd/ddd/data"
WORK_DIR_DEFAULT = "/media/volume/mdrepo_bd/ddd/work"
FIX_SMILES_DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fix_ligand_smiles.py"
)
TABLE_DEFAULT = os.path.expanduser("~/pdbbind_ligand_smiles.tsv")
GO_CLASSES_DEFAULT = ("fixed", "already")

METADATA_NAME = "mdrepo-metadata.toml"
SCRIPT_DIR_DEFAULT = "/media/volume/mdrepo_bd/simulation-processing/python"
UV_DEFAULT = "/home/user13/.local/bin/uv"
MOL_ID_TIMEOUT = 900

# mdr-process/src/import.rs:46-47. lead_contributor_id() short-circuits on
# this exact ORCID and resolves the owner by USERNAME instead of by ORCID,
# so this is the supported way to attribute a bulk import to the admin user
# rather than a fake person. Verified on prod 2026-08-28: mdrepo_admin is
# md_user id 1 and already owns 68,184 of 90,290 simulations.
ADMIN_ORCID = "0000-0000-0000-0000"

# DDD's real lead contributor: Li Maodong, md_user 239 (username bgalang).
# This is the --orcid DEFAULT, and it is NOT cosmetic -- it decides two
# things at once, because import.rs feeds the SAME resolved user id to both
# upsert_simulation (md_simulation.created_by_id) and upsert_collection,
# and ops::upsert_collection keys on (user_id, name). So the owner also
# picks WHICH collection of that name the bundles land in.
#
# The 2026-09-01..09-04 prod wave ran with ADMIN_ORCID as this default and
# neither --orcid nor --collection passed, so all 2,118 of its simulations
# were created_by mdrepo_admin (id 1) and were auto-filed into a SECOND
# "Dissociation Dynamic Database" -- md_collection 6, owned by user 1 --
# alongside the real one, id 5, owned by 239. Repaired by hand on 09-04
# (rows moved to 5, created_by set to 239, collection 6 dropped); see
# ddd/logs/dbfix/. Changing this default is what stops it recurring.
#
# Verified on prod 2026-09-04: socialaccount_socialaccount has exactly one
# provider='orcid' row with this uid, and it maps to md_user 239, which is
# the owner of md_collection 5. find_user_id_by_orcid() is a plain join on
# (provider, uid), so an ORCID with no social account is FATAL at import --
# it is not silently ignored.
LEAD_ORCID_DEFAULT = "0000-0001-5637-5862"
COLLECTION_DEFAULT = "Dissociation Dynamic Database"

# libmdrepo/src/metadata.rs validates short_description at 300 chars. DDD's
# own generator templates the full IUPAC ligand name into it, which blows
# the cap for ~3.5% of the corpus (30 of the first 886, every one of them
# this same cause). The full text is already in `description`, which is
# uncapped, so truncating here loses nothing.
MAX_SHORT_DESCRIPTION = 300

# The DDD's frame spacing, in picoseconds. Declared into every bundle's TOML
# because their exporter omits it and mdr-process will not record a measured
# spacing below 10 ps undeclared. Corpus-wide: all 7,197 DDD simulations
# already in prod measure exactly this.
DDD_SAMPLING_FREQUENCY_PS = 1.0

# What survives the reap of a SUCCEEDED bundle. Everything else under the
# bundle directory goes. Keep the cheap evidence -- metadata, provenance,
# the ligand inference Phase C reads, the BLAST hits, the thumbnail -- and
# Pro_lig.pdb, which the MDR-40 element-column check needs.
KEEP_TOP = frozenset(
    {
        METADATA_NAME,
        f"{METADATA_NAME}.orig",
        "Pro_lig.pdb",
        "Pro_lig.pdb.md5",
    }
)
KEEP_PROCESSED = frozenset(
    {
        "inferred_ligands.json",
        "import.json",
        "duration.json",
        "rmsd_rmsf.json",
        "sequence.fa",
        "thumbnail.png",
        "blast.isoform.tsv",
        "blast.swissprot.tsv",
        "blast.trembl.tsv",
    }
)


class Args(NamedTuple):
    data_dir: str
    survey_tsv: str
    go_classes: Tuple[str, ...]
    work_dir: str
    log_dir: str
    record_file: str
    fix_smiles: str
    smiles_table: str
    server: str
    dry_run: bool
    num_threads: int
    parallel: int
    limit: Optional[int]
    collection: Optional[str]
    orcid: Optional[str]
    reap: bool
    verify: bool
    keep_unverified: bool
    blast_num_threads: Optional[int]
    transfer_threads: Optional[int]
    script_dir: str
    uv: str
    keep_failed: bool
    max_consecutive_faults: int
    fault_wait: int
    fault_window: int
    max_window_faults: int
    health_probe_objects: int
    max_trips: int
    toml_fix_dir: Optional[str]
    allow_name_mismatch: bool = False
    preflight_tsv: Optional[str] = None
    replace_mismatched_name: bool = False


# --------------------------------------------------
def get_args() -> Args:
    parser = argparse.ArgumentParser(
        description="Bulk-drive mdr-process over local ddd/data/ bundles, "
        "many at once, instead of process_bundles2.py's one-at-a-time "
        "IRODS fetch-and-delete.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-d",
        "--data-dir",
        default=DATA_DIR_DEFAULT,
        metavar="DIR",
        help="Local <name>.tgz source",
    )
    parser.add_argument(
        "-s",
        "--survey-tsv",
        required=True,
        metavar="TSV",
        help="survey_bundles.py output: bundle, classification, detail",
    )
    parser.add_argument(
        "--go-classes",
        nargs="+",
        default=list(GO_CLASSES_DEFAULT),
        metavar="CLASS",
        help="Only process bundles whose survey classification is one of "
        "these (everything else -- no_smiles, name_mismatch, etc -- is "
        "Phase C's contributor-report track, not this driver's job)",
    )
    parser.add_argument(
        "--work-dir",
        default=WORK_DIR_DEFAULT,
        metavar="DIR",
        help="Scratch/kept unpacked bundles",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="Per-bundle mdr-process debug logs "
        "(default: <work-dir>/../logs/<dry-run|prod>)",
    )
    parser.add_argument(
        "--record",
        default=None,
        metavar="PATH",
        help="Append-only outcome TSV " "(default: <log-dir>/processed.tsv)",
    )
    parser.add_argument(
        "--fix-smiles", default=FIX_SMILES_DEFAULT, metavar="PATH"
    )
    parser.add_argument(
        "--smiles-table", default=TABLE_DEFAULT, metavar="TSV"
    )
    parser.add_argument(
        "--toml-fix",
        default=None,
        metavar="DIR",
        dest="toml_fix",
        help="The contributor's 2026-09-08 TOML delivery, "
        "unpacked one directory per bundle. When given, "
        "[[ligands]].name is overlaid from it where the "
        "delivery's value is non-blank and differs. BATCH 1 "
        "ONLY -- measured over batch 2 it changes nothing. "
        "Omitted, the overlay does not run at all",
    )
    parser.add_argument(
        "--allow-name-mismatch",
        action="store_true",
        help="Pass --allow-name-mismatch to fix_ligand_smiles.py, so the "
        "table's SMILES is written even where its ligand name disagrees "
        "with the TOML's. REQUIRES --preflight: the override is safe only "
        "because preflight_ligands.py, run with the same flag, has already "
        "checked that SMILES against the bundle's own coordinates. On its "
        "own it would import whatever the table says, and PDBbind has been "
        "wrong at least once (186l, MDR-40)",
    )
    parser.add_argument(
        "--replace-mismatched-name",
        action="store_true",
        help="Pass --replace-mismatched-name to fix_ligand_smiles.py, so a "
        "TOML ligand name that disagrees with the table's is replaced by the "
        "table's (the submitter's kept in a comment). REQUIRES "
        "--allow-name-mismatch, and so --preflight: the table's name is right "
        "only where the coordinates have confirmed the table's molecule",
    )
    parser.add_argument(
        "--preflight",
        default=None,
        metavar="TSV",
        dest="preflight_tsv",
        help="preflight_ligands.py's verdict record. When given, only "
        "bundles whose latest verdict is pass or flag are eligible; block, "
        "error and anything missing from it are skipped. A real run "
        "checks ligands only AFTER import, so this is the gate that keeps "
        "a block out of prod",
    )
    parser.add_argument(
        "--server",
        choices=["staging", "prod"],
        default="prod",
        help="Passed to mdr-process. Only meaningful for "
        "--no-dry-run; a dry run touches no DB either way",
    )
    dry = parser.add_mutually_exclusive_group()
    dry.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Phase B: validate only (default)",
    )
    dry.add_argument(
        "--no-dry-run",
        dest="dry_run",
        action="store_false",
        help="Phase D: the real push. Use only on the "
        "triaged, vetted set -- see ddd/HANDOFF",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        metavar="INT",
        help="mdr-process's GLOBAL -t: the size of its rayon "
        "pool, which is what parallelises the per-replicate "
        "trajectory work (process.rs:113). Bundles run up to "
        "50 replicates, so this is the main intra-bundle "
        "knob. Load-bearing -- see RUNBOOK.md's MDR-33 note",
    )
    parser.add_argument(
        "--blast-num-threads",
        type=int,
        default=None,
        metavar="INT",
        help="blastp -num_threads. mdr-process defaults to "
        "2. BLAST runs SERIALLY within a bundle (swissprot, "
        "then isoform/trembl only if needed), so the peak "
        "cost is --parallel x this, not more. Omit to leave "
        "mdr-process's default alone",
    )
    parser.add_argument(
        "--transfer-threads",
        type=int,
        default=0,
        metavar="INT",
        help="IRODS streams for a single put. 0 means 'let "
        "python-irodsclient decide' (3 above 32 MB, fewer below), which is "
        "push_sim_files.py's own considered default -- see e4363b9. It has "
        "to be passed EXPLICITLY because mdr-process always sends its own "
        "default of 3, which otherwise silently overrides push's 0 and "
        "forces three streams onto every small file. Concurrent connections "
        "are roughly --parallel x --threads x this, against a CyVerse "
        "ceiling of ~500 shared with every other user. NOTE: this was NOT "
        "what lost 7 of 8 bundles on 2026-08-28 -- that was this host being "
        "absent from CyVerse's VIP list and throttled to ~1 MB/s, which no "
        "thread setting can help. Changed anyway because the override is "
        "real and defeats push's deliberate choice",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=8,
        metavar="INT",
        help="Bundles run concurrently. Phase B can push "
        "this high (local CPU is the only constraint); "
        "Phase D should stay modest -- it shares the prod "
        "DB with the live ticket queue",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="INT",
        help="Process only the first N eligible bundles",
    )
    parser.add_argument(
        "--keep-failed",
        action="store_true",
        help="Keep a FAILED bundle's bulk files. Off by default: a failed "
        "bundle costs the same ~5.3 GB as a good one, and an outage fails "
        "every bundle, so keeping them all fills the volume long before the "
        "run ends. The metadata, structure and any small artifacts are kept "
        "either way, and the tarball re-extracts",
    )
    # Consecutive, not total, for merge_replicate_groups.py's reason: a
    # steady trickle of unrelated data failures is not an outage, but five
    # in a row is the server being gone.
    parser.add_argument(
        "--max-consecutive-faults",
        type=int,
        default=5,
        metavar="INT",
        help="Consecutive IRODS/push faults that mean the server is gone "
        "rather than flaky, triggering a wait (0 = never react)",
    )
    # The consecutive rule alone is not enough. On 2026-08-28 batch 1 lost
    # 7 of 8 bundles to IRODS and never tripped it: four faults, then one
    # success reset the count, then three more. With several workers in
    # flight a single stale success lands between failures and hides an
    # outage indefinitely. So also trip on a RATE over a recent window,
    # which no interleaving can mask.
    parser.add_argument(
        "--fault-window",
        type=int,
        default=10,
        metavar="INT",
        help="How many recent bundles the rate rule looks at (0 = off)",
    )
    parser.add_argument(
        "--max-window-faults",
        type=int,
        default=5,
        metavar="INT",
        help="IRODS faults within --fault-window that trip the breaker. A "
        "healthy run fails ~3.5%% of bundles, so 5 in 10 is far outside "
        "normal and cannot be produced by interleaving",
    )
    parser.add_argument(
        "--fault-wait",
        type=int,
        default=3600,
        metavar="SEC",
        help="How long to wait for IRODS to come back before ending the run "
        "(0 = stop as soon as the fault limit is hit)",
    )
    # A probe must sample as hard as the thing it clears. On 2026-09-16 the
    # breaker tripped 70 times over 11 hours and a ONE-object canary cleared
    # it every time, because the fault was partial: ~8.5% of files failed
    # independently with HIERARCHY_ERROR, so one object passed 91.5% of the
    # time while a 19-file bundle passed 18.6%. Probing once against a
    # per-file failure rate cannot tell healthy from badly broken.
    parser.add_argument(
        "--health-probe-objects",
        type=int,
        default=19,
        metavar="INT",
        help="Objects the health probe writes before declaring IRODS well. "
        "All must succeed. Defaults to the 19 files in a bundle, so the "
        "probe is exactly as likely to notice a partial outage as a real "
        "push is (1 = the pre-2026-09-16 behaviour)",
    )
    # The backstop for the same day: whatever the probe says, a breaker that
    # keeps tripping is describing a server that keeps failing. Resuming on
    # a probe is only defensible a bounded number of times.
    parser.add_argument(
        "--max-trips",
        type=int,
        default=3,
        metavar="INT",
        help="Total breaker trips allowed across the run before stopping "
        "regardless of what the health probe reports (0 = unlimited, the "
        "pre-2026-09-16 behaviour)",
    )
    parser.add_argument(
        "--script-dir",
        default=SCRIPT_DIR_DEFAULT,
        metavar="DIR",
        help="Where mol_id.py lives",
    )
    parser.add_argument("--uv", default=UV_DEFAULT, metavar="PATH")
    parser.add_argument(
        "--collection",
        default=COLLECTION_DEFAULT,
        metavar="NAME",
        help="Put every bundle in this collection via the TOML's "
        "'collections' field. Auto-created once under the owning user "
        "(md_collection is unique on user_id+name); '' to disable",
    )
    parser.add_argument(
        "--orcid",
        default=LEAD_ORCID_DEFAULT,
        metavar="ORCID",
        help="Rewrite lead_contributor_orcid to this. The default is DDD's "
        "lead contributor (md_user 239), which also selects the collection "
        "owner -- see LEAD_ORCID_DEFAULT. Pass ADMIN_ORCID "
        "('0000-0000-0000-0000') to attribute to mdrepo_admin instead; "
        "'' to leave the submitter's value alone",
    )
    reap = parser.add_mutually_exclusive_group()
    reap.add_argument(
        "--reap",
        dest="reap",
        action="store_true",
        default=True,
        help="Delete a SUCCEEDED bundle's bulk files, keeping "
        "its small artifacts (default). Failures are always "
        "kept for triage",
    )
    reap.add_argument(
        "--no-reap",
        dest="reap",
        action="store_false",
        help="Keep everything. Needs ~35 TB for the full "
        "corpus -- see the module docstring",
    )
    ver = parser.add_mutually_exclusive_group()
    ver.add_argument(
        "--verify",
        dest="verify",
        action="store_true",
        default=True,
        help="Phase C's stricter ligand check before reaping "
        "(default). A bundle that fails is recorded as "
        "'done-unverified' and is NOT reaped",
    )
    ver.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Reap on mdr-process's own exit code alone",
    )
    parser.add_argument(
        "--keep-unverified",
        action="store_true",
        help="Also skip the reap for a bundle that failed the Phase C "
        "check. Off by default ON PURPOSE: the check's own evidence "
        "(inferred_ligands.json and the TOML) SURVIVES the reap, so the "
        "verdict stays reproducible without it -- and at the measured "
        "85%% unverified rate, keeping those would want ~30 TB and put "
        "the ENOSPC problem straight back",
    )
    args = parser.parse_args()

    if args.allow_name_mismatch and not args.preflight_tsv:
        parser.error(
            "--allow-name-mismatch requires --preflight: the "
            "override is only safe on bundles the preflight has "
            "already checked against their coordinates"
        )
    if args.replace_mismatched_name and not args.allow_name_mismatch:
        parser.error(
            "--replace-mismatched-name requires "
            "--allow-name-mismatch: without it a disagreeing name "
            "is skipped, so there is nothing to replace"
        )
    if args.preflight_tsv and not os.path.isfile(args.preflight_tsv):
        parser.error(f"--preflight {args.preflight_tsv}: no such file")

    log_dir = args.log_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.work_dir)),
        "logs",
        "dryrun" if args.dry_run else args.server,
    )
    record_file = args.record or os.path.join(log_dir, "processed.tsv")

    return Args(
        args.data_dir,
        args.survey_tsv,
        tuple(args.go_classes),
        args.work_dir,
        log_dir,
        record_file,
        args.fix_smiles,
        args.smiles_table,
        args.server,
        args.dry_run,
        args.num_threads,
        args.parallel,
        args.limit,
        args.collection or None,
        args.orcid or None,
        args.reap,
        args.verify,
        args.keep_unverified,
        args.blast_num_threads,
        args.transfer_threads,
        args.script_dir,
        args.uv,
        args.keep_failed,
        args.max_consecutive_faults,
        args.fault_wait,
        args.fault_window,
        args.max_window_faults,
        args.health_probe_objects,
        args.max_trips,
        args.toml_fix or None,
        args.allow_name_mismatch,
        args.preflight_tsv,
        args.replace_mismatched_name,
    )


# --------------------------------------------------
def eligible_bundles(args: Args) -> list:
    """Bundle names from the survey whose classification is in go_classes,
    minus anything already in the record file, and -- with --preflight --
    minus anything the preflight did not pass or flag."""

    record = load_record(args.record_file)
    verdicts = load_record(args.preflight_tsv) if args.preflight_tsv else None
    names = []
    with open(args.survey_tsv) as fh:
        next(fh, None)  # header
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            bundle, classification = parts[0], parts[1]
            if verdicts is not None and verdicts.get(bundle) not in (
                ligand_check.PASS,
                ligand_check.FLAG,
            ):
                continue
            if classification in args.go_classes and bundle not in record:
                names.append(bundle)
    return sorted(names)


# --------------------------------------------------
def unpack_local(name: str, data_dir: str, work_dir: str) -> str:
    """Unpack ddd/data/<name>.tgz into work_dir, return the directory to
    process. The source tarball is left untouched -- see module docstring.

    Same "well-formed bundle descends one directory" handling as
    process_bundles2.py's fetch_bundle(), and the same filter="data" for
    extracting a contributor-supplied archive.
    """

    os.makedirs(work_dir, exist_ok=True)
    tgz_path = os.path.join(data_dir, f"{name}.tgz")
    dest = os.path.join(work_dir, name)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest, exist_ok=True)

    with tarfile.open(tgz_path, mode="r:*") as tar:
        tar.extractall(dest, filter="data")

    entries = [e for e in os.listdir(dest) if not e.startswith(".")]
    if len(entries) == 1 and os.path.isdir(os.path.join(dest, entries[0])):
        return os.path.join(dest, entries[0])
    return dest


# --------------------------------------------------
def escape_stray_quotes(text: str) -> Tuple[str, int]:
    """Escape unescaped double quotes inside single-line TOML string values.
    Returns (rewritten text, number of quotes escaped).

    Factored out of repair_metadata_quotes() so the rule has ONE
    implementation. overlay_contributor_metadata() needs it too: the
    contributor's 09-08 delivery is produced by the same exporter and
    carries the same bug, proven live on 6szp (2026-09-15), so the overlay
    has to read through it to get at a name.

    Multi-line (triple-quoted) values are skipped -- this corpus has none,
    and the naive rule would corrupt their delimiters.
    """

    value = re.compile(r'^(\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*")(.*)("\s*)$')
    triple = '"' * 3
    escaped = 0
    lines = []
    for line in text.splitlines():
        match = value.match(line)
        rhs = line.split("=", 1)[-1].lstrip() if "=" in line else ""
        if not match or rhs.startswith(triple):
            lines.append(line)
            continue
        head, body, tail = match.groups()
        fixed, count = re.subn(r'(?<!\\)"', r'\\"', body)
        escaped += count
        lines.append(head + fixed + tail)

    return "\n".join(lines) + "\n", escaped


# --------------------------------------------------
def repair_metadata_quotes(local_dir: str) -> int:
    """Escape stray double quotes inside a TOML string value. Returns the
    number escaped, 0 if the file was already fine or could not be helped.

    DDD's generator writes the chemistry prime symbol as a plain double
    quote, and when a ligand name carries one it lands INSIDE a quoted
    value and ends the string early:

        name = "3'-3"-DICHLOROPHENOL-1,8-3H-BENZO[DE]ISOCHROMEN-1-ONE"

    The file is then not TOML at all, so mdr-process cannot read it and
    neither can anything else -- 1tsl and 1xa5 failed the 2026-09-04
    re-vet that way, each broken in both [[ligands]].name and
    short_description. Escaping is lossless: the recovered name is
    character-for-character what was intended.

    ONLY RUNS ON A FILE THAT DOES NOT ALREADY PARSE, and keeps the result
    only if the repair makes it parse. A well-formed file is never
    touched, so this cannot damage the 8,000-odd bundles that are fine.

    Line-based for the same reason as retarget_metadata, and here it is
    forced: a TOML round trip cannot read the file in the first place.
    Multi-line values are skipped -- this corpus has none, and the naive
    rule would corrupt their delimiters.

    Takes the .orig backup itself, using fix_ligand_smiles.py's
    convention (copy2, never overwrite an existing one), because it runs
    BEFORE fix_smiles and .orig must hold the submitter's true original
    rather than our edit.
    """

    path = os.path.join(local_dir, METADATA_NAME)
    if not os.path.isfile(path):
        return 0

    with open(path, encoding="utf-8") as fh:
        original = fh.read()

    try:
        toml.loads(original)
        return 0
    except (toml.TomlDecodeError, ValueError):
        pass

    repaired, escaped = escape_stray_quotes(original)
    if not escaped:
        return 0

    try:
        toml.loads(repaired)
    except (toml.TomlDecodeError, ValueError):
        return 0

    backup = path + ".orig"
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(repaired)

    return escaped


# --------------------------------------------------
def toml_basic(value: str) -> str:
    """Quote a value for a TOML basic (double-quoted) string.

    Basic rather than fix_ligand_smiles.py's literal single-quoted form,
    because ligand names in this corpus contain apostrophes far more often
    than backslashes -- 3'-3"-DICHLOROPHENOL... is the shape that started
    all of this. Escaping the backslash first is required; reversing the
    two would double-escape the backslash this function just inserted.
    """

    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --------------------------------------------------
def load_delivery_meta(path: str) -> Optional[dict]:
    """Parse one TOML from the contributor's delivery, repairing the
    exporter's stray quotes IN MEMORY if that is what stops it parsing.

    Never writes. The delivery is reference material we were handed, not
    our working copy, so it is read and left exactly as it arrived.
    """

    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None

    try:
        return toml.loads(text)
    except (toml.TomlDecodeError, ValueError):
        pass

    repaired, escaped = escape_stray_quotes(text)
    if not escaped:
        return None
    try:
        return toml.loads(repaired)
    except (toml.TomlDecodeError, ValueError):
        return None


# --------------------------------------------------
def overlay_contributor_metadata(
    local_dir: str, name: str, args: Args
) -> Tuple[List[str], List[str]]:
    """Take [[ligands]].name from the contributor's 09-08 delivery where the
    bundle's own copy disagrees. Returns (changed, skipped) -- both are
    human-readable and the caller prints both, because a silent skip here
    is the failure mode this corpus keeps producing.

    WHY. 842 batch-1 bundles are held out as `name_mismatch`: the tarball's
    ligand name disagrees with the reference table's, so
    fix_ligand_smiles.py:387 refuses to take the table's SMILES. The
    delivery is the contributor's authoritative metadata and for 278 of
    those it carries a name that matches the table exactly. Overlaying it
    first means those 278 pass the name check HONESTLY rather than by
    --allow-name-mismatch, which takes a third of the population out of the
    override path entirely. Measured 2026-09-15 and reconfirmed 2026-09-21:
    278 now match, 550 still disagree, 14 are blank on both sides.

    BATCH 1 ONLY. The same measurement over batch 2's 647 gives ZERO --
    those tarballs were fetched 09-06 and already carry whatever names the
    delivery has. Running this on batch 2 is pure cost, so the caller
    passes --toml-fix for batch-1 waves and omits it otherwise.

    CONDITIONAL, never a file replacement. A field is taken only where the
    delivery's value is non-blank; the delivery holds 585 blank ligand
    names corpus-wide, and a blank must never overwrite a real name. On
    these 842 no name can be lost either way -- all 14 blanks in the
    delivery are blank in the tarball too.

    NO SMILES CAN BE LOST. Only `name` is touched. The delivery has zero
    `smiles` keys (measured over all 15,526), and a bundle only reaches the
    name-mismatch branch when its own SMILES is already unset.

    Line-based, like retarget_metadata() and for the same reason: a TOML
    round trip reorders keys and drops fix_ligand_smiles.py's provenance
    comments, so every line reads as changed when one key did.

    Takes the .orig backup itself, on fix_ligand_smiles.py's convention
    (copy2, never overwrite an existing one), because this runs BEFORE
    fix_smiles and .orig must hold the submitter's true original.

    Idempotent: a second run finds the names already equal and writes
    nothing.
    """

    if not args.toml_fix_dir:
        return [], []

    delivery_path = os.path.join(args.toml_fix_dir, name, METADATA_NAME)
    if not os.path.isfile(delivery_path):
        return [], [f"no {name} in the delivery"]

    delivery = load_delivery_meta(delivery_path)
    if delivery is None:
        return [], [f"delivery TOML for {name} will not parse"]

    path = os.path.join(local_dir, METADATA_NAME)
    if not os.path.isfile(path):
        return [], [f"no {METADATA_NAME} in the bundle"]

    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    try:
        meta = toml.loads(text)
    except (toml.TomlDecodeError, ValueError) as e:
        # repair_metadata_quotes() has already run, so this is a shape it
        # could not help. Leave it for mdr-process to refuse on its own
        # terms rather than editing a file we cannot read.
        return [], [f"bundle TOML will not parse: {e}"]

    theirs = [
        (l.get("name") or "").strip() for l in (delivery.get("ligands") or [])
    ]
    ours = [
        (l.get("name") or "").strip() for l in (meta.get("ligands") or [])
    ]

    # Positional, so the counts have to agree. All 278 carry exactly one
    # ligand, so this guard never fires on the set it was measured for --
    # it is here for the 550 and for batch 2's 409, which have not been
    # checked and where a mismatch would silently rename the wrong ligand.
    if len(theirs) != len(ours):
        return [], [
            f"ligand count {len(ours)} in the bundle vs "
            f"{len(theirs)} in the delivery, not overlaid"
        ]

    wanted = {}
    for i, (mine, given) in enumerate(zip(ours, theirs)):
        if given and given != mine:
            wanted[i] = given

    if not wanted:
        return [], []

    lines = text.splitlines()
    table = None
    index = -1
    seen_name = set()
    out = []
    changed: List[str] = []

    header = re.compile(r"^\s*\[\[?\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\]?\]\s*$")
    name_key = re.compile(r"^(\s*name\s*=\s*).*$")

    for line in lines:
        match = header.match(line)
        if match:
            # A [[solutes]] table has a `name` key too, so the walker has to
            # know which table it is standing in. Matching `name = ` across
            # the whole file would rename the solvent.
            table = match.group(1)
            if table == "ligands":
                index += 1
            out.append(line)
            continue

        if table == "ligands" and index in wanted and name_key.match(line):
            head = name_key.match(line).group(1)
            out.append(head + toml_basic(wanted[index]))
            changed.append(f"ligand[{index}].name -> {wanted[index]}")
            seen_name.add(index)
            continue

        out.append(line)

    # A ligands table with no `name` key at all: insert one under its
    # header rather than dropping the value on the floor.
    missing = [i for i in wanted if i not in seen_name]
    if missing:
        rebuilt = []
        index = -1
        for line in out:
            rebuilt.append(line)
            match = header.match(line)
            if match and match.group(1) == "ligands":
                index += 1
                if index in missing:
                    rebuilt.append(
                        f"# name supplied by bulk_process_local.py from the "
                        f"contributor's 2026-09-08 delivery"
                    )
                    rebuilt.append("name = " + toml_basic(wanted[index]))
                    changed.append(
                        f"ligand[{index}].name added -> {wanted[index]}"
                    )
        out = rebuilt

    if not changed:
        return [], []

    rewritten = "\n".join(out) + "\n"
    try:
        toml.loads(rewritten)
    except (toml.TomlDecodeError, ValueError) as e:
        # Refuse to leave a file we just broke. toml_basic() escapes, so
        # this should be unreachable; it is here because the cost of being
        # wrong is an unreadable bundle.
        return [], [f"overlay would not re-parse, not written: {e}"]

    backup = path + ".orig"
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(rewritten)

    return changed, []


# --------------------------------------------------
def fix_smiles(local_dir: str, args: Args) -> Tuple[bool, str]:
    """Real (non-dry-run) SMILES fill. Returns (ok, detail)."""

    cmd = [
        sys.executable,
        args.fix_smiles,
        local_dir,
        "--table",
        args.smiles_table,
    ]
    if args.allow_name_mismatch:
        cmd.append("--allow-name-mismatch")
    if args.replace_mismatched_name:
        cmd.append("--replace-mismatched-name")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    detail = " ".join((proc.stdout or "").split())[:300]
    return proc.returncode == 0, detail


# --------------------------------------------------
def truncate_short_description(text: str, limit: int) -> str:
    """Shorten to `limit` characters on a word boundary.

    The result is a prefix of a string that was already valid inside TOML
    double quotes, so it needs no re-escaping -- except that cutting must
    not leave a dangling backslash, which would escape the closing quote.
    """

    if len(text) <= limit:
        return text

    cut = text[: limit - 3]
    if " " in cut[limit // 2 :]:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip("\\").rstrip(" ,;:-") + "..."


# --------------------------------------------------
def retarget_metadata(local_dir: str, args: Args) -> List[str]:
    """Point the bundle at the lead contributor (args.orcid, which also
    decides the collection's owner), put it in the target collection, and
    bring an over-long short_description inside the 300-char cap.
    Returns a list of what changed.

    Line-based, not a TOML round trip, for fix_ligand_smiles.py's stated
    reason: re-serialising reorders keys and drops the provenance comments
    that script leaves behind, so every line reads as changed when one key
    did. fix_smiles() has already taken the .orig backup by the time we get
    here and it never overwrites an existing one, so .orig still holds the
    submitter's true original rather than our edit.
    """

    path = os.path.join(local_dir, METADATA_NAME)
    if not os.path.isfile(path):
        return []

    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    changed: List[str] = []
    orcid_at = None
    timestep_at = None
    has_sampling = False

    for num, line in enumerate(lines):
        # Tracked unconditionally, unlike orcid_at: these anchor the sampling
        # declaration below, which has to be found whether or not --orcid was
        # passed. integration_timestep_fs is a required key, so every bundle
        # that parses has one.
        if re.match(r"\s*integration_timestep_fs\s*=", line):
            timestep_at = num
        if re.match(r"\s*sampling_frequency_ps\s*=", line):
            has_sampling = True

        if args.orcid and re.match(r"\s*lead_contributor_orcid\s*=", line):
            orcid_at = num
            if f'"{args.orcid}"' not in line:
                lines[num] = f'lead_contributor_orcid = "{args.orcid}"'
                changed.append("orcid")
            continue

        match = re.match(r'\s*short_description\s*=\s*"(.*)"\s*$', line)
        if match and len(match.group(1)) > MAX_SHORT_DESCRIPTION:
            short = truncate_short_description(
                match.group(1), MAX_SHORT_DESCRIPTION
            )
            lines[num] = f'short_description = "{short}"'
            changed.append("short_description")

    # Top-level keys have to precede the first [table], so anchor the
    # insert to a key we know sits at the top rather than appending.
    has_collections = any(
        re.match(r"\s*collections\s*=", line) for line in lines
    )
    if args.collection and not has_collections and orcid_at is not None:
        lines.insert(
            orcid_at + 1,
            f"# collections added by bulk_process_local.py for the DDD "
            f"prod wave; not supplied by the submitter\n"
            f'collections = ["{args.collection}"]',
        )
        changed.append("collections")

    # DDD saved coordinates every 1.0 ps and their exporter declares no frame
    # spacing at all, so the value is measured and nothing corroborates it.
    # mdr-process refuses a measured spacing below 10 ps unless the metadata
    # declares the same number, which would fail every remaining bundle in the
    # corpus. Declaring it here is not a workaround for the check -- it is the
    # fact the check asks for, and it is established twice over: their paper
    # says "Coordinates were saved every 1.0 ps", and striding sim 21548's own
    # trajectory gives a consecutive-CA-RMSD ratio of 1.39 between 1 and 2 ps
    # against sqrt(2) = 1.41, then saturating near 0.47 A. A fabricated axis
    # would already sit at that plateau at stride 1; this sits at half of it.
    #
    # Never overwrites a value the submitter did supply, and a wrong value here
    # cannot publish quietly: mdr-process compares it against the trajectory
    # and refuses the bundle if they disagree.
    if not has_sampling and timestep_at is not None:
        lines.insert(
            timestep_at + 1,
            f"# sampling_frequency_ps added by bulk_process_local.py for the "
            f"DDD prod wave; not supplied by the submitter\n"
            f"sampling_frequency_ps = {DDD_SAMPLING_FREQUENCY_PS}",
        )
        changed.append("sampling_frequency_ps")

    if changed:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    return changed


# --------------------------------------------------
def verify_ligands(local_dir: str) -> Tuple[str, str]:
    """Re-check a processed bundle against ligand_check's bar. Returns
    (verdict, detail) -- see ligand_check for why the bar is connectivity
    and not exact_match.

    This reads processed/inferred_ligands.json, which mdr-process wrote on
    its way through, so it is nearly free. preflight_ligands.py has already
    reached the same verdict from the raw structure file before the run
    started; this is the belt-and-braces re-check on what was actually
    processed, and the two disagreeing is itself worth knowing about.
    """

    inferred_path = os.path.join(
        local_dir, "processed", "inferred_ligands.json"
    )
    if not os.path.isfile(inferred_path):
        return ligand_check.BLOCK, "no inferred_ligands.json"

    try:
        with open(inferred_path, encoding="utf-8") as fh:
            inferred = json.load(fh)
        meta = toml.load(os.path.join(local_dir, METADATA_NAME))
    except (OSError, ValueError, toml.TomlDecodeError) as e:
        return ligand_check.BLOCK, f"unreadable: {type(e).__name__}: {e}"

    declared = [
        lig.get("smiles")
        for lig in meta.get("ligands", [])
        if lig.get("smiles")
    ]
    candidates = [
        lig.get("structure", {}).get("smiles")
        for lig in inferred
        if lig.get("structure", {}).get("smiles")
    ]
    structure = meta.get("structure_file_name")

    return ligand_check.check(
        declared,
        candidates,
        os.path.join(local_dir, structure) if structure else None,
    )


# --------------------------------------------------
def reap_bundle(local_dir: str) -> int:
    """Delete a succeeded bundle's bulk files, keep the small evidence.
    Returns bytes freed.

    Only ever called on success, and only for files under the bundle
    directory -- ddd/data/<name>.tgz is untouched, so unpack_local() can
    rebuild the whole thing from source if a rerun is ever needed.
    """

    freed = 0
    processed = os.path.join(local_dir, "processed")

    for entry in sorted(os.listdir(local_dir)):
        full = os.path.join(local_dir, entry)
        if full == processed:
            continue
        if entry in KEEP_TOP:
            continue
        freed += path_size(full)
        remove(full)

    if os.path.isdir(processed):
        for entry in sorted(os.listdir(processed)):
            if entry in KEEP_PROCESSED:
                continue
            full = os.path.join(processed, entry)
            freed += path_size(full)
            remove(full)

    return freed


# --------------------------------------------------
def path_size(path: str) -> int:
    """Bytes under a file or directory, ignoring anything unreadable."""

    if os.path.islink(path) or os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


# --------------------------------------------------
def remove(path: str) -> None:
    """rm -rf one path, tolerating a race with anything else looking."""

    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.remove(path)
    except OSError:
        pass


# --------------------------------------------------
def seed_inferred_ligands(local_dir: str, args: Args) -> List[str]:
    """Pre-compute processed/inferred_ligands.json from an element-corrected
    SCRATCH copy of the structure file, so mdr-process's ligand check runs
    against the right molecule. Returns the corrections made.

    Why this works: get_inferred_ligands() (process.rs) reuses an existing
    inferred_ligands.json rather than recomputing, and it only wipes
    processed/ when --force is passed, which this driver does not pass. So
    seeding the file makes mdr-process adopt our inference.

    What it does NOT do: change anything that gets imported or pushed. The
    bundle's own structure file is untouched and goes to IRODS byte for
    byte; resolve_ligands() stores the DECLARED ligand when one is present
    and uses the inference only to verify it. This corrects how their data
    is READ, not their data.

    mdr-process 0.19.0 reuses inferred_ligands.json only for the mol_id.py
    and structure recorded beside it in inferred_ligands.inputs.json. The
    record written here names the mol_id.py that ran and no structure: the
    file was made from another structure on purpose, so a different
    minimal.pdb does not invalidate it, but a changed mol_id.py still does.
    """

    meta_path = os.path.join(local_dir, METADATA_NAME)
    if not os.path.isfile(meta_path):
        return []
    try:
        structure = toml.load(meta_path).get("structure_file_name")
    except (toml.TomlDecodeError, OSError):
        return []
    if not structure:
        return []

    pdb = os.path.join(local_dir, structure)
    if not os.path.isfile(pdb):
        return []

    processed = os.path.join(local_dir, "processed")
    os.makedirs(processed, exist_ok=True)
    out_json = os.path.join(processed, "inferred_ligands.json")
    if os.path.isfile(out_json):
        return []

    with tempfile.TemporaryDirectory(prefix="elem-") as tmp:
        corrected = os.path.join(tmp, "corrected.pdb")
        fixes = ligand_check.write_element_corrected(pdb, corrected)
        if not fixes:
            return []
        proc = subprocess.run(
            [
                args.uv,
                "run",
                os.path.join(args.script_dir, "mol_id.py"),
                "both",
                corrected,
                "--outfile",
                out_json,
            ],
            capture_output=True,
            text=True,
            cwd=args.script_dir,
            timeout=MOL_ID_TIMEOUT,
        )
        if proc.returncode != 0 and not os.path.isfile(out_json):
            return []

    write_inferred_ligand_inputs(
        os.path.join(processed, "inferred_ligands.inputs.json"),
        os.path.join(args.script_dir, "mol_id.py"),
    )
    return fixes


def write_inferred_ligand_inputs(path: str, mol_id_path: str) -> None:
    """The inputs record for a seeded inferred_ligands.json: the mol_id.py
    that ran (by SHA-256), and no structure. The same shape as
    InferredLigandInputs in mdr-process's process.rs."""
    with open(mol_id_path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    with open(path, "w") as fh:
        json.dump(
            {"mol_id_sha256": digest, "structure_sha256": None}, fh, indent=2
        )
        fh.write("\n")


# --------------------------------------------------
def is_irods_fault(result: str, detail: str) -> bool:
    """Does this failure look like the storage being gone, rather than this
    bundle being bad?

    The distinction is the whole point of a consecutive-fault count. A run
    of short_description overflows or corrupt tarballs is a data problem and
    must NOT trip the breaker; a run of failures in push_sim_files.py is
    CyVerse, and grinding through 6,600 bundles against a dead server would
    mint one hidden placeholder row each and reap nothing.
    """

    if result not in ("failed", "error"):
        return False
    lowered = detail.lower()
    return any(
        marker in lowered
        for marker in (
            "push_sim_files",
            "irods",
            "cyverse",
            "networkexception",
            "unix_file",
            "hierarchy_error",
            "sys_",
            "timed out",
            "timeout",
        )
    )


# --------------------------------------------------
def irods_healthy(args: Args) -> bool:
    """Ask irods_write_canary.py whether IRODS will accept a real write.

    A read probe is not enough: what fails here is the push. The canary
    writes, verifies twice and removes, which is exactly the operation the
    pipeline needs and cannot fake.

    It writes --health-probe-objects of them, and ALL must pass. One is not
    enough, measured on 2026-09-16: that day's fault failed individual files
    at ~8.5% independently, so a single object cleared the breaker 70 times
    over 11 hours while 81.4% of real bundles were failing. Sampling once
    tells you about one object; a bundle pushes 19, and the probe has to be
    as exposed as the thing it is vouching for. Short-circuits on the first
    failure, so an unhealthy server is reported quickly.
    """

    canary = os.path.join(args.script_dir, "irods_write_canary.py")
    if not os.path.isfile(canary):
        return False
    for _ in range(max(1, args.health_probe_objects)):
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    canary,
                    "-s",
                    args.server,
                    "--size-mb",
                    "1",
                    "--timeout",
                    "120",
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0:
                return False
        except (subprocess.SubprocessError, OSError):
            return False
    return True


# --------------------------------------------------
def wait_for_irods(args: Args) -> bool:
    """Sit out an IRODS outage, or report that it outlasted us.

    Waiting rather than exiting is deliberate, and taken from
    merge_replicate_groups.py's wait_for_irods(): this run takes days and is
    unattended, so a ten minute blip at hour twenty should not need a human
    to restart it. What it must not do is what the merge did on 2026-08-25 --
    carry on through 87 groups in 90 minutes without merging anything, and
    exit looking like a completed run.
    """

    waited = 0
    delay = 60

    while waited < args.fault_wait:
        nap = min(delay, args.fault_wait - waited)
        time.sleep(nap)
        waited += nap
        if irods_healthy(args):
            print(
                f"{stamp()} .. IRODS answered again after {waited}s, "
                f"resuming",
                flush=True,
            )
            return True
        print(
            f"{stamp()} .. still no IRODS after {waited}s of "
            f"{args.fault_wait}s",
            flush=True,
        )

    return False


# --------------------------------------------------
def process_one(args: Args, name: str) -> Tuple[str, str, str]:
    """Unpack, fix SMILES, run mdr-process. Returns (name, result, detail)."""

    def status(msg: str) -> None:
        print(f"{stamp()} [{name}] {msg}", flush=True)

    try:
        local_dir = unpack_local(name, args.data_dir, args.work_dir)
    except (tarfile.TarError, EOFError, OSError) as e:
        # EOFError/OSError, not just tarfile.TarError: a truncated gzip
        # stream surfaces as EOFError from the gzip layer underneath
        # tarfile -- see survey_bundles.py's identical fix, 2026-08-27.
        # tarfile's own ReadError can itself be multi-line; flatten it so
        # append_record's TSV stays one row per line.
        detail = " ".join(f"corrupt or truncated tarball: {e}".split())
        return name, "fetch-failed", detail[:300]

    try:
        escaped = repair_metadata_quotes(local_dir)
    except OSError as e:
        return name, "failed", f"metadata quote repair failed: {e}"
    if escaped:
        status(
            f"metadata: escaped {escaped} stray quote(s) to make the TOML parse"
        )

    # Before fix_smiles: the overlay's whole purpose is to make the name
    # check that fix_ligand_smiles.py is about to run come out right.
    try:
        overlaid, skipped = overlay_contributor_metadata(
            local_dir, name, args
        )
    except OSError as e:
        return name, "failed", f"contributor overlay failed: {e}"
    for note in skipped:
        status(f"overlay skipped: {note}")
    if overlaid:
        status(f"overlay: {'; '.join(overlaid)}")

    ok, detail = fix_smiles(local_dir, args)
    if not ok:
        status(f"fix_ligand_smiles.py non-zero exit: {detail}")
        # Not fatal here -- mdr-process fails on its own terms below, same
        # as process_bundles2.py's fix_missing_smiles() behavior.

    try:
        changed = retarget_metadata(local_dir, args)
    except OSError as e:
        return name, "failed", f"metadata rewrite failed: {e}"
    if changed:
        status(f"metadata: {', '.join(changed)}")

    try:
        fixes = seed_inferred_ligands(local_dir, args)
    except (subprocess.SubprocessError, OSError) as e:
        fixes = []
        status(f"element-correction skipped: {type(e).__name__}: {e}")
    if fixes:
        status(f"element column read as: {' '.join(fixes[:3])}")

    log_file = os.path.join(args.log_dir, f"{name}.log")
    returncode, run_detail = run_mdr_process(
        local_dir,
        args.server,
        log_file,
        args.dry_run,
        status,
        args.num_threads,
        args.blast_num_threads,
        args.transfer_threads,
    )

    if returncode != 0:
        status(f"FAILED: {run_detail[:200]}")
        # A PUSH failure is the cheap kind to retry: push_sim_files.py skips
        # any file whose md5 already matches, so a re-push moves only what is
        # missing, in minutes. Reaping it throws that away and forces a ~45
        # minute reprocess -- which is what happened to all 7 failures on
        # 2026-08-28. So keep those and reap only data failures, which need
        # the data fixed before a retry means anything either way.
        #
        # This is affordable ONLY because the circuit breaker bounds how many
        # push failures can accumulate before the run stops; without it, an
        # outage would keep every bundle and fill the volume.
        if is_irods_fault("failed", run_detail):
            status("kept for re-push (push failure, not a data failure)")
        elif args.reap and not args.keep_failed:
            freed = reap_bundle(local_dir)
            status(f"reaped {freed / 1e9:.1f} GB of the failed bundle")
        return name, "failed", run_detail

    prefix = "dry-run" if args.dry_run else "done"
    result = "dry-run-ok" if args.dry_run else "done"
    detail = ""

    # Phase C, inline. In --no-dry-run this is deliberately POST-import:
    # mdr-process does the import and the push in one step, and the ligand
    # inference this reads does not exist until processing has run, so
    # there is no point before it at which the stricter bar could have
    # been applied. A bundle flagged here is already in the DB -- but as
    # is_placeholder = true (import.rs hard-codes it), so it is not
    # curated yet, and this is what tells you which ones must not be.
    if args.verify:
        verdict, why = verify_ligands(local_dir)
        if verdict != ligand_check.PASS:
            result, detail = f"{prefix}-{verdict}", why
            status(f"{verdict.upper()}: {why[:200]}")

    # A hard failure always keeps its files -- that is Phase C's triage
    # input, and failures are a small enough minority to hold to the end.
    # An UNVERIFIED bundle is reaped anyway unless asked otherwise: the
    # evidence the verdict rests on survives the reap, and at the measured
    # rate keeping them all would reinstate the disk problem.
    #
    # This applies to --dry-run too. Phase B was launched believing a kept
    # bundle cost 2.2 GB; at the real 5.3 GB a resumed dry run fills the
    # disk just as surely as the prod run would.
    reapable = not result.endswith(f"-{ligand_check.BLOCK}") or (
        not args.keep_unverified
    )
    if args.reap and reapable:
        freed = reap_bundle(local_dir)
        status(f"OK, reaped {freed / 1e9:.1f} GB")
    else:
        status("OK")

    return name, result, detail


# --------------------------------------------------
def main() -> None:
    args = get_args()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    if not args.dry_run:
        confirm = input(
            f"--no-dry-run: this pushes to '{args.server}' for real. "
            f"Type the server name to confirm: "
        )
        if confirm.strip() != args.server:
            sys.exit("Confirmation did not match, aborting")

    bundles = eligible_bundles(args)
    if args.limit:
        bundles = bundles[: args.limit]
    print(
        f"{stamp()} {len(bundles):,} bundle(s) to process "
        f"({'dry-run' if args.dry_run else 'REAL, server=' + args.server}, "
        f"{args.parallel} at a time)",
        flush=True,
    )

    tally: Dict[str, int] = {}
    done = 0
    faults = 0
    recent: collections.deque = collections.deque(
        maxlen=args.fault_window or 1
    )
    outage = False
    trips = 0
    pending = list(bundles)

    # Submitted a window at a time rather than all at once: with every
    # bundle queued up front there is no way to stop early, which is what
    # turns an outage into 6,600 hidden placeholder rows and a full disk.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.parallel
    ) as pool:
        futures = {}
        while pending and len(futures) < args.parallel * 2:
            b = pending.pop(0)
            futures[pool.submit(process_one, args, b)] = b

        while futures:
            for future in concurrent.futures.as_completed(list(futures)):
                name = futures.pop(future)
                try:
                    name, result, detail = future.result()
                except Exception as e:
                    # One bundle's unexpected failure must never take the
                    # rest of the run down -- see survey_bundles.py's note.
                    result, detail = "error", f"{type(e).__name__}: {e}"
                append_record(args.record_file, name, result, detail)
                tally[result] = tally.get(result, 0) + 1
                done += 1
                print(
                    f"{stamp()} {done:,}/{len(bundles):,} done "
                    f"({', '.join(f'{k}={v}' for k, v in tally.items())})",
                    flush=True,
                )

                fault = is_irods_fault(result, detail)
                faults = faults + 1 if fault else 0
                recent.append(fault)

                consecutive_trip = (
                    args.max_consecutive_faults
                    and faults >= args.max_consecutive_faults
                )
                window_trip = (
                    args.fault_window
                    and args.max_window_faults
                    and sum(recent) >= args.max_window_faults
                )

                if (consecutive_trip or window_trip) and not outage:
                    trips += 1
                    why = (
                        f"{faults} consecutive"
                        if consecutive_trip
                        else f"{sum(recent)} of the last {len(recent)}"
                    )
                    print(
                        f"{stamp()} !! {why} IRODS/push faults -- the "
                        f"server looks gone, not flaky "
                        f"(trip {trips}"
                        + (f" of {args.max_trips}" if args.max_trips else "")
                        + ")",
                        flush=True,
                    )
                    exhausted = args.max_trips and trips >= args.max_trips
                    if exhausted:
                        # The probe has already cleared this run and been
                        # wrong. Do not ask it again -- see --max-trips.
                        print(
                            f"{stamp()} !! {trips} breaker trips -- not "
                            f"trusting the health probe again",
                            flush=True,
                        )
                    if (
                        not exhausted
                        and args.fault_wait
                        and wait_for_irods(args)
                    ):
                        faults = 0
                        recent.clear()
                    else:
                        outage = True
                        pending = []
                        print(
                            f"{stamp()} !! stopping: {why} faults"
                            + (
                                f" and no IRODS in {args.fault_wait}s"
                                if args.fault_wait
                                else ""
                            ),
                            flush=True,
                        )

                if pending and not outage:
                    b = pending.pop(0)
                    futures[pool.submit(process_one, args, b)] = b
                break  # re-enter as_completed over the updated set

    verb = "Stopped" if outage else "finished"
    print(
        f"{stamp()} {verb}: "
        + ", ".join(f"{k}={v}" for k, v in sorted(tally.items()))
        + f"; {len(bundles) - done:,} not attempted",
        flush=True,
    )
    if outage:
        sys.exit(1)


if __name__ == "__main__":
    main()
