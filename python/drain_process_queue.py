#!/usr/bin/env python3
"""
Author : Ken Youens-Clark <kyclark@arizona.edu>
Date   : 2026-07-15
Purpose: Drain the md_process_job queue: run "mdr-process ticket" for each
         pending job and report the outcome to Slack. Meant to run from cron,
         guarded by an flock so overlapping ticks don't double-run.

         Most failures are NOT retried: a non-zero exit / timeout marks the job
         'failed' (terminal) and posts a Slack notice for a human to act on.
         The one exception is a transient iRODS connection failure during the
         fetch step (fetch_uploads.py shells out to "gocmd", which reports
         "Failed to establish a connection to iRODS server") -- fetch_uploads.py
         is the first thing "mdr-process ticket" runs, before anything is
         mutated, so it is safe to requeue. The job goes back to 'pending' and
         bumps num_attempts, up to MAX_RETRY_ATTEMPTS.

         Retries back off exponentially -- 5, 20, 80 then 180 minutes, ~4.75h
         to exhaust the budget (RETRY_BACKOFF_* below). Before 2026-08-11 they
         did not: a requeued row kept its created_at and so returned to the
         head of the queue, was re-claimed on the very next tick, and burned
         all five attempts in five minutes against transients lasting an hour
         or more.

         With --canary the drain also proves IRODS will accept a write before
         claiming anything, so a write outage holds the queue without spending
         attempts at all. The backoff is what covers the other half: the retry
         fires on FETCH failures, which are reads, and reads and writes here
         have failed independently in both directions.
"""

import argparse
import errno
import fcntl
import os
import psycopg2
import psycopg2.extras
import signal
import subprocess
import sys
import time
from datetime import timedelta
from typing import NamedTuple, Optional

from common import (
    EX_TEMPFAIL,
    FRONTEND_BASE_URLS,
    TICKET_LOG_ROOT,
    send_slack_message,
    stamp,
)

PROCESS_TIMEOUT = 60 * 60 * 12  # seconds
KILL_GRACE = (
    10  # seconds to let a signalled process group exit before escalating
)
ERROR_LINES = 20  # tail of mdr-process output to include in a failure notice
MAX_RETRY_ATTEMPTS = (
    5  # requeue this many times before treating it as terminal
)

# Exponential backoff between retries, in minutes: 5, 20, 80, then capped at
# 180. A job therefore takes ~4.75h to exhaust its 5 attempts instead of the
# ~5 minutes it took before 2026-08-11.
#
# WHY IT WAS FIVE MINUTES: this drain runs every minute and a requeued row
# keeps its original created_at, so it went straight back to the head of the
# queue and was re-claimed on the very next tick. Measured on ticket 2042:
# attempts 2-5 fired at 17:17, 17:18, 17:19, 17:20 and it was terminal by
# 17:21, against a transient that lasted about an hour.
#
# WHY THESE NUMBERS: the faults this has to survive are the ones on record --
# ~1h (the 08-10 read fault) and 4.5h (the 08-04 CyVerse outage). 5+20+80+180
# spans 4.75h, so both fit, and the 180 cap means a recovered zone is retried
# within 3h at worst rather than after an ever-doubling wait.
#
# WHY THIS IS NOT MADE REDUNDANT BY THE WRITE CANARY (41): the canary gates
# every claim, including re-claims, so a *write* outage now holds the queue
# without spending attempts at all. But the retry exists for FETCH failures,
# which are reads, and reads and writes here have failed independently in both
# directions -- writes were dead for a month with reads healthy (07-07 to
# 08-07), and on 08-10 reads failed while writes were fine. A write canary
# passes green through exactly the fault that consumes this budget.
RETRY_BACKOFF_BASE_MIN = 5
RETRY_BACKOFF_FACTOR = 4
RETRY_BACKOFF_CAP_MIN = 180

# When a requeued job becomes claimable again. Defined once and interpolated
# into BOTH claim_job and requeue_for_retry: the claim decides eligibility with
# it and the requeue reports the next attempt time with it, so a change to the
# curve cannot leave the log saying one thing while the queue does another.
# Only integers from the constants above are interpolated.
#
# greatest(num_attempts - 1, 0) so the first retry waits one base interval
# rather than a fraction of one, and so a hand-edited row with num_attempts = 0
# cannot produce a negative exponent.
RETRY_ELIGIBLE_AT_SQL = (
    f"finished_at + (interval '1 minute' * least("
    f"{RETRY_BACKOFF_BASE_MIN} * "
    f"power({RETRY_BACKOFF_FACTOR}, greatest(num_attempts - 1, 0)), "
    f"{RETRY_BACKOFF_CAP_MIN}))"
)


class Args(NamedTuple):
    """Command-line arguments"""

    server: str
    log_dir: str
    lock_file: str
    max_jobs: Optional[int]
    canary: bool
    canary_timeout: int
    irods_env: str
    dry_run: bool
    verbose: bool


# --------------------------------------------------
def get_args() -> Args:
    """Get command-line arguments"""

    parser = argparse.ArgumentParser(
        description="Drain the md_process_job queue",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-s",
        "--server",
        help="Target server",
        metavar="STR",
        choices=["staging", "prod"],
        default="staging",
    )

    parser.add_argument(
        "--log-dir",
        help=f"Directory for mdr-process logs "
        f"(default: {TICKET_LOG_ROOT}/<server>)",
        metavar="DIR",
        default=None,
    )

    parser.add_argument(
        "--lock-file",
        help="flock path guarding against overlapping workers (per server)",
        metavar="PATH",
        default=None,
    )

    parser.add_argument(
        "-n",
        "--max-jobs",
        help="Stop after this many jobs (default: drain all pending)",
        metavar="INT",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--canary",
        help="Prove IRODS will take a write before claiming a job; hold the "
        "queue and exit 75 if it will not",
        action="store_true",
    )

    parser.add_argument(
        "--canary-timeout",
        help="Hard limit for the canary, in seconds",
        metavar="INT",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--irods-env",
        help="IRODS environment file (only used with --canary)",
        metavar="FILE",
        default=os.environ.get(
            "IRODS_ENVIRONMENT_FILE",
            os.path.expanduser("~/.irods/irods_environment.json"),
        ),
    )

    parser.add_argument(
        "--dry-run",
        help="Claim nothing and run nothing; just report pending count "
        "(implies --verbose)",
        action="store_true",
    )

    parser.add_argument("--verbose", help="Verbose", action="store_true")

    args = parser.parse_args()

    lock_file = args.lock_file or os.path.join(
        os.environ.get("TMPDIR", "/tmp"),
        f"drain_process_queue-{args.server}.lock",
    )

    # Server-scoped, mirroring lock_file above: prod and staging ticket logs
    # would otherwise collide in one directory. run_job creates it if missing.
    log_dir = args.log_dir or os.path.join(TICKET_LOG_ROOT, args.server)

    return Args(
        server=args.server,
        log_dir=log_dir,
        lock_file=lock_file,
        max_jobs=args.max_jobs,
        canary=args.canary,
        canary_timeout=args.canary_timeout,
        irods_env=args.irods_env,
        dry_run=args.dry_run,
        verbose=args.verbose or args.dry_run,
    )


# --------------------------------------------------
def main() -> None:
    """Make a jazz noise here"""

    args = get_args()
    load_env()

    def status(msg: str) -> None:
        if args.verbose:
            print(f"{stamp()} {msg}", flush=True)

    if args.dry_run:
        status("DRY RUN: no jobs will be claimed or run")

    # Bail immediately if another worker for this server already holds the lock;
    # cron can fire a new tick while a long mdr-process run is still going.
    lock_fd = acquire_lock(args.lock_file)
    if lock_fd is None:
        status(f"Another worker holds {args.lock_file}, exiting")
        sys.exit(0)

    env_key = "PRODUCTION_DSN" if args.server == "prod" else "STAGING_DSN"
    dsn = os.environ.get(env_key)
    if not dsn:
        sys.exit(f"Cannot find environment '{env_key}'")

    base_url = FRONTEND_BASE_URLS[args.server]

    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

    if args.dry_run:
        cur.execute(
            "select count(*) from md_process_job where status = 'pending' "
            "and server = %s",
            (args.server,),
        )
        status(
            f"DRY RUN: {cur.fetchone()[0]} pending job(s) for {args.server}"
        )
        sys.exit(0)

    if args.canary and not run_write_canary(cur, args, status):
        sys.exit(EX_TEMPFAIL)

    processed = 0
    while args.max_jobs is None or processed < args.max_jobs:
        job = claim_job(cur, args.server)
        if job is None:
            # Only worth saying if this tick had already done something. This
            # runs every minute and the queue is empty most of them, so an
            # unconditional line here is ~1,440 a day reporting that nothing
            # happened -- the same noise the purge avoids by only notifying on
            # a run that did something, and cron_notify by staying silent on
            # success. A log nobody reads fails at the one job it has.
            if processed:
                status("No more pending jobs")
            break

        keep_draining = run_job(cur, job, base_url, args.log_dir, status)
        processed += 1
        if not keep_draining:
            status("Job requeued for retry; stopping this drain tick")
            break

    # Same reasoning: an idle tick leaves the log untouched, so what is in it
    # is always a job that actually ran.
    if processed:
        status(f"FINISHED drain_process_queue ({processed} job(s))")


# --------------------------------------------------
def run_write_canary(cur, args: Args, status) -> bool:
    """Confirm IRODS will take a write before any job is claimed

    Returns True to proceed (healthy, or nothing to do), False to hold.

    **Why here, between the lock and the claim.** mdr-process fetches,
    converts and BLASTs for most of a run before it pushes anything, so a
    write outage is otherwise discovered at the end of the most expensive part
    -- ~2h of gmx and blastp thrown away per ticket, repeatedly, for as long as
    the zone is down. Checking after the lock means this only runs on a tick
    that is actually about to work: a tick arriving while a 2h job is running
    exits at the flock and never reaches here, so the real rate is about one
    canary per ticket, not one per minute.

    **Only when there is work.** The queue is empty most minutes and a canary
    on an idle tick would be ~1,440 pointless 5 MiB writes a day, which is the
    noise this file avoids everywhere else.

    **Holding, not failing.** A failed canary leaves every job 'pending' and
    claims nothing, so no ticket is marked failed and no retry budget is spent
    for something that is not the ticket's fault. The scanner keeps banking
    new work meanwhile. That is the same mitigation as commenting out the cron
    line, applied automatically and released automatically.

    **Exit 75 rather than a Slack message of its own.** cron_notify.py already
    wraps this line and owns alert thresholds, repeat suppression and the
    recovery message; a non-zero exit escalates to #mdrepo-alerts after 3
    consecutive ticks, i.e. ~3 minutes, and says so with the tail of this
    output. A second notifier here would double-report and would need its own
    state machine to avoid flooding a multi-hour outage.
    """

    # Imported here rather than at module scope so that a broken or missing
    # python-irodsclient degrades to "the canary cannot run" instead of "the
    # drain cannot start". The drain not starting is a total processing outage;
    # this feature is not worth that risk.
    from irods_write_canary import run_canary

    cur.execute(
        "select count(*) from md_process_job where status = 'pending' "
        "and server = %s",
        (args.server,),
    )
    pending = cur.fetchone()[0]
    if not pending:
        return True

    result = run_canary(
        server=args.server,
        irods_env=args.irods_env,
        timeout=args.canary_timeout,
        status=status,
    )

    if result.ok:
        status(f"IRODS write canary OK in {result.elapsed:.1f}s")
        return True

    # Unconditional, not status(): this is the whole point of the check, and
    # cron_notify quotes the tail of this output into the Slack alert.
    print(
        f"{stamp()} IRODS write canary FAILED after {result.elapsed:.1f}s: "
        f"{result.detail} -- holding {pending} pending job(s) for "
        f"{args.server}, claiming nothing",
        flush=True,
    )
    return False


# --------------------------------------------------
def load_env() -> None:
    """Load .env (optional dependency, mirrors check_new_simulations.py)

    Names the .env beside this file rather than leaning on bare load_dotenv(),
    which resolves from the *calling file* (find_dotenv defaults to
    usecwd=False) and therefore already works from any cwd. This changes no
    behavior today; it stops that subtlety from being load-bearing when the
    cron line drops its "cd", and matches purge_processed_landings.py.
    """

    try:
        from dotenv import load_dotenv

        load_dotenv(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        )
    except ImportError:
        pass


# --------------------------------------------------
def acquire_lock(path: str):
    """Take a non-blocking exclusive flock; return the fd, or None if held"""

    fd = open(path, "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EAGAIN):
            fd.close()
            return None
        raise
    return (
        fd  # keep the fd open (and thus the lock held) for the process life
    )


# --------------------------------------------------
def claim_job(cur, server: str):
    """Atomically claim the oldest pending job, or None if the queue is empty"""

    # FOR UPDATE SKIP LOCKED lets multiple workers coexist without contention.
    #
    # finished_at is null for a job that has never run, and is set by
    # requeue_for_retry to the moment the last attempt ended -- so the second
    # clause is "this retry has waited long enough". Skipping a backed-off row
    # also means a ticket stuck on a transient stops monopolising the queue
    # head: order by created_at would otherwise re-offer it ahead of every
    # newer ticket, every tick, for as long as it kept failing.
    cur.execute(
        f"""
        update md_process_job
        set    status = 'running', started_at = now()
        where  id = (
            select id
            from   md_process_job
            where  status = 'pending' and server = %s
              and  (finished_at is null or {RETRY_ELIGIBLE_AT_SQL} <= now())
            order  by created_at
            for update skip locked
            limit  1
        )
        returning id, ticket_id, server, num_attempts
        """,
        (server,),
    )
    return cur.fetchone()


# --------------------------------------------------
def run_job(cur, job, base_url: str, log_dir: str, status) -> bool:
    """Run "mdr-process ticket" for one claimed job and record the outcome.

    Returns False if the job was requeued for retry (the caller should stop
    draining this tick so the retry isn't reclaimed immediately), True
    otherwise.
    """

    ticket_id = job["ticket_id"]
    server = job["server"]

    os.makedirs(log_dir, exist_ok=True)
    # No server in the filename: log_dir is already TICKET_LOG_ROOT/<server>, so
    # the directory is what keeps prod and staging apart. Ticket IDs are
    # per-database and can collide across servers, which is why that separation
    # has to exist somewhere -- it just does not need to be in both places.
    log_file = os.path.join(log_dir, f"ticket-{ticket_id}.log")

    # Record the path now, not in the terminal update. The column existed from
    # the start but nothing ever wrote it, so every row read null and the log
    # could only be found by reconstructing the path by hand -- which stopped
    # working the moment these files moved. Writing it here means a job KILLED
    # at PROCESS_TIMEOUT, or one that dies before finish_failure runs, still
    # says where its log is; the terminal updates would leave exactly those
    # rows blank.
    cur.execute(
        "update md_process_job set log_file = %s where id = %s",
        (log_file, job["id"]),
    )

    # "-l debug" writes the log to --log-file, leaving the failure on stderr
    #
    # --num-threads 4 is a STOPGAP for the IRODS connection count, added
    # 2026-08-06. It is a global flag, so it must precede "ticket".
    #
    # mdr-process sizes its rayon pool from num_cpus, which is 32 here, and
    # runs one landing per thread end to end -- including the push, where each
    # push_sim_files.py opens its own main IRODS session plus --threads (4)
    # clones, about 10 TCP connections apiece. 32 landings x ~10 was ~320
    # connections to CyVerse from this host alone. On 2026-08-06 ticket 2019
    # ran that way for 3h41m and every one of its 161 pushes failed: not a
    # congestion problem that resolves itself, a congestion collapse. It left
    # 2,576 zero-byte objects and no successful upload.
    #
    # 4 landings x ~10 is ~40 connections, which is a budget CyVerse has never
    # objected to.
    #
    # --blast-num-threads 8 pays back most of what the cap costs. That flag is
    # threads WITHIN each blastp (-num_threads), orthogonal to the pool, so
    # 4 x 8 = 32 keeps every core busy on BLAST where 4 x 2 would leave 24
    # idle. It does not fully compensate -- blastp-fast is sublinear in
    # threads -- and trajectory conversion has no equivalent knob, since gmx is
    # driven by cpptraj_gmx_traj_manipulation.py and picks its own thread
    # count. Expect that stage to be the one that gets slower.
    #
    # The real fix is a semaphore around run_push in mdr-process, gating only
    # the IRODS step so the CPU stages stay full-width. When that ships, drop
    # both flags from here rather than leaving two throttles fighting.
    cmd = [
        "mdr-process",
        "-l",
        "debug",
        "--log-file",
        log_file,
        "--num-threads",
        "4",
        "ticket",
        "--ticket-id",
        str(ticket_id),
        "--server",
        server,
        "--blast-num-threads",
        "8",
    ]
    status(f"Job {job['id']} (ticket {ticket_id}): running {' '.join(cmd)}")

    # start_new_session puts mdr-process in its own process group, so a timeout
    # can signal the whole tree. Without it, killing the group would signal this
    # worker too, and killing only the child would orphan gocmd/gmx/blastp --
    # which is what subprocess.run's own timeout does.
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except FileNotFoundError:
        finish_failure(
            cur,
            job,
            None,
            "mdr-process not found",
            base_url,
            log_file,
            status,
            summary="mdr-process not found on PATH.",
        )
        return True

    timed_out = False
    try:
        out, err = proc.communicate(timeout=PROCESS_TIMEOUT)
    except subprocess.TimeoutExpired:
        timed_out = True
        signals = kill_process_group(proc.pid, status)
        # The pipes are still open on any survivor; collect what was written.
        try:
            out, err = proc.communicate(timeout=KILL_GRACE)
        except subprocess.TimeoutExpired:
            out, err = "", ""

    if timed_out:
        limit = format_hm(timedelta(seconds=PROCESS_TIMEOUT))
        detail = (
            f"KILLED for exceeding the {limit} time limit "
            f"(PROCESS_TIMEOUT={PROCESS_TIMEOUT}s). "
            f"Sent {signals} to the process group, so mdr-process and any "
            f"gocmd/gmx/blastp children it started were terminated. "
            f"Whatever it was doing was left unfinished and needs a human."
        )
        if log_tail := tail_file(log_file):
            detail += (
                f"\n\nLast {ERROR_LINES} lines of debug log:\n{log_tail}"
            )

        finish_failure(
            cur,
            job,
            None,
            detail,
            base_url,
            log_file,
            status,
            killed=True,
            # Worth one line in the channel rather than a click: a killed job
            # may have left half-written state, which changes what a human does
            # next. The rest of the explanation is in last_error.
            summary=(
                f"Exceeded the {limit} time limit and was terminated; "
                f"it may have left half-written state."
            ),
        )
        return True

    if proc.returncode == 0:
        finish_success(cur, job, base_url, status)
        return True

    err = (err or out or "").strip()
    detail = err or "no error output"
    if log_tail := tail_file(log_file):
        detail += f"\n\nLast {ERROR_LINES} lines of debug log:\n{log_tail}"

    if (
        is_retryable_irods_error(detail)
        and job["num_attempts"] < MAX_RETRY_ATTEMPTS
    ):
        requeue_for_retry(cur, job, proc.returncode, detail, status)
        return False

    finish_failure(
        cur, job, proc.returncode, detail, base_url, log_file, status
    )
    return True


# --------------------------------------------------
def kill_process_group(pid: int, status) -> str:
    """Signal a whole process group dead, escalating SIGTERM -> SIGKILL

    Returns a description of what was actually sent, for the failure notice.

    The group is the point: mdr-process shells out to gocmd, gmx, blastp and
    python helpers, and signalling only the direct child leaves those running as
    orphans -- still holding CPU, RAM and IRODS connections while the queue
    moves on. This is safe only because the child was started with
    start_new_session; in this worker's own group it would kill the worker.
    """

    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return "nothing (process had already exited)"

    sent = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not live_group_members(pgid):
            break

        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break

        sent.append(sig.name)
        status(f"sent {sig.name} to process group {pgid}")

        deadline = time.monotonic() + KILL_GRACE
        while time.monotonic() < deadline:
            time.sleep(0.2)
            if not live_group_members(pgid):
                break

    if not sent:
        return "nothing (group had already exited)"

    if remaining := live_group_members(pgid):
        return f"{' then '.join(sent)} (pids {remaining} survived)"

    return " then ".join(sent)


# --------------------------------------------------
def live_group_members(pgid: int) -> list:
    """PIDs in this process group that have not exited

    Zombies are excluded deliberately. A killed child stays a zombie until its
    parent reaps it, and kill(pid, 0) succeeds on a zombie -- so testing
    liveness that way never sees the group go away, which would burn the whole
    grace period and escalate to SIGKILL every time.
    """

    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue

        try:
            # "pid (comm) state ppid pgrp ..." -- comm can contain spaces and
            # parens, so split after the last ") ".
            with open(f"/proc/{entry}/stat") as fh:
                fields = fh.read().rsplit(") ", 1)[1].split()
            state, this_pgid = fields[0], int(fields[2])
        except (OSError, IndexError, ValueError):
            continue  # exited while we looked, or not readable

        if this_pgid == pgid and state != "Z":
            members.append(int(entry))

    return members


# --------------------------------------------------
def format_hm(elapsed: Optional[timedelta]) -> Optional[str]:
    """Render a duration as hours and minutes, or None if it is unknown

    Postgres does the subtraction, so this only formats. Anything under a
    minute becomes "<1m" rather than "0m", which would read as instant.
    """

    if elapsed is None:
        return None

    total = int(elapsed.total_seconds())
    if total < 60:
        return "<1m"

    hours, minutes = divmod(total // 60, 60)

    return f"{hours}h {minutes}m" if hours else f"{minutes}m"


# --------------------------------------------------
def finish_success(cur, job, base_url: str, status) -> None:
    """Mark a job succeeded and post a Slack notice"""

    ticket_id = job["ticket_id"]
    # Let Postgres subtract the two timestamps it just wrote: the elapsed time
    # then comes from one clock, and no second query can see a torn state.
    # started_at is null only if a job somehow finished without being claimed,
    # so the duration is omitted rather than faked.
    cur.execute(
        """
        update md_process_job
        set    status = 'succeeded', exit_code = 0, finished_at = now()
        where  id = %s
        returning finished_at - started_at as elapsed
        """,
        (job["id"],),
    )
    row = cur.fetchone()
    took = format_hm(row["elapsed"] if row else None)

    msg = f"Ticket {ticket_id} processing SUCCEEDED"
    if took:
        msg += f" in {took}"

    status(
        f"Job {job['id']} (ticket {ticket_id}) SUCCEEDED"
        + (f" in {took}" if took else "")
    )
    send_slack_message(msg, base_url)


# --------------------------------------------------
def is_retryable_irods_error(detail: str) -> bool:
    """True if the failure detail looks like a transient iRODS connection issue

    Two distinct code paths in fetch_uploads.py can surface this:
      - It shells out to the "gocmd" binary for each file download (the
        per-file retry loop in main(), plus the completed.json fallback); when
        iRODS itself is unreachable, gocmd writes its own (ANSI-colored)
        message to stdout, which fetch_uploads.py then re-raises via
        "sys.exit(f'Error running {cmd}: {out}')".
      - Its own iRODS session calls (e.g. session.collections.get) can raise
        python-irodsclient's NetworkException directly, which propagates as an
        uncaught traceback -- ending up on stderr with "NetworkException" in
        it.
    Either way, that text is what ends up here as the captured stderr/log tail.

    EXEC_CMD_ERROR (iRODS -344000) was added 2026-08-10. It arrives on the
    *read* side -- python-irodsclient raising it out of read_file() during
    _download, and gocmd printing it as
    'iRODS Error (code: \'-344000\', message: "EXEC_CMD_ERROR")' -- so both
    spellings are covered by the one lowercased substring. Ticket 2042 hit it
    48 seconds after ticket 2041 finished a complete run, and the scanner
    probed iRODS throughout without an error, so it is transient rather than a
    property of the ticket. It was terminal before this: the job went straight
    to 'failed' with num_attempts = 0 and nothing would ever pick it up again.
    The cost of being wrong is bounded and small -- this fires during the fetch,
    before any BLAST or gmx work, so a genuinely broken ticket burns five
    sub-minute attempts and then goes terminal as it does today.
    """

    lowered = detail.lower()
    return (
        "failed to establish a connection to irods server" in lowered
        or "networkexception" in lowered
        or "exec_cmd_error" in lowered
    )


# --------------------------------------------------
def requeue_for_retry(
    cur, job, exit_code: Optional[int], detail: str, status
) -> None:
    """Reset a retryable-failure job back to 'pending' and bump num_attempts

    fetch_uploads.py is the first thing "mdr-process ticket" runs, before any
    database writes or file processing, so it's safe to requeue and re-run the
    whole ticket from scratch (unlike other failures, which need --force and a
    human's judgment).
    """

    ticket_id = job["ticket_id"]
    next_attempt = job["num_attempts"] + 1

    # finished_at = now() rather than null, which is what paces the retry.
    #
    # It IS an overload -- on a 'pending' row this means "when the previous
    # attempt ended", not "when the job finished" -- and it is deliberate: a
    # dedicated retry_after column would be cleaner but needs a migration, and
    # finished_at is unambiguous here because nothing else ever sets it on a
    # pending row (finish_success and finish_failure both leave a terminal
    # status). started_at stays null, so "is it running" is still readable.
    #
    # RETURNING computes the next eligible time with the same expression
    # claim_job filters on, and RETURNING sees post-update values, so the line
    # logged below is the queue's actual decision rather than a restatement of
    # it.
    cur.execute(
        f"""
        update md_process_job
        set    status = 'pending', num_attempts = %s, exit_code = %s,
               last_error = %s, started_at = null, finished_at = now()
        where  id = %s
        returning {RETRY_ELIGIBLE_AT_SQL} as eligible_at
        """,
        (next_attempt, exit_code, detail, job["id"]),
    )

    row = cur.fetchone()
    eligible_at = row["eligible_at"] if row else None
    when = (
        f"; next attempt not before {eligible_at:%Y-%m-%dT%H:%M:%SZ}"
        if eligible_at
        else ""
    )

    status(
        f"Job {job['id']} (ticket {ticket_id}) hit a retryable iRODS connection "
        f"error (attempt {next_attempt}/{MAX_RETRY_ATTEMPTS}); requeued{when}"
    )


# --------------------------------------------------
def finish_failure(
    cur,
    job,
    exit_code: Optional[int],
    detail: str,
    base_url: str,
    log_file: str,
    status,
    killed: bool = False,
    summary: str = "",
) -> None:
    """Mark a job failed (terminal, no retry) and post a Slack notice for a human

    `killed` says the worker stopped the job itself for running too long, rather
    than the job failing on its own. The notice leads with that, because the two
    need different responses: a KILLED job may have left half-written state
    behind, where a FAILED one stopped where mdr-process chose to.

    `detail` is the full text -- mdr-process's own error plus the tail of the
    debug log -- and it still goes to `last_error`, which is what the admin page
    renders and what is worth having in the database.

    `summary` is the at-most-one-line version for Slack, and is usually empty.
    The Slack notice deliberately carries NO debug output (changed 2026-08-11 at
    Ken's request): it links to the job in the admin UI and names the log file
    instead. A twenty-line traceback in a chat channel is unreadable, pushes
    other alerts off the screen, and duplicates what the admin page shows
    better. The alert's job is to say which ticket broke and roughly why -- the
    diagnosis lives one click away.
    """

    ticket_id = job["ticket_id"]
    # Same RETURNING trick as finish_success: how long it ran before failing is
    # triage information -- a job that died in seconds points somewhere quite
    # different from one that burned four hours first.
    cur.execute(
        """
        update md_process_job
        set    status = 'failed', exit_code = %s, last_error = %s, finished_at = now()
        where  id = %s
        returning finished_at - started_at as elapsed
        """,
        (exit_code, detail, job["id"]),
    )
    row = cur.fetchone()
    took = format_hm(row["elapsed"] if row else None)
    after = f" after {took}" if took else ""

    verb = "KILLED (exceeded time limit)" if killed else "FAILED"
    # The log line keeps the full detail: it goes to a file, not a chat channel.
    status(f"Job {job['id']} (ticket {ticket_id}) {verb}{after}: {detail}")
    exit_note = "" if killed or exit_code is None else f" (exit {exit_code})"

    # Route confirmed against the built Elm bundle, which routes
    # ["admin","process-job","view",<id>] -- not guessed from the module name.
    job_url = f"{base_url}/admin/process-job/view/{job['id']}"
    lines = [f"Ticket {ticket_id} processing {verb}{exit_note}{after}"]
    if summary:
        lines.append(summary)
    lines.append(f"Details: {job_url}")
    lines.append(f"Debug log: {log_file}")
    send_slack_message("\n".join(lines), base_url)


# --------------------------------------------------
def tail_file(path: str, num_lines: int = ERROR_LINES) -> str:
    """Last "num_lines" lines of a file, empty string if unreadable"""

    try:
        with open(path) as fh:
            return "".join(fh.readlines()[-num_lines:]).strip()
    except OSError:
        return ""


# --------------------------------------------------
if __name__ == "__main__":
    main()
