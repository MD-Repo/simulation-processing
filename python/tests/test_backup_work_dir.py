"""Tests for backup_database.py's per-server work directory

Prod and staging share local file names and take separate locks, so on
2026-12-01 an overrunning prod backup deleted staging's dump mid-upload. Each
server now gets its own directory unless --work-dir says otherwise.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backup_database  # noqa: E402
from backup_database import DEFAULT_WORK_DIR, default_work_dir  # noqa: E402


def test_servers_get_different_directories():
    assert default_work_dir("prod") != default_work_dir("staging")
    assert default_work_dir("prod") == f"{DEFAULT_WORK_DIR}/prod"
    assert default_work_dir("staging") == f"{DEFAULT_WORK_DIR}/staging"


@pytest.mark.parametrize("server", ["prod", "staging"])
def test_get_args_defaults_to_the_server_directory(monkeypatch, server):
    monkeypatch.setattr(
        sys, "argv", ["backup_database.py", "--server", server]
    )
    assert backup_database.get_args().work_dir == default_work_dir(server)


def test_explicit_work_dir_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backup_database.py",
            "--server",
            "staging",
            "--work-dir",
            str(tmp_path),
        ],
    )
    assert backup_database.get_args().work_dir == str(tmp_path)


def test_two_replicas_are_required_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["backup_database.py"])
    assert backup_database.get_args().single_replica_ok is False


def test_single_replica_ok_is_opt_in(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["backup_database.py", "--single-replica-ok"]
    )
    assert backup_database.get_args().single_replica_ok is True
