"""Tests for scripts/gpu_session.sh, the auto-shutdown timer that keeps GPU costs bounded.

STOP_CMD is replaced by a command that writes a file, and the timer polls every 0.1 s, so
each test takes a second or two.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "gpu_session.sh"
ONE_SECOND_IN_HOURS = "0.0003"  # 1.08 s


@pytest.fixture
def env(tmp_path):
    env = os.environ | {
        "STATE_DIR": str(tmp_path / "state"),
        "STOP_CMD": f"touch {tmp_path / 'stopped'}",
        "POLL_SEC": "0.1",
    }
    env.pop("RUNPOD_POD_ID", None)
    yield env
    subprocess.run(["bash", str(SCRIPT), "cancel"], env=env, capture_output=True)


def session(env, *args, **extra) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], env=env | extra, capture_output=True, text=True, timeout=30
    )


def wait_for(path: Path, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if path.exists():
            return True
        time.sleep(0.05)
    return path.exists()


def test_run_passes_the_exit_code_and_stops_after_the_grace_period(env, tmp_path):
    result = session(env, "run", "1", "--", "bash", "-c", "exit 3", GRACE_MIN="0.02")
    assert result.returncode == 3
    assert not (tmp_path / "stopped").exists()  # the grace period has only just started
    assert wait_for(tmp_path / "stopped", 10)


def test_hours_cap_stops_a_command_that_runs_too_long(env, tmp_path):
    session(env, "run", ONE_SECOND_IN_HOURS, "--", "sleep", "3", GRACE_MIN="60")
    # The 1 s cap fires while `sleep 3` is still running, before the command returns.
    assert (tmp_path / "stopped").exists()


def test_cancel_disarms_the_timer(env, tmp_path):
    assert session(env, "arm", ONE_SECOND_IN_HOURS).returncode == 0
    assert "stops in" in session(env, "status").stdout
    session(env, "cancel")
    assert "no timer" in session(env, "status").stdout
    time.sleep(2)
    assert not (tmp_path / "stopped").exists()


def test_bad_arguments_are_refused(env):
    assert session(env, "run", "abc", "--", "true").returncode == 2
    assert session(env, "run", "0", "--", "true").returncode == 2
    assert session(env, "run", "1", "true").returncode == 2  # missing --
    assert session(env, "bogus").returncode == 2
