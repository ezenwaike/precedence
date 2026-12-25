"""Tests for scripts/reproduce.sh's argument checks: each bad call stops before installing or
running anything, so these never start uv or make."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "reproduce.sh"


def run(*args: str, script: Path = SCRIPT) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True)


def test_unknown_option_prints_usage():
    out = run("--bogus")
    assert out.returncode == 2
    assert "usage: scripts/reproduce.sh" in out.stderr


def test_bundle_option_needs_a_file_name():
    out = run("--from-bundle")
    assert out.returncode == 2
    assert "usage" in out.stderr


def test_missing_bundle_fails_clearly(tmp_path):
    out = run("--from-bundle", str(tmp_path / "nope.tar.gz"))
    assert out.returncode == 1
    assert "no such file" in out.stderr


def test_bundle_refused_when_results_already_hold_outputs(tmp_path):
    # A copy of the script in a fake repo whose results/ already holds a scored run.
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts" / "reproduce.sh"
    shutil.copy(SCRIPT, script)
    (tmp_path / "results" / "some-run").mkdir(parents=True)
    (tmp_path / "results" / "some-run" / "metrics.json").write_text("{}")
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"")
    out = run("--from-bundle", str(bundle), script=script)
    assert out.returncode == 1
    assert "fresh clone" in out.stderr
