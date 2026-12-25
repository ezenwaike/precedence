"""Tests for scripts/reproduce.sh's argument and bundle checks: each bad call stops before
installing or running anything (a tampered bundle included), so these never start uv or make."""

from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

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


def fake_repo(tmp_path: Path) -> Path:
    """A copy of the script in an otherwise empty repo folder; returns the script."""
    (tmp_path / "repo" / "scripts").mkdir(parents=True)
    script = tmp_path / "repo" / "scripts" / "reproduce.sh"
    shutil.copy(SCRIPT, script)
    return script


def make_bundle(path: Path, files: dict[str, str], links: dict[str, str] | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return path


GOOD = {"results/run/test_id.jsonl": "{}\n", "runs/run/log_history.json": "[]"}


@pytest.mark.parametrize(
    ("files", "links", "message"),
    [
        (GOOD | {"Makefile": "eval:\n\ttouch pwned\n"}, None, "not a saved result"),
        (GOOD | {"eval/run_eval.py": "print(1)"}, None, "not a saved result"),
        (GOOD | {"results/run/evil.sh": "rm -rf ~"}, None, "not a saved result"),
        (GOOD | {"results/.git/config": "[core]"}, None, "hidden file or folder"),
        (GOOD | {"results/a;b/test_id.jsonl": "{}"}, None, "unexpected name"),
        (GOOD, {"results/link": "../../Makefile"}, "link or special file"),
        ({"runs/run/log_history.json": "[]"}, None, "no results/ folder"),
    ],
)
def test_tampered_bundle_is_refused_before_anything_runs(tmp_path, files, links, message):
    script = fake_repo(tmp_path)
    bundle = make_bundle(tmp_path / "bundle.tar.gz", files, links)
    out = run("--from-bundle", str(bundle), script=script)
    assert out.returncode == 1
    assert message in out.stderr
    assert sorted(p.name for p in (tmp_path / "repo").iterdir()) == ["scripts"]  # untouched


def test_well_formed_bundle_that_is_not_the_published_one_is_refused(tmp_path):
    script = fake_repo(tmp_path)
    bundle = make_bundle(tmp_path / "bundle.tar.gz", GOOD)
    out = run("--from-bundle", str(bundle), script=script)
    assert out.returncode == 1
    assert "not the published bundle" in out.stderr
    assert sorted(p.name for p in (tmp_path / "repo").iterdir()) == ["scripts"]  # untouched


def test_published_bundle_checksum_is_pinned():
    # One full SHA-256: a truncated or mistyped pin would refuse even the real bundle.
    lines = [x for x in SCRIPT.read_text().splitlines() if x.startswith("BUNDLE_SHA256=")]
    assert len(lines) == 1
    value = lines[0].split("=", 1)[1]
    assert len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def test_bundle_refused_when_results_already_hold_outputs(tmp_path):
    # The script in a fake repo whose results/ already holds a scored run.
    script = fake_repo(tmp_path)
    tmp_path = tmp_path / "repo"
    (tmp_path / "results" / "some-run").mkdir(parents=True)
    (tmp_path / "results" / "some-run" / "metrics.json").write_text("{}")
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"")
    out = run("--from-bundle", str(bundle), script=script)
    assert out.returncode == 1
    assert "fresh clone" in out.stderr
