"""Tests for scripts/stop_pod.sh with curl replaced: the right request for this pod, the key
read from its file, and a clear failure when the pod ID or the key is missing."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "stop_pod.sh"


def run(tmp_path: Path, **env: str) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    curl = bin_dir / "curl"
    # The fake curl records each argument on its own line, and what it reads on stdin.
    curl.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path / "args"}\ncat > {tmp_path / "stdin"}\n'
    )
    curl.chmod(0o755)
    base = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "RUNPOD_KEY_FILE": str(tmp_path / "key")}
    full = {k: v for k, v in os.environ.items() if k != "RUNPOD_POD_ID"} | base | env
    return subprocess.run(["sh", str(SCRIPT)], env=full, capture_output=True, text=True)


def test_terminates_this_pod_with_the_key_from_its_file(tmp_path):
    (tmp_path / "key").write_text("secret-key\n")
    out = run(tmp_path, RUNPOD_POD_ID="pod123")
    assert out.returncode == 0, out.stderr
    args = (tmp_path / "args").read_text().splitlines()
    body = json.loads(args[args.index("-d") + 1])  # the request body is valid JSON
    assert body == {"query": 'mutation { podTerminate(input: {podId: "pod123"}) }'}
    assert "--config" in args and args[args.index("--config") + 1] == "-"
    assert not any("secret-key" in a for a in args)  # never in the process list
    stdin = (tmp_path / "stdin").read_text()
    assert stdin == 'url = "https://api.runpod.io/graphql?api_key=secret-key"\n'


def test_fails_without_a_pod_id(tmp_path):
    (tmp_path / "key").write_text("secret-key\n")
    out = run(tmp_path)
    assert out.returncode != 0
    assert "RUNPOD_POD_ID" in out.stderr
    assert not (tmp_path / "args").exists()  # nothing was sent


def test_fails_without_a_key(tmp_path):
    out = run(tmp_path, RUNPOD_POD_ID="pod123")
    assert out.returncode != 0
    assert "no API key" in out.stderr
    assert not (tmp_path / "args").exists()
