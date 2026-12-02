"""Runs the documentation's examples (docs/examples/shell/*.sh and docs/examples/python/*.py), each in a
directory of its own that links every top-level entry of the repository, so that the commands run there as
at the repository root and write their outputs there. See docs/developer/documentation.md.

They take minutes together, so they run only with BREP_DOC_EXAMPLES=1, and only on Linux and macOS.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"
SKIP_ENTRIES = {".git", "out", "out_models", "site", ".pytest_cache", "__pycache__"}

pytestmark = [
    pytest.mark.skipif(os.environ.get("BREP_DOC_EXAMPLES") != "1",
                       reason="the documentation's examples run with BREP_DOC_EXAMPLES=1"),
    pytest.mark.skipif(sys.platform == "win32", reason="the examples are bash commands"),
]


def examples():
    return sorted(p.relative_to(EXAMPLES).as_posix()
                  for pattern in ("shell/*.sh", "python/*.py") for p in EXAMPLES.glob(pattern))


def directives(name):
    """The example's `# docs-example: ...` lines."""
    return re.findall(r"^#\s*docs-example:\s*(.+?)\s*$", (EXAMPLES / name).read_text(), re.M)


def run(name, workdir, done):
    if name in done:
        return
    for d in directives(name):
        if d.startswith("needs "):
            run(d[len("needs "):].strip(), workdir, done)
    path = EXAMPLES / name
    cmd = ["bash", "-e", str(path)] if path.suffix == ".sh" else [sys.executable, str(path)]
    # the scripts run `python`: the interpreter running the tests
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    assert result.returncode == 0, (f"{name} failed with exit code {result.returncode}\n"
                                    f"--- stdout\n{result.stdout[-5000:]}\n--- stderr\n{result.stderr[-5000:]}")
    done.add(name)


@pytest.mark.parametrize("name", examples())
def test_example(name, tmp_path):
    if any(d.startswith("not run") for d in directives(name)):
        pytest.skip(next(d for d in directives(name) if d.startswith("not run")))
    for entry in ROOT.iterdir():
        if entry.name not in SKIP_ENTRIES:
            (tmp_path / entry.name).symlink_to(entry)
    run(name, tmp_path, set())
