from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

from scripts.run_examples import (
    PYTHON_EXAMPLES,
    SERVICE_PYTHON_EXAMPLES,
    _example_arguments,
)

ROOT = Path(__file__).parents[1]
EXAMPLE_SCRIPTS = tuple(
    ROOT / path for path in PYTHON_EXAMPLES if path not in SERVICE_PYTHON_EXAMPLES
)


@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda path: path.stem)
def test_example_script_runs(script: Path) -> None:
    environment = os.environ.copy()
    environment.setdefault("JAX_PLATFORMS", "cpu")
    completed = subprocess.run(  # nosec B603  # nosemgrep
        [
            sys.executable,
            str(script.relative_to(ROOT)),
            *_example_arguments(script.stem),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip()
