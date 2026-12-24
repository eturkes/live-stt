"""Suite start-up, every xdist worker included."""

import os
import subprocess
from pathlib import Path

import pytest

# A commit from a linked worktree hands its repository to the pre-commit hook (GIT_DIR,
# GIT_INDEX_FILE), and a fixture's `git init`, `add` or `commit` would then write there
# instead of into its own temporary tree: a "seed" commit on the branch, core.bare on.
for _name in subprocess.run(
    ["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, check=True
).stdout.split():
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def _full_power(monkeypatch):
    """The meter reads this laptop's power limit: a hot machine must not add log lines to a test."""
    monkeypatch.setattr("live_stt.POWER_LIMIT_FILE", Path("/nonexistent/power-limit"))
