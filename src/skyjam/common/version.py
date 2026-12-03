"""Which commit is running, so every build and every model can name its code."""

from __future__ import annotations

import os
import subprocess

# GitHub Actions sets the first, Railway the second on repo-connected deploys,
# and the third is set by hand for `railway up` deploys (see README).
_SHA_VARIABLES = ("GITHUB_SHA", "RAILWAY_GIT_COMMIT_SHA", "SKYJAM_GIT_SHA")


def code_sha() -> str:
    """Commit sha from the environment, else from the local checkout."""
    for name in _SHA_VARIABLES:
        sha = os.environ.get(name)
        if sha:
            return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()
