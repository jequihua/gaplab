"""Repository path helpers."""

from __future__ import annotations

from pathlib import Path


def code_workspace_root() -> Path:
    """Return the root of the code workspace."""

    return Path(__file__).resolve().parents[3]
