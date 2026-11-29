"""Explicit MUTE project-root and path handling."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_project_root(value=None) -> Path:
    """Resolve an explicit project root; never infer one from the cwd."""
    raw = value or os.environ.get("MUTE_ROOT")
    if not raw:
        raise ValueError(
            "MUTE project root is required. Pass --project_root PATH or set "
            "MUTE_ROOT for this invocation."
        )
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MUTE project root does not exist: {root}")
    return root


def resolve_path(value, root: Path) -> Path:
    """Resolve a user/config path relative to the explicit project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def project_relative(value, root: Path) -> str:
    """Return a portable path when value is inside root, else an absolute path."""
    path = Path(value).expanduser().resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def validate_project_layout(root: Path) -> None:
    required = (root / "scripts", root / "configs")
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Invalid MUTE project root; missing directories: " + ", ".join(missing)
        )
