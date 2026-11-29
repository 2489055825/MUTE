"""Runtime configuration loading and reproducibility snapshots."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

from project_root import project_relative, resolve_path


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _flag_was_passed(name: str, argv=None) -> bool:
    argv = list(sys.argv[1:] if argv is None else argv)
    return any(
        token == f"--{name}"
        or token.startswith(f"--{name}=")
        or token == f"--no_{name}"
        for token in argv
    )


def apply_json_defaults(args, config: dict, argv=None):
    """Apply JSON defaults only when a corresponding CLI flag was omitted."""
    defaults = config.get("defaults", config)
    unknown = sorted(name for name in defaults if not hasattr(args, name))
    if unknown:
        raise ValueError("unknown or removed JSON default parameters: " + ", ".join(unknown))
    for name, value in defaults.items():
        if not _flag_was_passed(name, argv):
            setattr(args, name, value)
    return args


def resolve_argument_paths(args, root: Path):
    path_fields = (
        "path", "output_dir", "resume", "fp_npz",
        "overhang_feature_bank", "rna_lm_root",
        "env_config", "formal_config", "project_root",
    )
    for name in path_fields:
        value = getattr(args, name, None)
        if value:
            setattr(args, name, resolve_path(value, root))
    args.project_root = root
    return args


def _jsonable(value, root: Path):
    if isinstance(value, Path):
        return project_relative(value, root)
    if isinstance(value, dict):
        return {str(k): _jsonable(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, root) for v in value]
    return value


def write_resolved_config(run_dir: Path, args, source_config: Path, argv=None):
    root = Path(args.project_root).resolve()
    resolved = _jsonable(vars(args), root)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    portable_argv = [
        project_relative(token, root)
        if isinstance(token, str) and token.startswith(str(root))
        else token
        for token in raw_argv
    ]
    payload = {
        "schema_version": 1,
        "project": "MUTE",
        "formal_config": project_relative(source_config, root),
        "argv": portable_argv,
        "resolved": resolved,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (run_dir / "config_sources.json").open("w", encoding="utf-8") as handle:
        sources = [Path(source_config)] + sorted((root / "scripts").glob("*.py"))
        json.dump(
            {
                "precedence": ["formal_json_defaults", "explicit_cli_values"],
                "formal_config": project_relative(source_config, root),
                "project_root": ".",
                "source_sha256": {
                    project_relative(path, root): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sources
                },
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
