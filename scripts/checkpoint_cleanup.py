"""Post-training checkpoint retention using the trainer's selection policy."""

from pathlib import Path

from rna_lm_common import checkpoint_sidecar_path


def require_checkpoint(path):
    if path is None:
        raise RuntimeError("Training did not produce a selected checkpoint")
    for artifact in (Path(path), checkpoint_sidecar_path(path)):
        if not artifact.is_file():
            raise FileNotFoundError(f"Selected checkpoint artifact is missing: {artifact}")


def cleanup_checkpoints(stage_results, should_update_best, protected_paths=()):
    """Keep top-3 per stage/split, replaying epoch order with the save policy.

    AUC tolerance is not a transitive sort order. Repeated chronological
    selection preserves the exact winner chosen during training.
    Only checkpoints written by this invocation are eligible for deletion.
    """
    protected = {Path(p).resolve() for p in protected_paths if p is not None}
    for result in stage_results:
        for key in ("best_valid", "best_extra"):
            record = result.get(key)
            if record:
                require_checkpoint(record["best_ckpt"])
                protected.add(Path(record["best_ckpt"]).resolve())
        require_checkpoint(result["best_ckpt"])
        protected.add(Path(result["best_ckpt"]).resolve())

    delete_paths = []
    for result in stage_results:
        for candidates in result["checkpoint_candidates"].values():
            remaining = list(candidates)
            retained = {Path(c["path"]).resolve() for c in remaining} & protected
            while remaining and len(retained) < 3:
                record = {"best_ckpt": None, "best_AUC": float("-inf"),
                          "best_loss": float("inf")}
                winner = None
                for candidate in remaining:
                    if Path(candidate["path"]).resolve() in retained:
                        continue
                    if should_update_best(record, candidate["metrics"])[0]:
                        winner = candidate
                        record.update(best_ckpt=candidate["path"],
                                      best_AUC=candidate["metrics"]["rocauc"],
                                      best_loss=candidate["metrics"]["loss"])
                if winner is None:
                    break
                retained.add(Path(winner["path"]).resolve())
                remaining.remove(winner)
            for candidate in candidates:
                path = Path(candidate["path"])
                if path.resolve() not in retained:
                    delete_paths.append(path)

    # Validate all retained artifacts before performing any deletion.
    deleted = set(path.resolve() for path in delete_paths)
    for result in stage_results:
        for candidates in result["checkpoint_candidates"].values():
            for candidate in candidates:
                if Path(candidate["path"]).resolve() not in deleted:
                    require_checkpoint(candidate["path"])
    for path in delete_paths:
        path.unlink()
        checkpoint_sidecar_path(path).unlink(missing_ok=True)
    return [str(path) for path in delete_paths]
