"""Environment checkpoint checks for the formal MUTE branch."""

from model import ENV_MODE_LOGIT, normalize_env_mode


ENV_PREFIX = "environment_logit_branch."


def checkpoint_has_environment(state):
    return any(key.startswith(ENV_PREFIX) for key in state)


def validate_env_checkpoint(
    state,
    missing=None,
    use_env=False,
    env_mode=ENV_MODE_LOGIT,
    ckpt_path=None,
    allow_missing_env=False,
    required_prefixes=None,
    use_env_time=False,
    missing_inputs=None,
):
    path = str(ckpt_path) if ckpt_path is not None else "<checkpoint>"
    selected_mode = normalize_env_mode(env_mode)
    has_env = checkpoint_has_environment(state)
    has_missing = f"{ENV_PREFIX}missing_schema_version" in state
    if has_missing and int(state[f"{ENV_PREFIX}missing_schema_version"]) != 3:
        raise RuntimeError(f"{path} has an unsupported environment missing-input schema")
    if has_env and missing_inputs is not None and has_missing != bool(missing_inputs):
        raise RuntimeError(f"{path} environment missing-input schema does not match; retrain the environment branch")
    has_time = f"{ENV_PREFIX}time_emb.weight" in state
    if has_time and (not use_env or not use_env_time):
        raise RuntimeError(
            f"{path} is time-aware; enable use_env and use_env_time for loading it"
        )
    if not use_env:
        return
    if has_env and has_time != bool(use_env_time):
        raise RuntimeError(f"{path} time-conditioning does not match the model")
    if not has_env and not allow_missing_env:
        raise RuntimeError(f"{path} has no formal environment branch parameters")
    if missing is not None and not allow_missing_env:
        prefixes = tuple(required_prefixes or (ENV_PREFIX,))
        missing_env = [key for key in missing if key.startswith(prefixes)]
        if missing_env:
            raise RuntimeError(
                f"{path} is missing environment weights: {', '.join(missing_env[:4])}"
            )
