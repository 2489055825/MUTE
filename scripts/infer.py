"""User-facing single-row or batch CSV inference for MUTE."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from environment_inputs import encode_environment, condition_status, serializable_environment_config
from feature_preparation import (RowError, add_feature_arguments, prepare_features,
                                 resolve_feature_args, write_rows)
from loader import load_env_config
from model import MUTEModel
from project_root import resolve_path
from rna_lm_common import (load_checkpoint_sidecar, sha256_file, write_json, validate_checkpoint_assets, load_formal_state_dict, MODEL_ARCHITECTURE)
from feature_contract import load_feature_reference, read_prepared_package, validate_chemical_table
from sequence_encoding import encode_sequence


DEFAULT_MODEL_SPLIT = "strict80"


def _registered_model_specs(root, split=DEFAULT_MODEL_SPLIT):
    registry_path = root / "configs/inference_models.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 2 or registry.get("project") != "MUTE":
        raise ValueError("unsupported MUTE inference model registry")
    if registry.get('status') == 'awaiting_training':
        raise ValueError('新权重待登记（awaiting_training）；不会从归档加载旧权重')
    if registry.get('status') != 'active':
        raise ValueError('推理模型登记缺少明确active状态')
    entry = registry.get("models", {}).get(split)
    if not isinstance(entry, dict):
        raise ValueError(f"no default inference model registered for {split}")
    model_type = entry["type"]
    if model_type == "ensemble":
        specs = entry.get("checkpoints")
        if not isinstance(specs, list) or len(specs) != 5 or entry.get("ensemble_size") != 5:
            raise ValueError(f"registered ensemble for {split} must contain exactly five checkpoints")
        if entry.get("aggregation") != "mean":
            raise ValueError("only mean checkpoint aggregation is supported")
    elif model_type == "single":
        specs = [entry]
    else:
        raise ValueError(f"unsupported registered model type: {model_type}")
    resolved = []
    seen = set()
    for spec in specs:
        if not isinstance(spec, dict) or not spec.get("checkpoint"):
            raise ValueError(f"registered model entry for {split} is incomplete")
        relative = Path(spec["checkpoint"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("registered checkpoint must use a path inside the MUTE project")
        checkpoint = resolve_path(relative, root)
        if checkpoint in seen:
            raise ValueError(f"registered ensemble contains a duplicate checkpoint: {checkpoint}")
        seen.add(checkpoint)
        for path, key in ((checkpoint, "checkpoint_sha256"),
                          (checkpoint.with_suffix(".json"), "sidecar_sha256")):
            if not path.is_file():
                raise FileNotFoundError(f"registered model artifact is missing: {path}; restore it or pass --checkpoint explicitly")
            if sha256_file(path) != spec.get(key):
                raise ValueError(f"registered model artifact checksum mismatch: {path}")
        sidecar = load_checkpoint_sidecar(checkpoint)
        if (sidecar or {}).get("environment_config", {}).get("environment_schema_version") != spec.get("environment_schema_version"):
            raise ValueError("registered model environment schema mismatch")
        resolved.append({"checkpoint": checkpoint, "spec": spec})
    return resolved


def default_checkpoints(root, split=DEFAULT_MODEL_SPLIT):
    """Return validated default checkpoint paths, including ensemble members."""
    return [item["checkpoint"] for item in _registered_model_specs(root, split)]


def default_checkpoint(root, split=DEFAULT_MODEL_SPLIT):
    """Return a single registered checkpoint for legacy callers."""
    checkpoints = default_checkpoints(root, split)
    if len(checkpoints) != 1:
        raise ValueError("registered default model is an ensemble; use default_checkpoints")
    return checkpoints[0]


class _EnsembleOverhangProxy:
    def __init__(self, models):
        self._models = models

    @property
    def modification_ecfp_table(self):
        return self._models[0].antisense_overhang_encoder.modification_ecfp_table

    @modification_ecfp_table.setter
    def modification_ecfp_table(self, value):
        for model in self._models:
            model.antisense_overhang_encoder.modification_ecfp_table = value


class MUTEEnsemble(torch.nn.Module):
    """Average inference probabilities; auxiliary branch outputs are not aggregated."""

    def __init__(self, models, checkpoints=None, aggregation="mean"):
        super().__init__()
        if not models:
            raise ValueError("a MUTE ensemble requires at least one model")
        if aggregation != "mean":
            raise ValueError("only mean checkpoint aggregation is supported")
        self.models = torch.nn.ModuleList(models)
        self.checkpoints = list(checkpoints or [])
        self.aggregation = aggregation
        capabilities = {(bool(model.use_env), bool(model.use_env_time)) for model in self.models}
        if len(capabilities) != 1:
            raise ValueError("ensemble checkpoints have incompatible environment capabilities")
        self.use_env, self.use_env_time = capabilities.pop()
        self.antisense_overhang_encoder = _EnsembleOverhangProxy(self.models)

    @property
    def environment_logit_branch(self):
        return getattr(self.models[0], "environment_logit_branch", None)

    def forward(self, *args, **kwargs):
        outputs = [model(*args, **kwargs) for model in self.models]
        probability_outputs = torch.stack([output[0] for output in outputs], dim=0).mean(dim=0)
        return probability_outputs, None, None, None, None


def _load_single_prediction_model(root, checkpoint, env_config=None, reference_split=DEFAULT_MODEL_SPLIT, device="cpu"):
    checkpoint = resolve_path(checkpoint, root)
    sidecar = load_checkpoint_sidecar(checkpoint)
    if sha256_file(checkpoint) != sidecar['checkpoint_sha256']:
        raise ValueError('checkpoint内容与侧车绑定不符')
    config = validate_checkpoint_assets(sidecar, root)
    if env_config is not None:
        requested = load_env_config(resolve_path(env_config, root), project_root=root)
        if serializable_environment_config(requested) != sidecar['environment_config']:
            raise ValueError('显式环境配置与训练侧车不符')
        config = requested
    required = ('use_td','use_sense_encoder','use_sense_fp','use_spot','use_as_overhang')
    if sidecar['fp_type'] != 'ecfp' or not all(sidecar[key] for key in required):
        raise ValueError('当前固定正式推理仅支持既有Full分子输入能力；不自动扩大到任意训练变体')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    has_environment = any(key.startswith('environment_logit_branch.') for key in state)
    if has_environment != sidecar['use_env']:
        raise ValueError('权重与侧车的环境分支能力不符')
    table = state['antisense_overhang_encoder.modification_ecfp_table']
    with np.load(resolve_path(sidecar['overhang_feature_bank'], root),allow_pickle=False) as bank:
        if not np.array_equal(table.cpu().numpy(), bank['modification_ecfp_table']):
            raise ValueError('权重中的overhang查找表与绑定bank不符')
    kwargs = dict(sidecar['model_parameters'])
    kwargs.update(sequence_encoding=sidecar['sequence_encoding'],use_td=sidecar['use_td'],
                  fp_input_dim=2048,fp_dim=sidecar['fp_dim'],sense_fp_input_dim=2048,sense_fp_dim=sidecar['fp_dim'],
                  use_sense_encoder=sidecar['use_sense_encoder'],overhang_ecfp_table=table,
                  overhang_dim=sidecar['overhang_dim'],spot_input_dim=8,spot_dim=sidecar['spot_dim'],
                  use_env=has_environment,use_env_time=sidecar['use_env_time'],env_missing_inputs=sidecar['env_missing_inputs'],
                  num_cell_type=config['num_cell_type'],num_concentration=config['num_concentration'],num_condition=config['num_condition'],
                  condition_id_scheme=config['condition_id_scheme'],condition_id_lookup=config['_condition_id_lookup'])
    model = MUTEModel(**kwargs)
    load_formal_state_dict(model,state)
    model.feature_reference = load_feature_reference(root,sidecar['feature_reference'],sidecar['feature_reference_sha256'])
    model.to(device).eval()
    return model,config,sidecar['env_missing_inputs']


def load_prediction_model(root, checkpoint=None, env_config=None, reference_split=DEFAULT_MODEL_SPLIT, device="cpu"):
    if checkpoint is None:
        specs = _registered_model_specs(root, reference_split)
        checkpoints = [item["checkpoint"] for item in specs]
    else:
        checkpoints = [resolve_path(checkpoint, root)]
    loaded = [_load_single_prediction_model(root, path, env_config, reference_split, device)
              for path in checkpoints]
    models = [item[0] for item in loaded]
    config = loaded[0][1]
    missing_inputs = loaded[0][2]
    if any(item[1] != config or item[2] != missing_inputs for item in loaded[1:]):
        raise ValueError("ensemble checkpoints do not share the same model environment configuration")
    if len(models) == 1:
        model = models[0]
        model.to(device).eval()
        return model, config, checkpoints[0], missing_inputs
    ensemble = MUTEEnsemble(models, checkpoints=checkpoints)
    ensemble.to(device).eval()
    return ensemble, config, checkpoints, missing_inputs


def row_environment(row, mode, model, config, missing_inputs):
    values = [str(row.get(key) or "").strip() for key in
              ("cell_type", "concentration", "time_of_administration")]
    enabled = mode != "average" and any(values)
    if not enabled:
        return False, (0, 0, 0.0, 0, 0, 0.0)
    try:
        encoded = encode_environment(*values, config)
    except ValueError as error:
        raise RowError("UNKNOWN_ENVIRONMENT", str(error)) from error
    if not model.use_env:
        raise RowError("CHECKPOINT_HAS_NO_ENVIRONMENT", "selected checkpoint only supports average prediction")
    if not missing_inputs and not (values[0] and values[1]):
        raise RowError("CHECKPOINT_RETRAIN_REQUIRED", "partial cell/concentration inputs require retraining with environment field dropout")
    if values[2] and not model.use_env_time:
        raise RowError("CHECKPOINT_HAS_NO_TIME", "selected checkpoint has no time conditioning")
    return True, encoded


def predict_prepared(prepared, output_dir, model, config, checkpoint, missing_inputs,
                     mode="auto", batch_size=16, device="cpu", *, project_root):
    members = list(model.models) if isinstance(model, MUTEEnsemble) else [model]
    reference = members[0].feature_reference
    if any(member.feature_reference['sha256'] != reference['sha256'] for member in members):
        raise ValueError('集成成员的特征规范不一致，禁止重绑定化学表')
    manifest,rows,fields,model_rows,data = read_prepared_package(prepared,reference,project_root=project_root)
    indices = data['input_indices'].tolist()
    arrays = {key:data[key] for key in ('td','antisense_fp','sense_fp','spot','overhang_base_ids','overhang_modification_ids','sirna_lm','mrna_lm') if key in data}
    fields = list(dict.fromkeys(fields + ['prediction_route','condition_status']))
    validate_chemical_table(data['modification_vocab'].tolist(),data['modification_ecfp_table'],
                           data['overhang_modification_ids'] if indices else np.empty((0,2),dtype=np.int64),reference)
    # 全部成员的规范验收均完成后才替换输入lookup；学习到的投影参数保持。
    model.antisense_overhang_encoder.modification_ecfp_table = torch.as_tensor(data['modification_ecfp_table'].copy(),dtype=torch.float32,device=device)
    groups = {False: [], True: []}
    environments = {}
    for local_index, input_index in enumerate(indices):
        row = rows[input_index]
        try:
            enabled, environment = row_environment(row, mode, model, config, missing_inputs)
            row["prediction_route"] = "conditioned" if enabled else "average"
            row["condition_status"] = condition_status(environment) if enabled else "environment_disabled"
            groups[enabled].append(local_index)
            environments[local_index] = environment
        except RowError as error:
            row.update(prediction_status="error", error_code=error.code, error_reason=str(error), predicted_score="")

    def forward(batch, enabled):
        def tensor(name, dtype=torch.float32):
            return torch.as_tensor(arrays[name][batch], dtype=dtype, device=device)
        def sequence(name):
            encoded = np.stack([encode_sequence(model_rows[i][name]).T for i in batch])[:, None]
            return torch.as_tensor(encoded, dtype=torch.float32, device=device)
        env = None
        if enabled:
            values = np.asarray([environments[i] for i in batch])
            env = tuple(torch.as_tensor(values[:, column], device=device,
                        dtype=torch.float32 if column in (2, 5) else torch.long)
                        for column in range(6 if model.use_env_time else 4))
        with torch.no_grad():
            prediction = model(sequence("siRNA"), sequence("mRNA"), tensor("sirna_lm"),
                tensor("mrna_lm"), tensor("td"), siRNA_fp=tensor("antisense_fp"),
                mRNA_spot=tensor("spot"), sense=sequence("sense"), sense_fp=tensor("sense_fp"),
                overhang_inputs=(tensor("overhang_base_ids", torch.long), tensor("overhang_modification_ids", torch.long)),
                env_inputs=env, use_env=enabled)[0][:, 1]
        return prediction.cpu().numpy()

    for enabled, group in groups.items():
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            scores = forward(batch, enabled)
            for index, score in zip(batch, scores):
                row = rows[indices[index]]
                if np.isfinite(score):
                    row.update(prediction_status="ok", predicted_score=float(score))
                else:
                    row.update(prediction_status="error", error_code="NONFINITE_PREDICTION",
                               error_reason="model returned a non-finite score", predicted_score="")
    write_rows(output_dir / "predictions.csv", rows, fields)
    if isinstance(checkpoint, (list, tuple)):
        summary = {
            "model_type": "ensemble",
            "ensemble_size": len(checkpoint),
            "aggregation": "mean",
            "checkpoints": [str(path) for path in checkpoint],
            "checkpoint_sha256": [sha256_file(path) for path in checkpoint],
        }
    else:
        summary = {
            "model_type": "single",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
        }
    summary.update({
               "environment_schema_version": 3,
               "prediction_mode": mode, "input_rows": len(rows),
               "predicted_rows": sum(row["prediction_status"] == "ok" for row in rows),
               "error_rows": sum(row["prediction_status"] == "error" for row in rows)})
    write_json(output_dir / "prediction_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Predict MUTE knockdown efficiency from single-row or batch CSV")
    parser.add_argument("--project_root")
    add_feature_arguments(parser)
    parser.add_argument("--prepared_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--env_config", type=Path)
    parser.add_argument("--model_split", "--reference_split", dest="reference_split",
                        choices=("formal80", "strict80"), default=DEFAULT_MODEL_SPLIT,
                        help="registered default model to use when --checkpoint is omitted")
    parser.add_argument("--prediction_mode", choices=("auto", "average", "conditioned"), default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=16)
    args = resolve_feature_args(parser.parse_args())
    if (args.input_csv is None) == (args.prepared_dir is None):
        parser.error("provide exactly one of --input_csv or --prepared_dir")
    if args.batch_size <= 0 or args.threads <= 0:
        parser.error("batch_size and threads must be positive")
    try:
        torch.set_num_threads(args.threads)
        model, config, checkpoint, missing = load_prediction_model(
            args.project_root, args.checkpoint, args.env_config, args.reference_split, args.device)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if args.prepared_dir is None:
            feature_args = copy.copy(args)
            feature_args.output_dir = args.output_dir / "features"
            prepared = prepare_features(feature_args)
        else:
            prepared = resolve_path(args.prepared_dir, args.project_root)
        summary = predict_prepared(prepared, args.output_dir, model, config, checkpoint,
            missing, args.prediction_mode, args.batch_size, args.device, project_root=args.project_root)
        print(json.dumps(summary, indent=2))
        print("Predictions: " + str(args.output_dir / "predictions.csv"))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, "Inference failed: {}\n".format(error))


if __name__ == "__main__":
    main()
