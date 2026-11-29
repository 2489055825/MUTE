"""MUTE training entry point."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from config_runtime import apply_json_defaults, load_json, resolve_argument_paths
from project_root import resolve_project_root, validate_project_layout
from sequence_encoding import SEQUENCE_ENCODINGS
from train import (
    ALL_STAGES,
    STAGE_ENV_ONLY,
    STAGE_JOINT_FINETUNE,
    STAGE_SEQ_ONLY,
    train,
)
from train_three_stage import train_three_stage
from model import ALL_ENV_MODES, ENV_MODE_LOGIT

warnings.filterwarnings("ignore")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MUTE training")
    parser.add_argument("--project_root", type=str, default=None)
    parser.add_argument(
        "--formal_config",
        type=str,
        default="configs/formal_architecture.json",
        help="formal JSON defaults; explicit CLI values take precedence",
    )

    parser.add_argument("--datasets", nargs="+", default=["Hu", "Mix"])
    parser.add_argument("--path", default="data/")
    parser.add_argument("--output_dir", default="result/")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cleanup_checkpoints", dest="cleanup_checkpoints",
                        action="store_false", default=True,
                        help="keep all epoch checkpoints after successful training (default: clean to top-3)")

    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--early_stopping_seq", type=int, default=30)
    parser.add_argument("--early_stopping_env", type=int, default=20)
    parser.add_argument("--early_stopping_joint", type=int, default=30)
    parser.add_argument("--lr_decay_gamma", type=float, default=0.999)
    parser.add_argument("--seq_lr_mult", type=float, default=0.1)
    parser.add_argument("--env_lr_mult", type=float, default=1.0)
    parser.add_argument("--lambda_env", type=float, default=0.001)

    parser.add_argument("--use_multitask", action="store_true", default=False)
    parser.add_argument("--lambda_mse", type=float, default=1.0)
    parser.add_argument("--lambda_cls", type=float, default=1.0)
    parser.add_argument("--lambda_rank", type=float, default=1.0)
    parser.add_argument("--focal_alpha", type=float, default=1.0)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--rank_margin", type=float, default=0.1)
    parser.add_argument("--rank_min_diff", type=float, default=0.1)
    parser.add_argument("--rank_max_pairs", type=int, default=0)

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", action="store_true", default=True)
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")

    parser.add_argument("--lstm_dim", type=int, default=32)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--lm1", type=int, default=21)
    parser.add_argument("--lm2", type=int, default=21)
    parser.add_argument("--sequence_encoding", choices=SEQUENCE_ENCODINGS, default="onehot")
    parser.add_argument("--no_td", action="store_true", default=False)

    parser.add_argument("--rna_lm_root", default="data/RNA_LM")
    parser.add_argument("--use_sense_encoder", action="store_true", default=False)
    parser.add_argument("--use_sense_fp", action="store_true", default=False)

    parser.add_argument("--fp_type", choices=["none", "maccs", "ecfp"], default="none")
    parser.add_argument("--fp_dim", type=int, default=32)
    parser.add_argument("--fp_npz", default="data/fingerprint/fingerprints.npz")
    parser.add_argument("--fp_row_col", default="row_idx")

    parser.add_argument("--use_as_overhang", action="store_true", default=False)
    parser.add_argument("--overhang_feature_bank", default="data/overhang/MIB_ss_overhang_v1/Overhang_FEATURE_BANK.npz")
    parser.add_argument("--overhang_dim", type=int, default=32)

    parser.add_argument("--use_spot", action="store_true", default=False)
    parser.add_argument("--spot_col", default="SPOT_Features")
    parser.add_argument("--spot_dim", type=int, default=32)
    parser.add_argument("--zero_x_spot", action="store_true")

    parser.add_argument("--env_config", default=None)
    parser.add_argument("--env_mode", choices=list(ALL_ENV_MODES), default=ENV_MODE_LOGIT)
    parser.add_argument("--use_env", action="store_true", default=False)
    parser.add_argument("--env_emb_dim", type=int, default=8)
    parser.add_argument("--env_hidden_dim", type=int, default=32)
    parser.add_argument("--env_dropout", type=float, default=0.1)
    parser.add_argument("--env_missing_inputs", dest="env_missing_inputs",
                        action="store_true", default=True)
    parser.add_argument("--no_env_missing_inputs", dest="env_missing_inputs",
                        action="store_false",
                        help="disable missing environment inputs and field dropout")
    parser.add_argument("--env_field_dropout", type=float, default=0.2)
    parser.add_argument("--validate_env_patterns", action="store_true")
    parser.add_argument("--use_env_time", action="store_true", default=False)
    parser.add_argument("--time_col", default="time_ids")
    parser.add_argument("--time_emb_dim", type=int, default=4)
    parser.add_argument("--stage", choices=list(ALL_STAGES), default=STAGE_SEQ_ONLY)
    parser.add_argument("--three_stage", action="store_true", default=False)
    parser.add_argument("--label_threshold", type=float, default=None)
    parser.add_argument("--train_ref_dataset", default=None)
    parser.add_argument("--valid_ref_dataset", default=None)
    parser.add_argument("--valid_extra_dataset", default=None)
    parser.add_argument("--valid_extra_ref_dataset", default=None)
    return parser


def _prepare_args(parser: argparse.ArgumentParser):
    args = parser.parse_args()
    root = resolve_project_root(args.project_root)
    validate_project_layout(root)
    formal_config = Path(args.formal_config)
    formal_config = formal_config if formal_config.is_absolute() else root / formal_config
    config = load_json(formal_config)
    apply_json_defaults(args, config)
    args.formal_config = formal_config
    resolve_argument_paths(args, root)
    if args.use_sense_fp and not args.use_sense_encoder:
        parser.error("--use_sense_fp requires --use_sense_encoder")
    if args.use_env_time and args.env_mode != ENV_MODE_LOGIT:
        parser.error("--use_env_time requires --env_mode env_logit")
    if args.label_threshold is None:
        parser.error("--label_threshold is required for training")
    if not 0 <= args.env_field_dropout <= 1:
        parser.error("--env_field_dropout must be between 0 and 1")
    if (args.env_field_dropout or args.validate_env_patterns) and not args.env_missing_inputs:
        parser.error("field dropout and missing-pattern validation require --env_missing_inputs")
    return args


def main() -> None:
    parser = _build_arg_parser()
    args = _prepare_args(parser)
    if args.three_stage:
        train_three_stage(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
