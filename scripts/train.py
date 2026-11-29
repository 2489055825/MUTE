import copy
import json
import os
from pathlib import Path
import random
import torch
import pandas as pd
import numpy as np
import torch.nn as nn
import torch.optim as optim
from loader import (
    data_process_loader, load_fingerprint_bank,
    load_overhang_feature_bank,
    load_env_config, load_label_positive_threshold, require_pred_threshold,
    require_time_env_config, extras_from_batch, has_env_dataset,
    has_env_time_dataset, has_as_overhang_dataset, parse_time_ids_column,
)
from torch.utils.data import DataLoader
from model import (
    MUTEModel, ENV_MODE_LOGIT, OVERHANG_ARCHITECTURE,
    normalize_env_mode,
)
from checkpoint_utils import validate_env_checkpoint
from checkpoint_cleanup import cleanup_checkpoints, require_checkpoint
from environment_inputs import (
    serializable_environment_config, dropout_environment, mask_environment,
    pattern_counts, PATTERN_NAMES,
)
from multitask_loss import MultiTaskLoss
from config_runtime import write_resolved_config
from rna_lm_common import (
    apply_checkpoint_lm_config,
    load_formal_state_dict,
    rna_lm_manifest_signature,
    write_checkpoint_sidecar,
)
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
)
from scipy.stats import pearsonr, spearmanr
from metrics import specificity
import csv
import matplotlib.pyplot as plt
from logger import TrainLogger
import warnings
warnings.filterwarnings("ignore")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# =====================================================================
# ENV / CATEGORY — stage names + utilities
# ---------------------------------------------------------------------
# Stages match prompt section (4):
#   STAGE_SEQ_ONLY        : env path closed, only intrinsic_score is fit
#   STAGE_ENV_ONLY        : seq backbone frozen, selected env mode is trained
#   STAGE_JOINT_FINETUNE  : everything trained, seq has lower LR
# All env-related code in this file is grouped behind these constants so
# you can ``grep -n ENV / CATEGORY`` to find them quickly.
# =====================================================================
STAGE_SEQ_ONLY = "seq_only"
STAGE_ENV_ONLY = "env_only"
STAGE_JOINT_FINETUNE = "joint_finetune"
ALL_STAGES = (STAGE_SEQ_ONLY, STAGE_ENV_ONLY, STAGE_JOINT_FINETUNE)
VALID = "valid"
VALID_EXTRA = "valid_extra"
AUC_TIE_TOL = 0.001
LOSS_SLIGHT_UP_RATIO = 0.05


def stage_uses_env(stage: str) -> bool:
    """Whether env conditioning is active during this training stage."""
    return stage in (STAGE_ENV_ONLY, STAGE_JOINT_FINETUNE)


def split_seq_env_params(model: MUTEModel):
    """Partition model parameters into (seq_params, env_params).

	``model.env_modules()`` returns the formal environment branch parameters.
    """
    env_params = []
    for module in model.env_modules():
        env_params.extend(list(module.parameters()))
    env_param_ids = {id(p) for p in env_params}
    seq_params = [p for p in model.parameters() if id(p) not in env_param_ids]
    return seq_params, env_params


def freeze_seq_backbone(model: MUTEModel):
    """Freeze every parameter except env conditioning modules."""
    for p in model.parameters():
        p.requires_grad = False
    _, env_params = split_seq_env_params(model)
    for p in env_params:
        p.requires_grad = True


def set_stage_train_mode(model, stage):
    """env_only固定基础通路，其他训练阶段维持原训练模式。"""
    if stage not in ALL_STAGES:
        raise ValueError("unknown training stage: " + str(stage))
    if stage == STAGE_ENV_ONLY:
        model.eval()
        for module in model.env_modules():
            module.train()
    else:
        model.train()


def unfreeze_all(model: MUTEModel):
    for p in model.parameters():
        p.requires_grad = True
# ===================== END ENV / CATEGORY UTILITIES ==================


# =====================================================================
# MULTI-TASK LOSS builder
# ---------------------------------------------------------------------
# Returns a MultiTaskLoss when --use_multitask is set, else None (the
# caller then falls back to the legacy single MSE criterion). All three
# terms supervise the same scalar model output out[:, 1].
# =====================================================================
def build_multitask_loss(Args):
    if not bool(getattr(Args, 'use_multitask', False)):
        return None
    return MultiTaskLoss(
        lambda_mse=float(getattr(Args, 'lambda_mse', 1.0)),
        lambda_cls=float(getattr(Args, 'lambda_cls', 1.0)),
        lambda_rank=float(getattr(Args, 'lambda_rank', 1.0)),
        focal_alpha=float(getattr(Args, 'focal_alpha', 1.0)),
        focal_gamma=float(getattr(Args, 'focal_gamma', 2.0)),
        rank_margin=float(getattr(Args, 'rank_margin', 0.1)),
        rank_min_diff=float(getattr(Args, 'rank_min_diff', 0.1)),
        rank_max_pairs=int(getattr(Args, 'rank_max_pairs', 0)),
    )
# ===================== END MULTI-TASK LOSS builder ===================


def _resolve_valid_extra_dataset(Args):
	"""Return the optional extra-validation dataset name.

	CLI compatibility:
	* standard: --datasets train valid
	* explicit extra validation: --datasets train valid --valid_extra_dataset valid_extra
	* compact extra validation: --datasets train valid valid_extra
	"""
	explicit = getattr(Args, 'valid_extra_dataset', None)
	if explicit:
		return explicit
	datasets = list(getattr(Args, 'datasets', []))
	if len(datasets) >= 3:
		return datasets[2]
	return None


def _init_best_record(name: str):
	return {
		'name': name,
		'best_ckpt': None,
		'best_AUC': float('-inf'),
		'best_loss': float('inf'),
		'best_epoch': -1,
		'best_metrics': None,
		'update_reason': None,
	}


def _loss_up_ratio(current_loss: float, best_loss: float):
	if not np.isfinite(best_loss) or best_loss <= 0:
		return None
	return (float(current_loss) - float(best_loss)) / float(best_loss)


def _should_update_best(record: dict, metrics: dict):
	"""AUC-first checkpoint selection with loss as the tie-breaker."""
	current_auc = float(metrics['rocauc'])
	current_loss = float(metrics['loss'])
	best_auc = float(record['best_AUC'])
	best_loss = float(record['best_loss'])
	if record['best_ckpt'] is None or not np.isfinite(best_auc):
		return True, 'first_valid_epoch', None
	auc_delta = current_auc - best_auc
	ratio = _loss_up_ratio(current_loss, best_loss)
	if auc_delta > AUC_TIE_TOL:
		return True, 'auc_improved', ratio
	if abs(auc_delta) <= AUC_TIE_TOL and current_loss < best_loss:
		return True, 'auc_tie_loss_improved', ratio
	return False, 'no_auc_improvement', ratio


def _format_loss_up_note(ratio):
	if ratio is None or ratio <= 0:
		return ''
	status = 'slight' if ratio <= LOSS_SLIGHT_UP_RATIO else 'large'
	return f", loss_up_ratio={ratio:.2%} ({status})"


def _evaluate_valid_split(model, criterion, dataloader, use_env: bool, pred_threshold: float,
	mt_loss=None):
	(v_loss, v_acc, v_spe, v_pre, v_rec, v_f1, v_rocauc, v_prauc,
	 v_mcc, v_pcc, v_spcc, _, _) = val(
		model, criterion, dataloader, use_env=use_env,
		pred_threshold=pred_threshold, mt_loss=mt_loss,
	)
	return {
		'loss': float(v_loss),
		'acc': float(v_acc),
		'spe': float(v_spe),
		'pre': float(v_pre),
		'rec': float(v_rec),
		'f1': float(v_f1),
		'rocauc': float(v_rocauc),
		'prauc': float(v_prauc),
		'mcc': float(v_mcc),
		'pcc': float(v_pcc),
		'spcc': float(v_spcc),
	}


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
    def get_average(self):
        self.avg = self.sum / (self.count + 1e-12)
        return self.avg


def val(model, criterion, dataloader, use_env: bool = False, pred_threshold: float = None,
	mt_loss=None, env_keep=None):
	"""Validation loop. ``use_env`` controls which score the model produces
	(intrinsic vs condition); the metric / loss extraction is the same
	either way because the model returns a unified ``[1-score, score]`` view.

	``pred_threshold`` is the model prediction threshold used to binarize the
	predicted probability into a class label. It must be supplied by the caller
	(no default 0.5) so the choice is always explicit and traceable to the CLI
	``--label_threshold`` flag.

	``mt_loss`` is an optional ``MultiTaskLoss``. When provided the logged
	validation loss is the combined MSE+Focal+Ranking loss (consistent with
	training); otherwise the legacy single ``criterion`` (MSE) is used.
	"""
	if pred_threshold is None:
		raise ValueError(
			"val() requires an explicit pred_threshold; pass the value of "
			"Args.label_threshold from the calling site."
		)
	pred_threshold = float(pred_threshold)
	model.eval()
	device = next(model.parameters()).device
	running_loss = AverageMeter()
	pred_list = []
	pred_cls_list = []
	label_list = []
	efficacy_pred_list = []
	efficacy_true_list = []
	ds = dataloader.dataset
	has_fp = getattr(ds, 'fp_bank', None) is not None
	has_sense_encoder = bool(getattr(ds, 'use_sense_encoder', False))
	has_sense_fp = getattr(ds, 'sense_fp_bank', None) is not None
	has_spot = bool(getattr(ds, 'use_spot', False))
	has_env = has_env_dataset(ds)
	has_env_time = has_env_time_dataset(ds)
	has_as_overhang = has_as_overhang_dataset(ds)
	with torch.no_grad():
		for i, data in enumerate(dataloader):
			siRNA = data[0].to(device, non_blocking=True)
			mRNA = data[1].to(device, non_blocking=True)
			siRNA_LLMemb = data[2].to(device, non_blocking=True)
			mRNA_LLMemb = data[3].to(device, non_blocking=True)
			label = data[4].to(device, non_blocking=True)
			td = data[6].to(device, non_blocking=True)
			(siRNA_fp, sense, sense_fp,
			 mRNA_spot, env_inputs, overhang_inputs) = extras_from_batch(
				data, device, has_fp,
				has_sense_encoder, has_sense_fp,
				has_spot, has_env, has_env_time, has_as_overhang,
			)
			if env_keep is not None:
				branch = getattr(model, 'environment_logit_branch', None)
				env_inputs = mask_environment(
					env_inputs,
					env_keep,
					condition_id_lookup=branch.condition_id_lookup,
				)
			pred, _, _, _final_logit, _env_emb = model(
				siRNA, mRNA, siRNA_LLMemb, mRNA_LLMemb, td,
				siRNA_fp=siRNA_fp, mRNA_spot=mRNA_spot,
				overhang_inputs=overhang_inputs,
				sense=sense, sense_fp=sense_fp,
				env_inputs=env_inputs, use_env=use_env,
			)
			if mt_loss is not None:
				y_cls = data[5].to(device, non_blocking=True)
				loss, _ = mt_loss(pred[:, 1], label.float(), y_cls)
			else:
				loss = criterion(pred[:,1],label.float())
			efficacy_pred_list.append(pred[:,1].detach().cpu().numpy())
			efficacy_true_list.append(label.detach().cpu().numpy())
			label = data[5]
			pred_cls = (pred[:, 1] > pred_threshold).long()
			pred_prob = pred[:, 1]
			pred_list.append(pred_prob.view(-1).detach().cpu().numpy())
			pred_cls_list.append(pred_cls.view(-1).detach().cpu().numpy())
			label_list.append(label)
			running_loss.update(loss.item(), label.shape[0])
	pred = np.concatenate(pred_list, axis=0)
	pred_cls = np.concatenate(pred_cls_list, axis=0)
	label = np.concatenate(label_list, axis=0)
	efficacy_pred = np.concatenate(efficacy_pred_list, axis=0)
	efficacy_true = np.concatenate(efficacy_true_list, axis=0)
	acc = accuracy_score(label, pred_cls)
	spe = specificity(label,pred_cls)
	pre = precision_score(label, pred_cls, zero_division=0)
	rec = recall_score(label, pred_cls, zero_division=0)
	f1score = f1_score(label, pred_cls, zero_division=0)
	rocauc = roc_auc_score(label, pred)
	prauc=average_precision_score(label, pred)
	mcc=matthews_corrcoef(label,pred_cls)
	pcc, _ = pearsonr(efficacy_pred, efficacy_true)
	spcc, _ = spearmanr(efficacy_pred, efficacy_true)
	epoch_loss = running_loss.get_average()
	running_loss.reset()
	return epoch_loss, acc, spe, pre, rec, f1score, rocauc, prauc, mcc, pcc, spcc, label, pred


def _build_loaders(Args, env_cfg, use_env: bool):
	"""Build the formal training and validation data loaders."""
	train_df = pd.read_csv(os.path.join(str(Args.path), Args.datasets[0] + '.csv'), dtype=str, converters={'label': float})
	valid_name = Args.datasets[1]
	valid_extra_name = _resolve_valid_extra_dataset(Args)
	valid_df = pd.read_csv(os.path.join(str(Args.path), valid_name + '.csv'), dtype=str, converters={'label': float})
	valid_extra_df = (
		pd.read_csv(os.path.join(str(Args.path), valid_extra_name + '.csv'), dtype=str, converters={'label': float})
		if valid_extra_name else None
	)
	time_col = getattr(Args, 'time_col', 'time_ids')
	if bool(getattr(Args, 'use_env_time', False)):
		for time_df in (
				df for df in (train_df, valid_df, valid_extra_df)
				if df is not None
		):
			parse_time_ids_column(time_df, column=time_col)
	# Ground-truth labels use the split-specific data configuration.
	label_pos_threshold = load_label_positive_threshold(getattr(Args, 'env_config', None))
	for _df in (df for df in (train_df, valid_df, valid_extra_df) if df is not None):
		if 'label' in _df.columns:
			expected_y = (_df['label'].map(float) > label_pos_threshold).astype(int)
			if not np.array_equal(expected_y.to_numpy(), _df['y'].to_numpy(dtype=int)):
				raise ValueError('正式CSV的y与显式标签阈值不符；禁止运行时覆盖修补')
	num_workers = int(getattr(Args, 'num_workers', 0))
	pin_memory  = bool(getattr(Args, 'pin_memory', False))
	params = {'batch_size': Args.batch_size,
			'shuffle': True,
			'num_workers': num_workers,
			'pin_memory': pin_memory,
			'persistent_workers': num_workers > 0,
			'drop_last': False}
	fp_type = getattr(Args, 'fp_type', 'none')
	fp_bank = None
	fp_input_dim = 0
	fp_dim = 0
	if fp_type != 'none':
		fp_bank, fp_input_dim = load_fingerprint_bank(
			Args.fp_npz, fp_type=fp_type, strand='antisense',
		)
		fp_dim = int(Args.fp_dim)
		print(f"[fp] enabled: type={fp_type}, strand=antisense, "
			  f"input_dim={fp_input_dim}, proj_dim={fp_dim}, bank_shape={fp_bank.shape}")
	fp_row_col = getattr(Args, 'fp_row_col', 'row_idx')
	use_sense_encoder = bool(getattr(Args, 'use_sense_encoder', False))
	use_sense_fp = bool(getattr(Args, 'use_sense_fp', False))
	if use_sense_fp and not use_sense_encoder:
		raise ValueError("--use_sense_fp requires --use_sense_encoder")
	if use_sense_fp and fp_type == 'none':
		raise ValueError("--use_sense_fp requires --fp_type maccs or ecfp")
	sense_fp_bank = None
	sense_fp_input_dim = 0
	sense_fp_dim = 0
	if use_sense_fp:
		sense_fp_bank, sense_fp_input_dim = load_fingerprint_bank(
			Args.fp_npz, fp_type=fp_type, strand='sense',
		)
		if fp_input_dim and sense_fp_input_dim != fp_input_dim:
			raise ValueError(
				"sense and antisense fingerprint dimensions do not match"
			)
		sense_fp_dim = int(Args.fp_dim)
		print(f"[sense-fp] enabled: type={fp_type}, "
			  f"input_dim={sense_fp_input_dim}, proj_dim={sense_fp_dim}, "
			  f"bank_shape={sense_fp_bank.shape}")
	use_as_overhang = bool(getattr(Args, 'use_as_overhang', False))
	overhang_base_bank = None
	overhang_modification_bank = None
	overhang_ecfp_table = None
	if use_as_overhang:
		(overhang_base_bank, overhang_modification_bank,
		 overhang_ecfp_table, overhang_metadata) = (
			load_overhang_feature_bank(Args.overhang_feature_bank)
		)
		print(
			f"[overhang] enabled: rows={overhang_metadata['num_rows']}, "
			f"positions={overhang_metadata['num_positions']}, "
			f"ecfp_dim={overhang_metadata['ecfp_dim']}, "
			f"output_dim={int(getattr(Args, 'overhang_dim', 32))}, "
			f"architecture={OVERHANG_ARCHITECTURE}"
		)
	use_spot = bool(getattr(Args, 'use_spot', False))
	spot_col = getattr(Args, 'spot_col', 'SPOT_Features')
	spot_input_dim = 8 if use_spot else 0
	spot_dim = int(getattr(Args, 'spot_dim', 32)) if use_spot else 0
	if use_spot:
		print(f"[spot] enabled: column='{spot_col}', input_dim={spot_input_dim}, "
			  f"proj_dim={spot_dim}")
	if use_env:
		print(f"[env] enabled: num_cell_type={env_cfg['num_cell_type']}, "
			  f"num_concentration={env_cfg['num_concentration']}, "
			  f"num_condition={env_cfg['num_condition']}")
	use_env_time = bool(getattr(Args, 'use_env_time', False)) and use_env
	if use_env_time:
		time_mean, time_std = require_time_env_config(env_cfg)
		print(f"[env-time] enabled: known_hours=[24, 48, 72], "
			  f"train_mean={time_mean:.6f}, train_std={time_std:.6f}")
	loader_kwargs = dict(fp_bank=fp_bank, fp_row_col=fp_row_col,
					 sequence_encoding=getattr(Args, 'sequence_encoding', 'onehot'),
					 sense_fp_bank=sense_fp_bank,
					 use_sense_encoder=use_sense_encoder,
					 overhang_base_bank=overhang_base_bank,
					 overhang_modification_bank=overhang_modification_bank,
					 overhang_row_col=fp_row_col,
					 use_spot=use_spot, spot_col=spot_col,
					 zero_x_spot=bool(getattr(Args, 'zero_x_spot', False)),
					 use_env=use_env,
					 use_env_time=use_env_time,
					 env_missing_config=env_cfg,
					 time_col=time_col,
					 rna_lm_root=Args.rna_lm_root,
					 project_root=Args.project_root)
	train_ref = getattr(Args, 'train_ref_dataset', None)
	valid_ref = getattr(Args, 'valid_ref_dataset', None)
	valid_extra_ref = getattr(Args, 'valid_extra_ref_dataset', None)
	train_ds = DataLoader(
		data_process_loader(
			train_df.index.values, train_df.label.values, train_df.y.values,
			train_df, Args.datasets[0], Args.path,
			**loader_kwargs, ref_dataset=train_ref,
		),
		**params,
	)
	val_params = dict(params); val_params['shuffle'] = False
	valid_ds = DataLoader(data_process_loader(valid_df.index.values, valid_df.label.values,valid_df.y.values, valid_df, valid_name,Args.path, **loader_kwargs, ref_dataset=valid_ref), **val_params)
	valid_extra_ds = None
	if valid_extra_df is not None:
		valid_extra_ds = DataLoader(data_process_loader(valid_extra_df.index.values, valid_extra_df.label.values,valid_extra_df.y.values, valid_extra_df, valid_extra_name,Args.path, **loader_kwargs, ref_dataset=valid_extra_ref), **val_params)
	return (
		train_df, valid_df, valid_extra_df,
		train_ds, valid_ds, valid_extra_ds,
		fp_input_dim, fp_dim, sense_fp_input_dim, sense_fp_dim,
		overhang_ecfp_table,
		spot_input_dim, spot_dim,
		valid_name, valid_extra_name,
	)


# =====================================================================
# Stage-aware single-stage trainer
# ---------------------------------------------------------------------
# Returns the path of the best checkpoint produced in this stage so the
# three-stage orchestrator can chain stages together.
#
# Hyperparams that are likely to be tuned per stage are taken from
# ``Args`` 中显式的三阶段专用早停参数；不再使用通用回退。
# =====================================================================
def train_stage(Args, stage: str, init_ckpt: str = None,
				logger=None, run_name: str = None, run_dir: str = None):
	"""Run a single MUTE training stage.

	Parameters
	----------
	stage : one of seq_only / env_only / joint_finetune
	init_ckpt : path to a checkpoint to load before training starts
	            (used by env_only and joint_finetune)
	run_name : explicit run_name override
	run_dir : explicit parent directory for a grouped multi-stage run

	Returns
	-------
	dict : includes the primary best checkpoint plus per-validation best
	       records for random/extra validation.
	"""
	if stage not in ALL_STAGES:
		raise ValueError(f"unknown stage {stage!r}; must be one of {ALL_STAGES}")
	# Strict-error if --label_threshold (model prediction threshold) was not
	# passed; we never silently fall back to 0.5.
	pred_threshold = require_pred_threshold(Args)
	os.environ["CUDA_VISIBLE_DEVICES"] = str(Args.cuda)
	random.seed(Args.seed)
	os.environ['PYTHONHASHSEED'] = str(Args.seed)
	np.random.seed(Args.seed)
	torch.manual_seed(Args.seed)

	# ====== ENV / CATEGORY: load shared config once ======
	env_cfg = load_env_config(Args.env_config, project_root=Args.project_root)
	use_env = stage_uses_env(stage)
	env_mode = normalize_env_mode(getattr(Args, 'env_mode', ENV_MODE_LOGIT))
	use_env_time = bool(getattr(Args, 'use_env_time', False))
	if use_env_time:
		if env_mode != ENV_MODE_LOGIT:
			raise ValueError("--use_env_time requires --env_mode env_logit")
		require_time_env_config(env_cfg)
	# =====================================================
	ckpt_to_load = init_ckpt or getattr(Args, 'resume', None)
	if ckpt_to_load is not None:
		apply_checkpoint_lm_config(Args, ckpt_to_load)

	(train_df, valid_df, valid_extra_df,
	 train_ds, valid_ds, valid_extra_ds,
	 fp_input_dim, fp_dim, sense_fp_input_dim, sense_fp_dim,
	 overhang_ecfp_table,
	 spot_input_dim, spot_dim,
	 valid_name, valid_extra_name) = _build_loaders(Args, env_cfg, use_env)

	# Build model. Note: we always *construct* with the same env hyperparams
	# so the parameter shapes on disk are consistent across stages; the
	# ``use_env`` flag controls whether env conditioning modules are allocated.
	OFmodel = MUTEModel(
		lstm_dim=Args.lstm_dim,
		n_head=Args.n_head, n_layers=Args.n_layers, lm1=Args.lm1, lm2=Args.lm2,
		sequence_encoding=getattr(Args, 'sequence_encoding', 'onehot'),
		use_td=not bool(getattr(Args, 'no_td', False)),
		fp_input_dim=fp_input_dim, fp_dim=fp_dim,
		sense_fp_input_dim=sense_fp_input_dim,
		sense_fp_dim=sense_fp_dim,
		use_sense_encoder=bool(getattr(Args, 'use_sense_encoder', False)),
		overhang_ecfp_table=overhang_ecfp_table,
		overhang_dim=int(getattr(Args, 'overhang_dim', 32)),
		spot_input_dim=spot_input_dim, spot_dim=spot_dim,
		# ====== ENV / CATEGORY ======
		num_cell_type=int(env_cfg['num_cell_type']),
		num_concentration=int(env_cfg['num_concentration']),
		num_condition=int(env_cfg['num_condition']),
		condition_id_scheme=env_cfg['condition_id_scheme'],
		condition_id_lookup=env_cfg['_condition_id_lookup'],
		env_emb_dim=int(getattr(Args, 'env_emb_dim', 8)),
		env_hidden_dim=int(getattr(Args, 'env_hidden_dim', 32)),
		env_dropout=float(getattr(Args, 'env_dropout', 0.1)),
		env_missing_inputs=bool(getattr(Args, 'env_missing_inputs', False)),
		use_env=use_env,
		env_mode=env_mode,
		use_env_time=use_env_time,
		time_emb_dim=int(getattr(Args, 'time_emb_dim', 4)),
		# ============================
	).to(device)

	# Resume: prefer explicit init_ckpt; fall back to Args.resume.
	if ckpt_to_load is not None:
		state = torch.load(ckpt_to_load, map_location=device)
		validate_env_checkpoint(
			state, use_env=use_env, env_mode=env_mode,
			ckpt_path=ckpt_to_load,
			allow_missing_env=(stage == STAGE_ENV_ONLY),
			use_env_time=use_env_time,
			missing_inputs=bool(getattr(Args, 'env_missing_inputs', False)),
		)
		# strict=False so seq-only checkpoints (no env modules) load cleanly
		# into env_only / joint_finetune models.
		missing, unexpected = load_formal_state_dict(OFmodel, state, allow_missing_env=(stage == STAGE_ENV_ONLY))
		validate_env_checkpoint(
			state, missing=missing, use_env=use_env, env_mode=env_mode,
			ckpt_path=ckpt_to_load,
			allow_missing_env=(stage == STAGE_ENV_ONLY),
			required_prefixes=OFmodel.env_conditioning_prefixes(),
			use_env_time=use_env_time,
		)
		print(f"[stage={stage}] loaded {ckpt_to_load} "
			  f"(missing={len(missing)}, unexpected={len(unexpected)})")

	# ====== ENV / CATEGORY: per-stage freezing + LR groups ======
	lr = float(Args.learning_rate)
	if stage == STAGE_SEQ_ONLY:
		unfreeze_all(OFmodel)
		optimizer = optim.Adam(OFmodel.parameters(), lr=lr)
		early_stopping = int(Args.early_stopping_seq)
	elif stage == STAGE_ENV_ONLY:
		freeze_seq_backbone(OFmodel)
		_, env_params = split_seq_env_params(OFmodel)
		assert env_params, "env_only stage requires env conditioning modules"
		env_lr_mult = float(getattr(Args, 'env_lr_mult', 1.0))
		optimizer = optim.Adam(
			env_params, lr=lr * env_lr_mult,
		)
		early_stopping = int(Args.early_stopping_env)
	else:  # STAGE_JOINT_FINETUNE
		unfreeze_all(OFmodel)
		seq_params, env_params = split_seq_env_params(OFmodel)
		seq_lr_mult = float(getattr(Args, 'seq_lr_mult', 0.1))
		env_lr_mult = float(getattr(Args, 'env_lr_mult', 1.0))
		optimizer = optim.Adam([
			{'params': seq_params, 'lr': lr * seq_lr_mult},
			{'params': env_params, 'lr': lr * env_lr_mult},
		])
		early_stopping = int(Args.early_stopping_joint)
	lambda_env = float(getattr(Args, 'lambda_env', 0.001))
	# ===========================================================

	criterion = nn.MSELoss()
	mt_loss = build_multitask_loss(Args)
	if mt_loss is not None:
		mt_loss = mt_loss.to(device)
	best_records = {VALID: _init_best_record(VALID)}
	if valid_extra_ds is not None:
		best_records[VALID_EXTRA] = _init_best_record(VALID_EXTRA)
	checkpoint_candidates = {split_name: [] for split_name in best_records}
	selection_split = VALID_EXTRA if valid_extra_ds is not None else VALID
	best_epoch = -1
	scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=Args.lr_decay_gamma)
	model_dirs = (
		{VALID: 'val_model', VALID_EXTRA: 'val_extra_model'}
		if valid_extra_ds is not None else None
	)
	logger_params = dict(
		data_path=Args.path,
		save_dir=Args.output_dir,
		dataset=Args.datasets[1],
		batch_size=Args.batch_size,
		mark=run_name or getattr(Args, 'run_name', None),
		run_dir=run_dir,
		stage=stage if run_dir is not None else None,
		model_dirs=model_dirs,
	)
	stage_logger = TrainLogger(logger_params) if logger is None else logger
	with open(Path(stage_logger.get_log_dir()) / 'environment_config.json', 'w') as handle:
		json.dump(serializable_environment_config(env_cfg), handle, indent=2)
	if getattr(Args, 'formal_config', None) is not None:
		# Snapshot the effective stage settings without mutating the shared CLI args.
		stage_args = copy.copy(Args)
		stage_args.stage = stage
		stage_args.use_env = use_env
		write_resolved_config(
			Path(stage_logger.get_run_dir()), stage_args, Path(Args.formal_config)
		)
	stage_logger.info(f"[stage={stage}] use_env={use_env}, env_mode={env_mode}, "
					  f"use_env_time={use_env_time}, "
					  f"time_emb_dim={int(getattr(Args, 'time_emb_dim', 4))}, "
					  f"early_stopping={early_stopping}, "
					  f"selection_split={selection_split}, "
					  f"lambda_env={lambda_env}")
	stage_logger.info(
		f"[stage={stage}] sense_encoder="
		f"{bool(getattr(Args, 'use_sense_encoder', False))}, "
		f"sense_fp={bool(getattr(Args, 'use_sense_fp', False))}, "
		"sense_lm=False, "
		f"as_overhang={bool(getattr(Args, 'use_as_overhang', False))}, "
		f"overhang_dim={OFmodel.overhang_dim}, "
		f"overhang_architecture={OFmodel.overhang_architecture}, "
		f"classifier_input_dim={OFmodel.classifier_input_dim}"
	)
	if mt_loss is not None:
		stage_logger.info(
			f"[stage={stage}] multi-task loss ON: "
			f"lambda_mse={mt_loss.lambda_mse}, "
			f"lambda_cls={mt_loss.lambda_cls}, lambda_rank={mt_loss.lambda_rank}, "
			f"focal_alpha={mt_loss.focal_alpha}, focal_gamma={mt_loss.focal_gamma}, "
			f"rank_margin={mt_loss.rank_margin}, rank_min_diff={mt_loss.rank_min_diff}, "
			f"rank_max_pairs={mt_loss.rank_max_pairs}"
		)
	else:
		stage_logger.info(f"[stage={stage}] multi-task loss OFF (legacy single MSE)")
	stage_logger.info(f"Number of train: {train_df.shape[0]}")
	stage_logger.info(f"Number of valid ({valid_name}): {valid_df.shape[0]}")
	if valid_extra_df is not None:
		stage_logger.info(f"Number of valid_extra ({valid_extra_name}): {valid_extra_df.shape[0]}")

	metrics_csv = os.path.join(stage_logger.get_log_dir(), f'metrics_per_epoch_{stage}.csv')
	env_stat_name = 'reg_env'
	metric_names = ['loss', 'acc', 'spe', 'pre', 'rec', 'f1', 'rocauc', 'prauc', 'mcc', 'pcc', 'spcc']
	mt_component_names = ['loss_mse', 'loss_cls', 'loss_rank'] if mt_loss is not None else []
	csv_fieldnames = [
		'epoch', 'loss', *mt_component_names,
		*[VALID + '_' + name for name in metric_names],
		*([VALID_EXTRA + '_' + name for name in metric_names] if valid_extra_ds is not None else []),
		'best_valid_updated',
		*(['best_extra_updated'] if valid_extra_ds is not None else []),
		env_stat_name,
	]
	with open(metrics_csv, 'w', newline='') as _f:
		csv.DictWriter(_f, fieldnames=csv_fieldnames).writeheader()

	print(f"-----------------Start training stage={stage}!-----------------")
	running_loss = AverageMeter()
	running_env = AverageMeter()
	running_mse = AverageMeter()
	running_cls = AverageMeter()
	running_rank = AverageMeter()
	epoch_loss_history = []
	valid_loss_history = {VALID: []}
	if valid_extra_ds is not None:
		valid_loss_history[VALID_EXTRA] = []
	train_has_fp = getattr(train_ds.dataset, 'fp_bank', None) is not None
	train_has_sense_encoder = bool(
		getattr(train_ds.dataset, 'use_sense_encoder', False)
	)
	train_has_sense_fp = (
		getattr(train_ds.dataset, 'sense_fp_bank', None) is not None
	)
	train_has_spot = bool(getattr(train_ds.dataset, 'use_spot', False))
	train_has_env = has_env_dataset(train_ds.dataset)
	train_has_env_time = has_env_time_dataset(train_ds.dataset)
	train_has_as_overhang = has_as_overhang_dataset(train_ds.dataset)

	for epoch in range(Args.epoch):
		set_stage_train_mode(OFmodel, stage)
		epoch_patterns = np.zeros(8, dtype=np.int64)
		for i, data in enumerate(train_ds):
			siRNA = data[0].to(device, non_blocking=True)
			mRNA = data[1].to(device, non_blocking=True)
			siRNA_LLMemb = data[2].to(device, non_blocking=True)
			mRNA_LLMemb = data[3].to(device, non_blocking=True)
			label = data[4].to(device, non_blocking=True)
			td = data[6].to(device, non_blocking=True)
			(siRNA_fp, sense, sense_fp,
			 mRNA_spot, env_inputs, overhang_inputs) = extras_from_batch(
				data, device, train_has_fp,
				train_has_sense_encoder, train_has_sense_fp,
				train_has_spot, train_has_env, train_has_env_time,
				train_has_as_overhang,
			)
			if use_env and getattr(Args, 'env_missing_inputs', False):
				env_inputs = dropout_environment(
					env_inputs,
					float(getattr(Args, 'env_field_dropout', 0.0)),
					condition_id_lookup=env_cfg['_condition_id_lookup'],
				)
				epoch_patterns += pattern_counts(env_inputs)
			output, _, _, _base_logit, env_output = OFmodel(
				siRNA, mRNA, siRNA_LLMemb, mRNA_LLMemb, td,
				siRNA_fp=siRNA_fp, mRNA_spot=mRNA_spot,
				overhang_inputs=overhang_inputs,
				sense=sense, sense_fp=sense_fp,
				env_inputs=env_inputs, use_env=use_env,
			)
			# Main task loss: legacy single MSE, or multi-task combined loss
			# (MSE + Focal classification + MarginRanking) when enabled. All
			# terms supervise the same scalar output[:, 1].
			if mt_loss is not None:
				y_cls = data[5].to(device, non_blocking=True)
				loss_main, mt_components = mt_loss(output[:, 1], label.float(), y_cls)
			else:
				loss_main = criterion(output[:, 1], label.float())
				mt_components = None
			if (stage == STAGE_JOINT_FINETUNE
					and env_output is not None and lambda_env > 0):
				env_stat = (env_output ** 2).mean()
			else:
				env_stat = torch.tensor(0.0, device=device)
			loss = loss_main + lambda_env * env_stat if stage == STAGE_JOINT_FINETUNE else loss_main

			optimizer.zero_grad()
			loss.backward()
			running_loss.update(loss.item(), output.shape[0])
			running_env.update(float(env_stat.detach()), output.shape[0])
			if mt_components is not None:
				running_mse.update(mt_components['mse'], output.shape[0])
				running_cls.update(mt_components['cls'], output.shape[0])
				running_rank.update(mt_components['rank'], output.shape[0])
			optimizer.step()
		scheduler.step()
		if use_env and getattr(Args, 'env_missing_inputs', False):
			with open(Path(stage_logger.get_log_dir()) / 'environment_patterns.jsonl', 'a') as handle:
				handle.write(json.dumps({'epoch': epoch, **dict(zip(PATTERN_NAMES, epoch_patterns.tolist()))}) + '\n')
		epoch_loss = running_loss.get_average()
		epoch_env_stat = running_env.get_average()
		epoch_mse = running_mse.get_average()
		epoch_cls = running_cls.get_average()
		epoch_rank = running_rank.get_average()
		running_loss.reset(); running_env.reset()
		running_mse.reset(); running_cls.reset(); running_rank.reset()

		valid_metrics = {
			VALID: _evaluate_valid_split(
				OFmodel, criterion, valid_ds,
				use_env=use_env, pred_threshold=pred_threshold, mt_loss=mt_loss,
			)
		}
		if valid_extra_ds is not None:
			valid_metrics[VALID_EXTRA] = _evaluate_valid_split(
				OFmodel, criterion, valid_extra_ds,
				use_env=use_env, pred_threshold=pred_threshold, mt_loss=mt_loss,
			)
		set_stage_train_mode(OFmodel, stage)

		epoch_loss_val = float(epoch_loss)
		epoch_loss_history.append(epoch_loss_val)
		for split_name, metrics in valid_metrics.items():
			valid_loss_history[split_name].append(float(metrics['loss']))

		best_updated = {}
		best_update_reason = {}
		for split_name, metrics in valid_metrics.items():
			record = best_records[split_name]
			should_update, reason, ratio = _should_update_best(record, metrics)
			best_updated[split_name] = bool(should_update)
			best_update_reason[split_name] = reason
			model_dir = (
				stage_logger.get_model_dir_for(split_name)
				or stage_logger.get_model_dir()
			)
			ckpt_name = (
				f"best_{split_name}_{stage}_e{epoch:03d}_"
				f"loss{epoch_loss_val:.4f}_"
				f"v{split_name}_loss{metrics['loss']:.4f}_"
				f"v{split_name}_auc{metrics['rocauc']:.4f}_"
				f"v{split_name}_f1{metrics['f1']:.4f}.pth"
			)
			ckpt_path = os.path.join(model_dir, ckpt_name)
			torch.save(OFmodel.state_dict(), ckpt_path)
			manifest_sha256 = rna_lm_manifest_signature(Args.rna_lm_root)
			write_checkpoint_sidecar(ckpt_path, Args, manifest_sha256, stage=stage)
			checkpoint_candidates[split_name].append({
				'path': ckpt_path, 'metrics': {
					'rocauc': float(metrics['rocauc']), 'loss': float(metrics['loss'])},
			})
			if not should_update:
				continue
			record.update({
				'best_ckpt': ckpt_path,
				'best_AUC': float(metrics['rocauc']),
				'best_loss': float(metrics['loss']),
				'best_epoch': int(epoch),
				'best_metrics': dict(metrics),
				'update_reason': reason,
			})
			if split_name == selection_split:
				best_epoch = epoch
			stage_logger.info(
				f"[stage={stage}] best_{split_name} updated at epoch {epoch} "
				f"by {reason}: AUC={metrics['rocauc']:.4f}, "
				f"loss={metrics['loss']:.4f}"
				f"{_format_loss_up_note(ratio)}"
			)

		csv_row = {
			'epoch': epoch,
			'loss': round(epoch_loss_val, 6),
			'best_valid_updated': int(best_updated.get(VALID, False)),
			env_stat_name: round(float(epoch_env_stat), 6),
		}
		if mt_loss is not None:
			csv_row['loss_mse'] = round(float(epoch_mse), 6)
			csv_row['loss_cls'] = round(float(epoch_cls), 6)
			csv_row['loss_rank'] = round(float(epoch_rank), 6)
		if valid_extra_ds is not None:
			csv_row['best_extra_updated'] = int(best_updated.get(VALID_EXTRA, False))
		for split_name, metrics in valid_metrics.items():
			prefix = f'{split_name}_'
			for metric_name in metric_names:
				csv_row[prefix + metric_name] = round(float(metrics[metric_name]), 6)
		with open(metrics_csv, 'a', newline='') as _f:
			csv.DictWriter(_f, fieldnames=csv_fieldnames).writerow(csv_row)

		primary_valid_metrics = valid_metrics[VALID]
		msg = (
			"[%s] epoch-%d, loss-%.4f, "
			"valid_loss-%.4f, valid_acc-%.4f, "
			"valid_pre-%.4f, valid_rec-%.4f, "
			"valid_rocauc-%.4f, valid_prc-%.4f, "
			"valid_f1-%.4f, valid_pcc-%.4f, "
			"valid_spcc-%.4f"
			% (
				stage, epoch, epoch_loss,
				primary_valid_metrics['loss'], primary_valid_metrics['acc'],
				primary_valid_metrics['pre'], primary_valid_metrics['rec'],
				primary_valid_metrics['rocauc'], primary_valid_metrics['prauc'],
				primary_valid_metrics['f1'], primary_valid_metrics['pcc'],
				primary_valid_metrics['spcc'],
			)
		)
		if valid_extra_ds is not None:
			extra_metrics = valid_metrics[VALID_EXTRA]
			msg += (
				", valid_extra_loss-%.4f, valid_extra_acc-%.4f, "
				"valid_extra_pre-%.4f, valid_extra_rec-%.4f, "
				"valid_extra_rocauc-%.4f, valid_extra_prc-%.4f, "
				"valid_extra_f1-%.4f, valid_extra_pcc-%.4f, "
				"valid_extra_spcc-%.4f"
				% (
					extra_metrics['loss'], extra_metrics['acc'],
					extra_metrics['pre'], extra_metrics['rec'],
					extra_metrics['rocauc'], extra_metrics['prauc'],
					extra_metrics['f1'], extra_metrics['pcc'],
					extra_metrics['spcc'],
				)
			)
		msg += (
			f", best_valid_updated-{int(best_updated.get(VALID, False))}"
		)
		if valid_extra_ds is not None:
			msg += f", best_extra_updated-{int(best_updated.get(VALID_EXTRA, False))}"
		msg += f", {env_stat_name}-{epoch_env_stat:.4f}"
		if mt_loss is not None:
			msg += (f", loss_mse-{epoch_mse:.4f}, loss_cls-{epoch_cls:.4f}, "
					f"loss_rank-{epoch_rank:.4f}")
		stage_logger.info(msg)
		if epoch - best_epoch > early_stopping:
			stage_logger.info(f"[stage={stage}] early stopping at epoch {epoch} "
							  f"(selection_split={selection_split}, "
							  f"best_epoch={best_epoch}, tolerance={early_stopping})")
			break

	# Plot loss curve.
	epochs_axis = list(range(len(epoch_loss_history)))
	fig, ax = plt.subplots(figsize=(8, 5))
	ax.plot(epochs_axis, epoch_loss_history, label='loss',     linewidth=1.5)
	ax.plot(epochs_axis, valid_loss_history[VALID],
			label='valid_loss', linewidth=1.5)
	if valid_extra_ds is not None:
		ax.plot(epochs_axis, valid_loss_history[VALID_EXTRA],
				label='valid_extra_loss', linewidth=1.5)
	ax.set_xlabel('Epoch')
	ax.set_ylabel('Loss')
	ax.set_title(f'Training Loss Curve ({stage})')
	ax.legend()
	ax.grid(True, linestyle='--', alpha=0.5)
	fig.tight_layout()
	loss_curve_path = os.path.join(stage_logger.get_log_dir(), f'loss_curve_{stage}.png')
	fig.savefig(loss_curve_path, dpi=150)
	plt.close(fig)
	stage_logger.info(f"[stage={stage}] loss curve saved to: {loss_curve_path}")
	stage_logger.info(f"[stage={stage}] per-epoch metrics saved to: {metrics_csv}")
	for split_name, record in best_records.items():
		stage_logger.info(
			f"[stage={stage}] best_{split_name} ckpt: {record['best_ckpt']} "
			f"(epoch {record['best_epoch']}, AUC={record['best_AUC']:.4f}, "
			f"loss={record['best_loss']:.4f}, reason={record['update_reason']})"
		)
	primary_record = best_records[selection_split]
	for record in best_records.values():
		require_checkpoint(record['best_ckpt'])
	if use_env and getattr(Args, 'validate_env_patterns', False):
		OFmodel.load_state_dict(torch.load(primary_record['best_ckpt'], map_location=device))
		pattern_metrics = {}
		for code, name in enumerate(PATTERN_NAMES):
			keep = [bool(code & bit) for bit in (4, 2, 1)]
			values = val(OFmodel, criterion, valid_ds, use_env=True,
				pred_threshold=pred_threshold, mt_loss=mt_loss, env_keep=keep)
			pattern_metrics[name] = dict(zip(
				('loss', 'acc', 'spe', 'pre', 'rec', 'f1', 'rocauc', 'prauc', 'mcc', 'pcc', 'spcc'),
				[float(value) for value in values[:11]]))
		with open(Path(stage_logger.get_log_dir()) / 'missing_pattern_validation.json', 'w') as handle:
			json.dump(pattern_metrics, handle, indent=2)
	stage_logger.info(
		f"[stage={stage}] primary best split: {selection_split}; "
		f"best ckpt: {primary_record['best_ckpt']}"
	)
	return {
		'checkpoint_candidates': checkpoint_candidates,
		'best_ckpt': primary_record['best_ckpt'],
		'best_AUC': float(primary_record['best_AUC']),
		'best_loss': float(primary_record['best_loss']),
		'best_epoch': int(primary_record['best_epoch']),
		'selection_split': selection_split,
		'best_valid': dict(best_records[VALID]),
		'best_extra': dict(best_records[VALID_EXTRA]) if VALID_EXTRA in best_records else None,
		'valid_dataset': valid_name,
		'valid_extra_dataset': valid_extra_name,
		'metrics_csv': metrics_csv,
		'loss_curve': loss_curve_path,
		'log_dir': stage_logger.get_log_dir(),
		'model_dir': stage_logger.get_model_dir(),
		'model_dirs': getattr(stage_logger, 'model_dirs', None),
		'run_dir': stage_logger.get_run_dir(),
		'logger': stage_logger,
	}


# =====================================================================
# Public entry: ``train(Args)`` — single-stage training.
# ---------------------------------------------------------------------
# Default stage is ``seq_only`` to keep the legacy ``main.py`` behavior
# (a plain ``python scripts/main.py ...`` still trains the seq backbone
# without surprise env effects). Pass ``--stage env_only`` /
# ``--stage joint_finetune`` to opt in.
# =====================================================================
def train(Args):
	stage = getattr(Args, 'stage', STAGE_SEQ_ONLY)
	init_ckpt = getattr(Args, 'resume', None)
	result = train_stage(Args, stage, init_ckpt=init_ckpt)
	if getattr(Args, 'cleanup_checkpoints', True):
		cleanup_checkpoints([result], _should_update_best, [init_ckpt])
	return result
