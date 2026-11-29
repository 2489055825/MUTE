"""Three-stage orchestrator for MUTE training.

Implements prompt section (4):
    Stage 1 — seq_only       (environment path closed)
    Stage 2 — env_only       (seq backbone frozen, selected env mode trained)
    Stage 3 — joint_finetune (everything trained, seq smaller LR)

The orchestrator:
* Creates one grouped run directory under ``Args.output_dir`` and stores the
  three stages as child directories.
* Passes the previous stage's best checkpoint forward as ``init_ckpt``.
* Records the per-stage best metric / checkpoint and writes a small
  ``three_stage_summary.json`` plus ``three_stage_summary.csv`` in the grouped
  run directory.

This file is intentionally thin — the real training loop lives in
``train.train_stage``. Keep stage-specific orchestration logic here so it
is easy to inspect / swap out.
"""

from __future__ import annotations

import json
import os
import time
import csv
from pathlib import Path

from config_runtime import write_resolved_config
from checkpoint_cleanup import cleanup_checkpoints, require_checkpoint
from model import ENV_MODE_LOGIT, normalize_env_mode
from project_root import project_relative
from train import (
	STAGE_SEQ_ONLY, STAGE_ENV_ONLY, STAGE_JOINT_FINETUNE,
	train_stage,
	_should_update_best,
)

SUMMARY_METRICS = ['loss', 'acc', 'spe', 'pre', 'rec', 'f1', 'rocauc', 'prauc', 'mcc', 'pcc', 'spcc']


def _portable(value, root):
	if isinstance(value, str) and value.startswith(str(root)):
		return project_relative(value, root)
	if isinstance(value, dict):
		return {key: _portable(item, root) for key, item in value.items()}
	if isinstance(value, list):
		return [_portable(item, root) for item in value]
	return value


def _group_run_dir(Args, timestamp: str) -> str:
	base_run = getattr(Args, 'run_name', None)
	if base_run is None:
		base_run = f"{Args.datasets[0]}_three_stage"
	return os.path.join(Args.output_dir, f"{timestamp}_{base_run}")


def _stage_summary(stage: str, result: dict) -> dict:
	best_valid = result.get('best_valid') or {}
	best_extra = result.get('best_extra') or {}
	valid_metrics = best_valid.get('best_metrics') or {}
	extra_metrics = best_extra.get('best_metrics') or {}
	row = {
		'stage': stage,
		'selection_split': result.get('selection_split'),
		'primary_best_epoch': result.get('best_epoch'),
		'primary_best_auc': result.get('best_AUC'),
		'primary_best_loss': result.get('best_loss'),
		'primary_best_ckpt': result.get('best_ckpt'),
		'best_valid_epoch': best_valid.get('best_epoch'),
		'best_valid_ckpt': best_valid.get('best_ckpt'),
		'best_extra_epoch': best_extra.get('best_epoch'),
		'best_extra_ckpt': best_extra.get('best_ckpt'),
		'metrics_csv': result.get('metrics_csv'),
		'log_dir': result.get('log_dir'),
	}
	for metric in SUMMARY_METRICS:
		row[f'best_valid_{metric}'] = valid_metrics.get(metric)
		row[f'best_extra_{metric}'] = extra_metrics.get(metric)
	return row


def _write_summary_csv(path: str, rows: list):
	fieldnames = [
		'stage', 'selection_split',
		'primary_best_epoch', 'primary_best_auc', 'primary_best_loss',
		'primary_best_ckpt',
		'best_valid_epoch',
		*[f'best_valid_{metric}' for metric in SUMMARY_METRICS],
		'best_valid_ckpt',
		'best_extra_epoch',
		*[f'best_extra_{metric}' for metric in SUMMARY_METRICS],
		'best_extra_ckpt',
		'metrics_csv', 'log_dir',
	]
	with open(path, 'w', encoding='utf-8', newline='') as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow(row)


# =====================================================================
# Public entry
# =====================================================================
def train_three_stage(Args):
	"""Run all three training stages back-to-back.

Reads stage hyperparameters from ``Args`` and chains the three formal stages.
	"""
	timestamp = time.strftime("%Y%m%d_%H%M%S")
	env_mode = normalize_env_mode(getattr(Args, 'env_mode', ENV_MODE_LOGIT))
	run_dir = _group_run_dir(Args, timestamp)
	os.makedirs(run_dir, exist_ok=True)
	write_resolved_config(Path(run_dir), Args, Args.formal_config)
	results = {}
	print(f"[three_stage] environment mode: {env_mode}")
	print(f"[three_stage] grouped run dir: {run_dir}")

	# ====== STAGE 1 — seq_only ======
	r1 = train_stage(
		Args, STAGE_SEQ_ONLY,
		init_ckpt=getattr(Args, 'resume', None),
		run_dir=run_dir,
	)
	results[STAGE_SEQ_ONLY] = _stage_summary(STAGE_SEQ_ONLY, r1)
	if r1['best_ckpt'] is None:
		raise RuntimeError(
			"Stage 1 (seq_only) did not produce any checkpoint; refuse to "
			"chain into Stage 2. Check the validation metrics."
		)

	# ====== STAGE 2 — env_only (load Stage 1 best) ======
	r2 = train_stage(
		Args, STAGE_ENV_ONLY,
		init_ckpt=r1['best_ckpt'],
		run_dir=run_dir,
	)
	results[STAGE_ENV_ONLY] = _stage_summary(STAGE_ENV_ONLY, r2)
	if r2['best_ckpt'] is None:
		raise RuntimeError(
			"Stage 2 (env_only) did not produce any checkpoint; refuse to "
			"chain into Stage 3. The selected environment architecture should not "
			"silently fall back to a seq-only checkpoint."
		)

	# ====== STAGE 3 — joint_finetune (load Stage 2 best) ======
	r3 = train_stage(
		Args, STAGE_JOINT_FINETUNE,
		init_ckpt=r2['best_ckpt'],
		run_dir=run_dir,
	)
	results[STAGE_JOINT_FINETUNE] = _stage_summary(STAGE_JOINT_FINETUNE, r3)

	# ====== Final summary ======
	if r3['best_ckpt'] is None:
		raise RuntimeError("Stage 3 (joint_finetune) did not produce a checkpoint")
	final_ckpt = r3['best_ckpt']
	require_checkpoint(final_ckpt)
	summary = {
		'timestamp': timestamp,
		'env_mode': env_mode,
		'run_dir': run_dir,
		'valid_dataset': r3.get('valid_dataset'),
		'valid_extra_dataset': r3.get('valid_extra_dataset'),
		'stages': results,
		'final_best_ckpt': final_ckpt,
	}
	summary = _portable(summary, Path(Args.project_root).resolve())
	summary_path = os.path.join(run_dir, 'three_stage_summary.json')
	with open(summary_path, 'w', encoding='utf-8') as f:
		json.dump(summary, f, indent=2, ensure_ascii=False)
	summary_csv_path = os.path.join(run_dir, 'three_stage_summary.csv')
	_write_summary_csv(summary_csv_path, [
		_portable(results[STAGE_SEQ_ONLY], Path(Args.project_root).resolve()),
		_portable(results[STAGE_ENV_ONLY], Path(Args.project_root).resolve()),
		_portable(results[STAGE_JOINT_FINETUNE], Path(Args.project_root).resolve()),
	])
	print(f"[three_stage] summary written to {summary_path}")
	print(f"[three_stage] summary csv written to {summary_csv_path}")
	print("[three_stage] FINAL best checkpoint:", final_ckpt)
	if getattr(Args, 'cleanup_checkpoints', True):
		cleanup_checkpoints([r1, r2, r3], _should_update_best,
			[getattr(Args, 'resume', None), r1['best_ckpt'], r2['best_ckpt'], final_ckpt])
	return summary


if __name__ == "__main__":
	# Allow ``python scripts/train_three_stage.py ...`` as an alternative
	# entry, mirroring main.py's argparse so you can iterate without going
	# through main.py if you want.
	import argparse
	import warnings
	warnings.filterwarnings("ignore")
	parser = argparse.ArgumentParser(description="Three-stage env-aware training")
	# Re-use main.py's parser by importing it lazily; keeps this file thin.
	from main import _build_arg_parser, _prepare_args  # type: ignore
	parser = _build_arg_parser()
	Args = _prepare_args(parser)
	train_three_stage(Args)
