#!/usr/bin/env python3
"""
SPOT_RNA_features.py

Compute SPOT-RNA-derived structural features for every siRNA-target row.

Pipeline per row
----------------
1. Read the row from the raw input CSV (``data/process_demo/input_raw/<NAME>/<NAME>_{train,valid}.csv``).
   Required columns:
       - ``Full_mRNA`` -- SPOT-RNA fragment name (e.g. ``mRNA17``); the
         corresponding ``<Full_mRNA>.prob`` file lives under the new
         per-dataset ``data/SPOT_RNA/result/<NAME>/`` directory.
       - ``SPOT_window_start`` -- 0-based start index of the 63 nt
         target window inside the 463 nt fragment. Produced by
         ``SPOT_RNA_process.py``. We do **not** re-run the sense_filter
         here; we trust the upstream offset.
2. Load the SPOT-RNA upper-triangular probability matrix
   ``data/SPOT_RNA/result/<NAME>/<Full_mRNA>.prob`` (cached per fragment).
   The matrix is symmetrised in memory (``P = P + P.T``); the main
   diagonal stays 0. Indexing is 0-based; row ``i`` corresponds to
   nucleotide ``i`` of the 463 nt fragment, so ``matrix[SPOT_window_start]``
   is the first nucleotide of the 63 nt target window.
3. For each of the 63 target positions, compute eight per-position
   features (``top3_mean``, ``top5_mean``, ``unpaired_prob``, ``entropy``,
   ``local_pair_sum``, ``distal_pair_sum``, ``local_max``, ``distal_max``).
   See ``data/SPOT_RNA/features说明.md`` for definitions. Window positions
   that fall outside ``[0, L)`` (only possible if the fragment is shorter
   than 463 nt or the offset is invalid) are filled with 0.

Outputs
-------
(a) Per-feature CSV at ``data/SPOT_RNA/features/<NAME>_{train,valid}.csv``
    - Original raw-input columns are preserved.
    - Eight new columns are appended (``top3_mean``, ``top5_mean``, ...).
    - Each value is a comma-joined 63-element vector
      (same string format as the existing ``td`` column).

(b) Single SPOT_Features column appended to (and overwriting)
    ``data/<NAME>_{train,valid}.csv``.
    - Stored as a nested-list string: ``[[p1_f1,...,p1_f8],[p2_f1,...,p2_f8],...]``.
    - Outer list has 63 elements (one per target-window position); each inner list
      has 8 elements (one per feature, in FEATURE_ORDER).

For a versioned CSV whose mRNA window is unchanged (for example the duplex
CSV that only inserts ``sense``), ``--reuse_spot_csv_dir`` reuses the existing
S10 output after strict ``row_idx``, ``mRNA``, ``Full_mRNA`` and
``SPOT_window_start`` equality checks. It never reuses by row position alone.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.sense_filter import WINDOW_63  # noqa: E402

_ROOT = os.environ.get("MUTE_ROOT")
if not _ROOT:
    raise ValueError("set MUTE_ROOT before running the preprocessing feature step")
REPO_ROOT = Path(_ROOT).expanduser().resolve()

FEATURE_ORDER: Tuple[str, ...] = (
    "top3_mean",
    "top5_mean",
    "unpaired_prob",
    "entropy",
    "local_pair_sum",
    "distal_pair_sum",
    "local_max",
    "distal_max",
)

DEFAULT_DATASET = "Hep3B_10nM"
DEFAULT_INPUT_RAW_DIR = REPO_ROOT / "data" / "process_demo" / "input_raw" / DEFAULT_DATASET
DEFAULT_PROB_DIR = REPO_ROOT / "data" / "SPOT_RNA" / "result" / DEFAULT_DATASET
DEFAULT_FEATURES_DIR = REPO_ROOT / "data" / "SPOT_RNA" / "features"
DEFAULT_DATA_DIR = REPO_ROOT / "data"


def load_symmetric_prob(prob_path: Path) -> np.ndarray:
    """Read an upper-triangular prob file and return the symmetrised matrix.

    The file stores an L x L matrix as tab-separated text where entries with
    ``i >= j`` are zero. We read it with pandas (much faster than np.loadtxt
    for large files) and then symmetrise via ``M = M + M.T``. The diagonal
    is forced to 0 to match the upstream convention. Indexing is 0-based:
    ``matrix[i, j]`` is the pairing probability between nucleotides ``i``
    and ``j`` of the input fragment (which, in the new pipeline, is the
    463 nt fragment produced by ``SPOT_RNA_process.py``).
    """
    matrix = pd.read_csv(
        prob_path,
        sep="\t",
        header=None,
        dtype=np.float32,
        engine="c",
    ).to_numpy(copy=False)

    if matrix.ndim != 2:
        raise ValueError(f"Unexpected prob shape from {prob_path}: {matrix.shape}")
    n_rows, n_cols = matrix.shape
    if n_cols == n_rows + 1 and np.all(np.isnan(matrix[:, -1])):
        matrix = matrix[:, :-1]
        n_cols = matrix.shape[1]
    if n_rows != n_cols:
        raise ValueError(
            f"prob matrix is not square: {prob_path} has shape {matrix.shape}"
        )

    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 0.0)
    return matrix


def compute_window_features(
    matrix: np.ndarray,
    start: int,
    window_size: int = WINDOW_63,
    sequence: str = None,
) -> Dict[str, np.ndarray]:
    """Compute the 8 per-position features over a window on a symmetric prob matrix.

    Positions in the window that fall outside ``[0, L)`` are returned as 0
    for every feature. In the new 463 nt pipeline this should not happen
    when ``SPOT_window_start`` is the value written by SPOT_RNA_process.py;
    the guard is kept defensively.
    """
    length = matrix.shape[0]
    if sequence is not None and len(sequence) != length:
        raise ValueError("SPOT sequence length does not match probability matrix")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("SPOT probability matrix contains invalid values")
    end = start + window_size

    feats: Dict[str, np.ndarray] = {
        name: np.zeros(window_size, dtype=np.float32) for name in FEATURE_ORDER
    }

    local_lo = max(0, start)
    local_hi = min(length, end)

    if local_lo >= local_hi:
        return feats

    for k in range(window_size):
        gi = start + k
        if gi < 0 or gi >= length:
            continue
        if sequence is not None and sequence[gi].upper() == 'X':
            continue

        row = matrix[gi]

        if length >= 5:
            top5_idx = np.argpartition(row, -5)[-5:]
            top5_vals = np.sort(row[top5_idx])[::-1]
            feats["top3_mean"][k] = top5_vals[:3].mean()
            feats["top5_mean"][k] = top5_vals.mean()
        else:
            sorted_desc = np.sort(row)[::-1]
            feats["top3_mean"][k] = sorted_desc[: min(3, length)].mean()
            feats["top5_mean"][k] = sorted_desc[: min(5, length)].mean()

        row_sum = float(row.sum())
        feats["unpaired_prob"][k] = max(0.0, 1.0 - row_sum)

        if row_sum > 0.0:
            q = row / row_sum
            nz = q > 0
            feats["entropy"][k] = float(-np.sum(q[nz] * np.log(q[nz])))

        local_sum = float(row[local_lo:local_hi].sum())
        feats["local_pair_sum"][k] = local_sum
        feats["distal_pair_sum"][k] = max(0.0, row_sum - local_sum)

        if local_hi > local_lo:
            feats["local_max"][k] = float(row[local_lo:local_hi].max())

        if local_lo > 0 or local_hi < length:
            distal_max = 0.0
            if local_lo > 0:
                distal_max = max(distal_max, float(row[:local_lo].max()))
            if local_hi < length:
                distal_max = max(distal_max, float(row[local_hi:].max()))
            feats["distal_max"][k] = distal_max

    return feats


def vector_to_string(vec: np.ndarray) -> str:
    return ",".join(f"{float(v):.6f}" for v in vec)


def reuse_spot_features(
    target_csv: Path,
    source_csv: Path,
    spot_features_col: str = "SPOT_Features",
) -> None:
    """Reuse an unchanged split's S10 output after strict row/window checks."""
    target = pd.read_csv(target_csv, dtype=str, keep_default_na=False)
    source = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    common_required = {"row_idx", "mRNA", "Full_mRNA", "SPOT_window_start"}
    for path, frame, required in (
        (target_csv, target, common_required),
        (source_csv, source, common_required | {spot_features_col}),
    ):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing columns required for reuse: {missing}")
        if frame["row_idx"].duplicated().any():
            raise ValueError(f"{path} contains duplicate row_idx values")

    source_by_row = source.set_index("row_idx", drop=False)
    missing_rows = sorted(set(target["row_idx"]).difference(source_by_row.index))
    if missing_rows:
        raise ValueError(
            f"{source_csv} is missing {len(missing_rows)} row_idx values; "
            f"first={missing_rows[:5]}"
        )
    aligned = source_by_row.loc[target["row_idx"]].reset_index(drop=True)
    for column in ("mRNA", "Full_mRNA", "SPOT_window_start"):
        mismatch = target[column].to_numpy() != aligned[column].to_numpy()
        if mismatch.any():
            first = int(np.flatnonzero(mismatch)[0])
            raise ValueError(
                f"cannot reuse SPOT features: {column} differs at target row "
                f"{first} (row_idx={target.iloc[first]['row_idx']})"
            )
    if aligned[spot_features_col].eq("").any():
        raise ValueError(f"{source_csv} contains empty {spot_features_col} values")

    target[spot_features_col] = aligned[spot_features_col].to_numpy()
    target.to_csv(target_csv, index=False)
    print(
        f"[SPOT_RNA_features] reused {spot_features_col} by row_idx: "
        f"{source_csv} -> {target_csv} ({len(target)} rows)",
        flush=True,
    )


def process_split(
    raw_csv: Path,
    out_features_csv: Path,
    out_overwrite_csv: Path | None,
    prob_dir: Path,
    full_mrna_col: str = "Full_mRNA",
    window_start_col: str = "SPOT_window_start",
    spot_features_col: str = "SPOT_Features",
) -> None:
    """Process one CSV split (train or test).

    The raw CSV is expected to already carry ``Full_mRNA`` and
    ``SPOT_window_start`` (both written by ``SPOT_RNA_process.py``); we no
    longer re-run the sense_filter here.

    Writes the per-feature CSV to ``out_features_csv`` and (if
    ``out_overwrite_csv`` is provided and exists) appends ``SPOT_Features``
    to that file in-place using ``row_idx`` as the join key.
    """
    raw_df = pd.read_csv(raw_csv, dtype=str, keep_default_na=False)
    required = {"row_idx", "mRNA", full_mrna_col, window_start_col}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(
            f"{raw_csv} is missing required columns: {sorted(missing)}. "
            "Run SPOT_RNA_process.py first to populate Full_mRNA and "
            "SPOT_window_start."
        )

    if raw_df['row_idx'].eq('').any() or raw_df['row_idx'].duplicated().any():
        raise ValueError('内部SPOT来源row_idx缺失或重复')
    matrix_cache: Dict[str, np.ndarray] = {}
    feature_strings: Dict[str, List[str]] = {name: [] for name in FEATURE_ORDER}
    spot_strings: List[str] = []
    skipped_rows: List[int] = []

    for idx, row in raw_df.iterrows():
        full_name = (row.get(full_mrna_col, "") or "").strip()
        offset_raw = (row.get(window_start_col, "") or "").strip()

        if not full_name or not offset_raw:
            raise ValueError(f"row_idx={row['row_idx']}: 缺少必需SPOT片段或窗口来源")

        try:
            start = int(offset_raw)
        except ValueError as exc:
            raise ValueError(
                f"row {idx}: {window_start_col}={offset_raw!r} is not an integer."
            ) from exc

        if full_name not in matrix_cache:
            prob_path = prob_dir / f"{full_name}.prob"
            if not prob_path.exists():
                raise FileNotFoundError(f"row_idx={row['row_idx']}: SPOT概率来源缺失: {prob_path}")
            matrix_cache[full_name] = load_symmetric_prob(prob_path)
            print(
                f"[SPOT_RNA_features]   loaded {prob_path.name} "
                f"shape={matrix_cache[full_name].shape}",
                flush=True,
            )

        matrix = matrix_cache[full_name]
        feats = compute_window_features(matrix, start)

        for name in FEATURE_ORDER:
            feature_strings[name].append(vector_to_string(feats[name]))

        feat_matrix = [feats[name] for name in FEATURE_ORDER]
        nested = (
            "["
            + ",".join(
                "[" + ",".join(f"{float(feat_matrix[fi][k]):.6f}" for fi in range(len(FEATURE_ORDER))) + "]"
                for k in range(WINDOW_63)
            )
            + "]"
        )
        spot_strings.append(nested)

    out_features_csv.parent.mkdir(parents=True, exist_ok=True)
    per_feature_df = raw_df.copy()
    for name in FEATURE_ORDER:
        per_feature_df[name] = feature_strings[name]
    per_feature_df.to_csv(out_features_csv, index=False)
    print(
        f"[SPOT_RNA_features] wrote per-feature CSV -> {out_features_csv} "
        f"({len(per_feature_df)} rows, {len(skipped_rows)} skipped)",
        flush=True,
    )

    if out_overwrite_csv is not None:
        if not out_overwrite_csv.exists():
            raise FileNotFoundError('SPOT目标文件不存在: ' + str(out_overwrite_csv))
        target_df = pd.read_csv(out_overwrite_csv, dtype=str, keep_default_na=False)
        required_identity = ['row_idx', 'mRNA', full_mrna_col, window_start_col]
        if any(name not in target_df.columns for name in required_identity):
            raise ValueError('SPOT目标缺少内部样本身份字段；禁止按位置回退')
        if target_df['row_idx'].eq('').any() or target_df['row_idx'].duplicated().any():
            raise ValueError('SPOT目标row_idx缺失或重复')
        by_id = raw_df.copy()
        by_id[spot_features_col] = spot_strings
        by_id = by_id.set_index('row_idx', drop=False)
        if not set(target_df['row_idx']).issubset(by_id.index):
            raise ValueError('SPOT目标存在来源中缺少的row_idx')
        aligned = by_id.loc[target_df['row_idx']].reset_index(drop=True)
        for name in required_identity[1:]:
            if not np.array_equal(target_df[name].to_numpy(), aligned[name].to_numpy()):
                raise ValueError('SPOT样本身份冲突: ' + name)
        target_df[spot_features_col] = aligned[spot_features_col].to_numpy()

        target_df.to_csv(out_overwrite_csv, index=False)
        print(
            f"[SPOT_RNA_features] appended {spot_features_col} -> {out_overwrite_csv}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute SPOT-RNA structural features per 63 nt target window (463 nt fragment input).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Dataset name (used to derive default paths).",
    )
    parser.add_argument(
        "--input_raw_dir",
        default=None,
        help="Directory containing <dataset>_train.csv and <dataset>_valid.csv. "
        "Defaults to data/process_demo/input_raw/<dataset>.",
    )
    parser.add_argument(
        "--prob_dir",
        default=None,
        help="Directory containing SPOT-RNA <Full_mRNA>.prob files. "
        "Defaults to data/SPOT_RNA/result/<dataset>.",
    )
    parser.add_argument(
        "--features_dir",
        default=str(DEFAULT_FEATURES_DIR),
        help="Output directory for the per-feature CSVs.",
    )
    parser.add_argument(
        "--data_dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory holding the <dataset>_{train,valid}.csv that should be "
        "overwritten with an extra SPOT_Features column.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        help="Splits to process.",
    )
    parser.add_argument(
        "--file_suffix",
        default="",
        help="Optional suffix after the split name, for example _duplex.",
    )
    parser.add_argument(
        "--reuse_spot_csv_dir",
        default=None,
        help=(
            "Optional directory containing baseline <dataset>_<split>.csv "
            "files. Reuse SPOT_Features only after strict row_idx, mRNA, "
            "Full_mRNA, and SPOT_window_start equality checks."
        ),
    )
    parser.add_argument(
        "--no_overwrite",
        action="store_true",
        help="If set, skip writing back to data/<dataset>_{train,valid}.csv.",
    )
    args = parser.parse_args()

    input_raw_dir = Path(
        args.input_raw_dir
        if args.input_raw_dir is not None
        else REPO_ROOT / "data" / "process_demo" / "input_raw" / args.dataset
    )
    prob_dir = Path(
        args.prob_dir
        if args.prob_dir is not None
        else REPO_ROOT / "data" / "SPOT_RNA" / "result" / args.dataset
    )
    features_dir = Path(args.features_dir)
    data_dir = Path(args.data_dir)
    reuse_spot_csv_dir = (
        Path(args.reuse_spot_csv_dir)
        if args.reuse_spot_csv_dir is not None else None
    )

    if reuse_spot_csv_dir is None and not prob_dir.exists():
        raise FileNotFoundError(f"prob_dir not found: {prob_dir}")

    for split in args.splits:
        raw_csv = input_raw_dir / f"{args.dataset}_{split}{args.file_suffix}.csv"
        if not raw_csv.exists():
            print(f"[SPOT_RNA_features] missing raw CSV, skipping: {raw_csv}")
            continue

        out_features_csv = (
            features_dir / f"{args.dataset}_{split}{args.file_suffix}.csv"
        )
        out_overwrite_csv = (
            None
            if args.no_overwrite
            else data_dir / f"{args.dataset}_{split}{args.file_suffix}.csv"
        )

        print(f"[SPOT_RNA_features] === {split} ===", flush=True)
        print(f"[SPOT_RNA_features] raw CSV: {raw_csv}", flush=True)
        if reuse_spot_csv_dir is not None:
            if out_overwrite_csv is None:
                raise ValueError(
                    "--reuse_spot_csv_dir cannot be combined with --no_overwrite"
                )
            source_csv = reuse_spot_csv_dir / f"{args.dataset}_{split}.csv"
            if not source_csv.exists():
                raise FileNotFoundError(
                    f"SPOT reuse source CSV not found: {source_csv}"
                )
            reuse_spot_features(out_overwrite_csv, source_csv)
            continue
        process_split(
            raw_csv=raw_csv,
            out_features_csv=out_features_csv,
            out_overwrite_csv=out_overwrite_csv,
            prob_dir=prob_dir,
        )


if __name__ == "__main__":
    main()
