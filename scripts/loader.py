import ast
import hashlib
import json
import math
import re
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils import data
import torch

from rna_lm_common import (
    DEFAULT_RNA_LM_ROOT,
    read_json,
    sha256_file,
    validate_array,
    validate_manifest,
)
from sequence_encoding import encode_sequence, normalize_sequence_encoding

_VERIFIED_FILE_SIGNATURES = set()


def _require_file_signature(path, expected):
    path = Path(path).resolve()
    before = path.stat()
    key = (str(path), before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns, expected)
    if key not in _VERIFIED_FILE_SIGNATURES:
        if sha256_file(path) != expected:
            raise ValueError('正式特征文件SHA256不符: ' + str(path))
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('正式特征文件在核对时变化: ' + str(path))
        _VERIFIED_FILE_SIGNATURES.add(key)


SPOT_WINDOW_SIZE = 63
SPOT_FEATURE_DIM = 8
OVERHANG_NUM_POSITIONS = 2
OVERHANG_SCHEMA_VERSION = 1
OVERHANG_BASE_VOCAB = ("<PAD>", "A", "C", "G", "U")


# =====================================================================
# ENV / CATEGORY (Cell_Type, Concentration) — config + strict encoding
# ---------------------------------------------------------------------
# These helpers are shared by the formal training pipeline so the encoding
# and validation rules live in one place.
# =====================================================================
ENV_IDS_COLUMN = "env_ids"
TIME_IDS_COLUMN = "time_ids"
TIME_RAW_COLUMN = "Time_of_administration"
TIME_ID_BY_HOUR = {24.0: 1, 48.0: 2, 72.0: 3}
TIME_STATUS_KNOWN = "known"
TIME_STATUS_MISSING = "missing"
TIME_STATUS_UNSEEN = "unseen"
NUM_TIME_IDS = 4

def load_env_config(config_path, project_root=None) -> dict:
    """严格读取新正式环境配置；不猜路径、不迁移旧版本。"""
    if config_path is None:
        raise ValueError('环境配置路径必填，不能回退到旧data_config')
    from environment_inputs import missing_environment_config
    config_path = Path(config_path)
    if not config_path.is_absolute():
        from project_root import resolve_project_root
        config_path = resolve_project_root(project_root) / config_path
    with config_path.open(encoding='utf-8') as handle:
        config = json.load(handle)
    return missing_environment_config(config, project_root=project_root)


def require_time_env_config(env_cfg: dict):
    """Return train-only time normalization statistics from an env config."""
    required = ("time_hour_mean", "time_hour_std")
    missing = [key for key in required if key not in env_cfg]
    if missing:
        raise KeyError(
            "time-aware environment conditioning requires keys "
            f"{missing} in data_config.json"
        )
    mean = float(env_cfg["time_hour_mean"])
    std = float(env_cfg["time_hour_std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError(
            "time_hour_mean/time_hour_std must be finite and "
            f"time_hour_std must be positive; got mean={mean}, std={std}"
        )
    return mean, std


def normalize_time_value(value):
    """Normalize a raw measurement-time value without changing its meaning."""
    text = "" if value is None else str(value).strip()
    if not text:
        return None, TIME_STATUS_MISSING
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)h", text)
    if match is None:
        return None, TIME_STATUS_UNSEEN
    hours = float(match.group(1))
    if hours not in TIME_ID_BY_HOUR:
        return hours, TIME_STATUS_UNSEEN
    return hours, TIME_STATUS_KNOWN


def encode_time_value(value, time_hour_mean, time_hour_std):
    """Encode measurement time as ``(time_id, time_z, status)``."""
    hours, status = normalize_time_value(value)
    if status != TIME_STATUS_KNOWN:
        return 0, 0.0, status
    if not math.isfinite(float(time_hour_std)) or float(time_hour_std) <= 0:
        raise ValueError("time_hour_std must be finite and positive")
    time_id = TIME_ID_BY_HOUR[float(hours)]
    time_z = (float(hours) - float(time_hour_mean)) / float(time_hour_std)
    return time_id, float(time_z), status


def load_label_positive_threshold(config_path) -> float:
    """Load the ground-truth label binarization threshold from data_config.json.

    Returns the value of ``label_positive_threshold`` (used as
    ``y = int(label > threshold)`` for the regression-to-binary conversion).
    Raises FileNotFoundError / KeyError if the config or the key is missing.
    """
    if config_path is None:
        raise ValueError('标签阈值配置路径必填')
    p = Path(config_path)
    with p.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "label_positive_threshold" not in cfg:
        raise KeyError(
            f"data config at {p} is missing key 'label_positive_threshold'. "
            f"请核对正式包配置，禁止静默使用默认阈值。"
        )
    return float(cfg["label_positive_threshold"])


def require_pred_threshold(Args) -> float:
    """Return ``Args.label_threshold`` as a float, raising if not provided.

    ``--label_threshold`` controls the *model prediction* binarization threshold
    (``pred_cls = int(pred_prob > threshold)``). It is intentionally required
    with no default so train/test runs always make the choice explicit.
    """
    threshold = getattr(Args, 'label_threshold', None)
    if threshold is None:
        raise ValueError(
            "--label_threshold is required: it controls the model prediction "
            "threshold used to binarize predicted probabilities "
            "(pred_cls = int(pred_prob > threshold)). Pass it explicitly, e.g. "
            "`--label_threshold 0.5`."
        )
    return float(threshold)


def parse_env_ids_column(df: pd.DataFrame, column: str = ENV_IDS_COLUMN) -> np.ndarray:
    """Parse the ``env_ids`` column (Python list literal strings) into a
    ``(N, 4) float64`` array — columns: ``cell_id, concentration_id,
    log_concentration, condition_id``.

    Float64 because log_concentration is a real-valued scalar; ids will be
    cast to long by ``__getitem__``.
    """
    if column not in df.columns:
        raise KeyError(
            f"env-aware loader requires column '{column}' in the dataframe. "
            f"Run data/process_demo/scripts/build_formal_package.py first."
        )
    out = np.zeros((len(df), 4), dtype=np.float64)
    for i, s in enumerate(df[column].tolist()):
        if not isinstance(s, str):
            raise ValueError(f"env_ids[{i}] is not a string: {s!r}")
        parsed = ast.literal_eval(s)
        if len(parsed) != 4:
            raise ValueError(
                f"env_ids[{i}] expected length 4 [cell_id, conc_id, log_conc, "
                f"cond_id], got {parsed!r}"
            )
        out[i] = parsed
    return out


def parse_time_ids_column(df: pd.DataFrame,
                          column: str = TIME_IDS_COLUMN) -> np.ndarray:
    """Parse ``time_ids`` into ``(N, 2)`` [time_id, time_z]."""
    if column not in df.columns:
        raise KeyError(
            f"time-aware env loader requires column '{column}' in the "
            "dataframe"
        )
    out = np.zeros((len(df), 2), dtype=np.float64)
    for i, value in enumerate(df[column].tolist()):
        if not isinstance(value, str):
            raise ValueError(f"time_ids[{i}] is not a string: {value!r}")
        parsed = ast.literal_eval(value)
        if len(parsed) != 2:
            raise ValueError(
                f"time_ids[{i}] expected length 2 [time_id, time_z], "
                f"got {parsed!r}"
            )
        time_id = int(parsed[0])
        time_z = float(parsed[1])
        if time_id < 0 or time_id >= NUM_TIME_IDS:
            raise ValueError(
                f"time_ids[{i}] time_id must be in [0, {NUM_TIME_IDS - 1}], "
                f"got {time_id}"
            )
        if not math.isfinite(time_z):
            raise ValueError(f"time_ids[{i}] time_z must be finite")
        if time_id == 0 and not math.isclose(time_z, 0.0, abs_tol=1e-8):
            raise ValueError(
                f"time_ids[{i}] missing/unseen time_id=0 requires time_z=0"
            )
        out[i] = (time_id, time_z)
    return out
# ===================== END ENV / CATEGORY HELPERS ====================


def parse_spot_features_column(values, sequences=None):
    """Parse a sequence of SPOT_Features cell strings into a stacked
    ``(N, 63, 8)`` ``float32`` array.

    Each cell is a nested-list string of shape (63, 8) produced by
    ``data/process_demo/scripts/SPOT_RNA_features.py``:
        ``[[p0_f1,...,p0_f8],[p1_f1,...,p1_f8],...,[p56_f1,...,p56_f8]]``.

    Empty / missing cells are filled with zeros so the bank stays aligned
    with the row index.
    """
    out = np.zeros((len(values), SPOT_WINDOW_SIZE, SPOT_FEATURE_DIM), dtype=np.float32)
    for i, s in enumerate(values):
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"缺少必需SPOT特征，row={i}；不能用全零替代失败")
        s = s.strip()
        parsed = ast.literal_eval(s)
        arr = np.asarray(parsed, dtype=np.float32)
        if arr.shape != (SPOT_WINDOW_SIZE, SPOT_FEATURE_DIM):
            raise ValueError(
                f"SPOT_Features at row {i} must be shape "
                f"({SPOT_WINDOW_SIZE},{SPOT_FEATURE_DIM}), got {arr.shape}"
            )
        out[i] = arr
    if sequences is not None:
        if len(sequences) != len(values):
            raise ValueError("SPOT sequence/feature row counts differ")
        for i, sequence in enumerate(sequences):
            if len(sequence) != SPOT_WINDOW_SIZE:
                raise ValueError("SPOT masking requires a 63-nt mRNA window")
            unknown = np.asarray(list(sequence)) == "X"
            out[i, unknown] = 0
    return out

structure_char = ['.', '(', ')']


def load_fingerprint_bank(npz_path: str, fp_type: str, strand: str = 'antisense'):
    """Load per-position molecular fingerprints from the *dense* npz produced by
    ``scripts/prepare_fingerprint.py``.

    Parameters
    ----------
    npz_path: path to ``*_dense.npz``
    fp_type:  one of ``{'maccs', 'ecfp'}``
    strand:   one of ``{'sense', 'antisense'}``

    Returns
    -------
    bank:          ndarray of shape ``(N_total, 21, fp_input_dim)``, dtype uint8
    fp_input_dim:  last-dim of the bank (166 for MACCS, 2048 for ECFP)
    """
    fp_type = fp_type.lower()
    strand = strand.lower()
    if fp_type not in ('maccs', 'ecfp'):
        raise ValueError(f"fp_type must be 'maccs' or 'ecfp', got {fp_type}")
    if strand not in ('sense', 'antisense'):
        raise ValueError(f"strand must be 'sense' or 'antisense', got {strand}")
    f = np.load(npz_path)
    key = f'{strand}_{fp_type}'
    if key not in f.files:
        raise KeyError(
            f"key '{key}' not found in {npz_path}; available keys: {f.files}"
        )
    bank = np.ascontiguousarray(f[key])  # (N, 21, D) uint8
    if bank.ndim != 3 or bank.shape[1] != 21:
        raise ValueError(
            f"unexpected fingerprint bank shape {bank.shape}, expected (N, 21, D)"
        )
    fp_input_dim = int(bank.shape[-1])
    return bank, fp_input_dim


def load_overhang_feature_bank(npz_path: str):
    """Load the canonical two-position Antisense overhang feature bank."""
    with np.load(npz_path, allow_pickle=False) as data_file:
        required = {
            'schema_version', 'row_idx', 'base_ids', 'modification_ids',
            'base_vocab', 'modification_vocab', 'modification_ecfp_table',
            'num_positions', 'ecfp_dim', 'ecfp_radius',
        }
        missing = sorted(required.difference(data_file.files))
        if missing:
            raise KeyError(
                f"overhang bank {npz_path} is missing keys {missing}; "
                f"available={data_file.files}"
            )
        schema_version = int(data_file['schema_version'])
        num_positions = int(data_file['num_positions'])
        row_idx = np.asarray(data_file['row_idx'], dtype=np.int64)
        base_ids = np.ascontiguousarray(data_file['base_ids'])
        modification_ids = np.ascontiguousarray(
            data_file['modification_ids']
        )
        base_vocab = tuple(str(value) for value in data_file['base_vocab'])
        modification_vocab = tuple(
            str(value) for value in data_file['modification_vocab']
        )
        modification_ecfp_table = np.ascontiguousarray(
            data_file['modification_ecfp_table'],
            dtype=np.float32,
        )
        ecfp_dim = int(data_file['ecfp_dim'])
        ecfp_radius = int(data_file['ecfp_radius'])

    if schema_version != OVERHANG_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported overhang bank schema {schema_version}; "
            f"expected {OVERHANG_SCHEMA_VERSION}"
        )
    if num_positions != OVERHANG_NUM_POSITIONS:
        raise ValueError(
            f"unexpected overhang positions {num_positions}; "
            f"expected {OVERHANG_NUM_POSITIONS}"
        )
    if not np.array_equal(row_idx, np.arange(len(row_idx), dtype=np.int64)):
        raise ValueError("overhang bank row_idx must be exactly 0..N-1")
    expected_shape = (len(row_idx), OVERHANG_NUM_POSITIONS)
    if base_ids.shape != expected_shape:
        raise ValueError(
            f"unexpected overhang base_ids shape {base_ids.shape}; "
            f"expected {expected_shape}"
        )
    if modification_ids.shape != expected_shape:
        raise ValueError(
            "unexpected overhang modification_ids shape "
            f"{modification_ids.shape}; expected {expected_shape}"
        )
    if not np.issubdtype(base_ids.dtype, np.integer):
        raise TypeError(f"overhang base IDs must be integers, got {base_ids.dtype}")
    if not np.issubdtype(modification_ids.dtype, np.integer):
        raise TypeError(
            "overhang modification IDs must be integers, got "
            f"{modification_ids.dtype}"
        )
    if base_vocab != OVERHANG_BASE_VOCAB:
        raise ValueError(
            f"unexpected overhang base vocabulary {base_vocab}; "
            f"expected {OVERHANG_BASE_VOCAB}"
        )
    if not modification_vocab or modification_vocab[0] != "<PAD>":
        raise ValueError("overhang modification vocabulary must start with <PAD>")
    if modification_ecfp_table.shape != (
        len(modification_vocab), ecfp_dim,
    ):
        raise ValueError(
            "unexpected overhang ECFP table shape "
            f"{modification_ecfp_table.shape}; expected "
            f"({len(modification_vocab)}, {ecfp_dim})"
        )
    if base_ids.size and (
        int(base_ids.min()) < 0 or int(base_ids.max()) >= len(base_vocab)
    ):
        raise ValueError("overhang base IDs are outside the vocabulary")
    if modification_ids.size and (
        int(modification_ids.min()) < 0
        or int(modification_ids.max()) >= len(modification_vocab)
    ):
        raise ValueError("overhang modification IDs are outside the vocabulary")
    if not np.array_equal(base_ids == 0, modification_ids == 0):
        raise ValueError(
            "overhang padding must match between base and modification IDs"
        )
    if not np.isfinite(modification_ecfp_table).all():
        raise ValueError("overhang ECFP table contains non-finite values")
    if np.any(modification_ecfp_table[0]):
        raise ValueError("overhang ECFP padding row must be all zeros")

    metadata = {
        'schema_version': schema_version,
        'num_positions': num_positions,
        'num_rows': len(row_idx),
        'num_bases': len(base_vocab),
        'num_modifications': len(modification_vocab),
        'ecfp_dim': ecfp_dim,
        'ecfp_radius': ecfp_radius,
    }
    return (
        base_ids,
        modification_ids,
        modification_ecfp_table,
        metadata,
    )

class data_process_loader(data.Dataset):
    def __init__(self, df_index, labels, y, df, dataset, root,
                 fp_bank=None, fp_row_col: str = 'row_idx',
                 sense_fp_bank=None, sense_col: str = 'sense',
                 use_sense_encoder: bool = False,
                 overhang_base_bank=None,
                 overhang_modification_bank=None,
                 overhang_row_col: str = 'row_idx',
                 use_spot: bool = False, spot_col: str = 'SPOT_Features',
                 zero_x_spot: bool = False,
                 ref_dataset: str = None,
                 use_env: bool = False, env_col: str = ENV_IDS_COLUMN,
                 use_env_time: bool = False,
                 time_col: str = TIME_IDS_COLUMN,
                 env_missing_config=None,
                 rna_lm_root: str = DEFAULT_RNA_LM_ROOT,
                 sequence_encoding: str = 'onehot', project_root=None):
        """        If ``fp_bank`` is not None it must be an ndarray of shape
        ``(N_total, 21, fp_input_dim)``. Each sample then looks up its
        fingerprint by ``int(df.iloc[idx][fp_row_col])`` and ``__getitem__``
        appends the fingerprint tensor to its return tuple. When ``fp_bank``
        is ``None`` the per-sample siRNA fingerprint is omitted.

        If ``use_spot=True`` the SPOT-RNA structural feature column
        (``spot_col``, default ``"SPOT_Features"``) is parsed once at init
        time into a ``(N, 63, 8) float32`` bank and ``__getitem__`` appends
        the corresponding ``(63, 8)`` tensor at the very end of its return
        tuple (after the fingerprint slot, when both are enabled).

        If ``use_env=True`` the env-category column (``env_col``, default
        ``"env_ids"``) is parsed once into a ``(N, 4)`` bank and
        ``__getitem__`` appends 4 scalars at the very end of the tuple, in
        order: ``cell_id (long)``, ``concentration_id (long)``,
        ``log_concentration (float32)``, ``condition_id (long)``. This column
        is produced by ``data/process_demo/scripts/build_formal_package.py``.

        Tuple layout returned by ``__getitem__`` (slots are independent):
            base 7-tuple: (siRNA, mRNA, siRNA_LLMemb, mRNA_LLMemb, label, y, td)
            + (siRNA_fp,)                               if fp_bank is not None
            + (overhang_base_ids, overhang_mod_ids)     if overhang is enabled
            + (sense,)                                  if use_sense_encoder is True
            + (sense_fp,)                               if sense_fp_bank is not None
            + (mRNA_spot,)                              if use_spot is True
            + (cell_id, conc_id, log_conc, cond_id)     if use_env is True
            + (time_id, time_z)                         if use_env_time is True

        ERNIE-RNA token representations are read from mmap-backed global banks.
        """
        self.labels = labels
        self.df_index = df_index
        self.y = y
        self.df = df
        self.dataset = dataset
        self.root = root
        self.project_root = project_root
        self.sequence_encoding = normalize_sequence_encoding(sequence_encoding)
        self.fp_bank = fp_bank
        self.fp_row_col = fp_row_col
        if self.fp_bank is not None and self.fp_row_col not in self.df.columns:
            raise ValueError(
                f"fp_bank is enabled but column '{self.fp_row_col}' is missing "
                f"in the dataframe (columns={list(self.df.columns)})"
            )
        self.sense_col = sense_col
        self.use_sense_encoder = bool(use_sense_encoder)
        self.sense_fp_bank = sense_fp_bank
        self.use_sense_fp = self.sense_fp_bank is not None
        if self.use_sense_encoder:
            if self.sense_col not in self.df.columns:
                raise ValueError(
                    f"sense input is enabled but column '{self.sense_col}' is "
                    f"missing (columns={list(self.df.columns)})"
                )
            sense_values = self.df[self.sense_col].astype(str)
            invalid = sense_values.map(
                lambda value: len(value) != 21
                or any(base not in "ACGUX" for base in value)
            )
            if invalid.any():
                first_index = invalid[invalid].index[0]
                value = self.df.loc[first_index, self.sense_col]
                raise ValueError(
                    f"sense input must contain exactly 21 characters from "
                    f"ACGUX; row {first_index} has {value!r}"
                )
        if self.sense_fp_bank is not None:
            if not self.use_sense_encoder:
                raise ValueError(
                    "sense_fp_bank requires use_sense_encoder=True"
                )
            if self.fp_row_col not in self.df.columns:
                raise ValueError(
                    f"sense_fp_bank is enabled but column '{self.fp_row_col}' "
                    "is missing"
                )
        self.overhang_base_bank = overhang_base_bank
        self.overhang_modification_bank = overhang_modification_bank
        self.overhang_row_col = overhang_row_col
        self.use_as_overhang = self.overhang_base_bank is not None
        if self.use_as_overhang != (
            self.overhang_modification_bank is not None
        ):
            raise ValueError(
                "overhang base and modification banks must be enabled together"
            )
        if (
            self.use_as_overhang
            and self.overhang_row_col not in self.df.columns
        ):
            raise ValueError(
                f"overhang bank is enabled but column "
                f"'{self.overhang_row_col}' is missing in the dataframe"
            )
        self.use_spot = bool(use_spot)
        self.spot_col = spot_col
        self.spot_bank = None
        if self.use_spot:
            if self.spot_col not in self.df.columns:
                raise ValueError(
                    f"use_spot=True but column '{self.spot_col}' is missing "
                    f"in the dataframe (columns={list(self.df.columns)})"
                )
            self.spot_bank = parse_spot_features_column(
                self.df[self.spot_col].values,
                sequences=self.df['mRNA'].values if zero_x_spot else None,
            )

        # ====== ENV / CATEGORY BANK ======
        # Parse env_ids once; samples just index into self.env_bank
        # at __getitem__ time. Each row is float64 [cell_id, conc_id,
        # log_conc, cond_id]; ids are cast to long, log_conc to float32.
        self.use_env = bool(use_env)
        self.env_col = env_col
        self.env_bank = None
        if self.use_env:
            self.env_bank = parse_env_ids_column(self.df, column=self.env_col)
            if env_missing_config is None or env_missing_config.get('environment_schema_version') != 3:
                raise ValueError('环境数据加载须显式提供schema3配置')
        self.use_env_time = bool(use_env_time)
        self.time_col = time_col
        self.time_bank = None
        if self.use_env_time:
            if not self.use_env:
                raise ValueError("use_env_time=True requires use_env=True")
            self.time_bank = parse_time_ids_column(
                self.df, column=self.time_col,
            )
        # =================================
        _ref = ref_dataset if ref_dataset else self.dataset
        self.rna_lm_root = str(rna_lm_root)
        self._load_rna_lm_store(_ref)

    def _load_rna_lm_store(self, ref_dataset):
        from project_root import resolve_project_root, resolve_path
        root = Path(self.rna_lm_root)
        ernie_dir = root / 'ernie'
        manifest = read_json(ernie_dir / 'manifest.json')
        validate_manifest(manifest, 'ernie')
        project_root = resolve_project_root(self.project_root)
        csv_path = resolve_path(manifest['dataset_files'][ref_dataset], project_root)
        _require_file_signature(csv_path, manifest['datasets'][ref_dataset])
        for filename, expected in manifest['files'].items():
            _require_file_signature(ernie_dir / filename, expected)
        self.ernie_sirna_bank = validate_array(ernie_dir / 'sirna_tokens.npy', manifest['sirna_shape'])
        self.ernie_mrna_bank = validate_array(ernie_dir / 'mrna_tokens.npy', manifest['mrna_shape'])
        spec = manifest['maps'][ref_dataset]
        map_path = ernie_dir / spec['path']
        _require_file_signature(map_path, spec['sha256'])
        with np.load(map_path, allow_pickle=False) as mapping:
            row_ids = mapping['row_idx']
            if len(row_ids) != spec['rows'] or len(set(row_ids.tolist())) != len(row_ids):
                raise ValueError('LM映射row_idx重复或数量不符')
            positions = {int(value): i for i, value in enumerate(row_ids)}
            aligned = []
            for _, row in self.df.iterrows():
                row_id = int(row['row_idx'])
                if row_id not in positions:
                    raise ValueError('LM映射中缺少样本row_idx: ' + str(row_id))
                index = positions[row_id]
                for field, name in [('siRNA','sirna_identity'),('mRNA','mrna_identity')]:
                    if hashlib.sha256(str(row[field]).encode()).hexdigest() != mapping[name][index]:
                        raise ValueError('LM样本序列身份冲突: ' + str(row_id) + '/' + field)
                aligned.append(index)
            self.ernie_sirna_idx = mapping['sirna_idx'][aligned].copy()
            self.ernie_mrna_idx = mapping['mrna_idx'][aligned].copy()
        for name, indices, size in [('AS', self.ernie_sirna_idx, len(self.ernie_sirna_bank)),('mRNA', self.ernie_mrna_idx,len(self.ernie_mrna_bank))]:
            if np.any(indices < 0) or np.any(indices >= size):
                raise ValueError(name + ' LM索引越界')

    def __len__(self):
        return len(self.df_index)
    def __getitem__(self, index):
        index = self.df_index[index]
        label = float(self.labels[index])
        y = np.int64(self.y[index])
        # siRNA
        siRNA_seq = self.df.iloc[index]['siRNA']
        siRNA_seq_list = [*siRNA_seq]
        siRNA_encoded = encode_sequence(
            siRNA_seq_list, self.sequence_encoding
        )
        siRNA = np.expand_dims(siRNA_encoded, axis=2).transpose([2, 1, 0])
        # mRNA
        mRNA_seq = self.df.iloc[index]['mRNA']
        mRNA_seq_list = [*mRNA_seq]
        mRNA_encoded = encode_sequence(
            mRNA_seq_list, self.sequence_encoding
        )
        mRNA = np.expand_dims(mRNA_encoded, axis=2).transpose([2, 1, 0])
        siRNA_LLMemb = np.array(
            self.ernie_sirna_bank[self.ernie_sirna_idx[index]], copy=True
        )
        mRNA_LLMemb = np.array(
            self.ernie_mrna_bank[self.ernie_mrna_idx[index]], copy=True
        )
        td = self.df.iloc[index]['td']
        td = torch.tensor([float(i) for i in td.split(',')])
        result = (siRNA, mRNA, siRNA_LLMemb, mRNA_LLMemb, label, y, td)
        if self.fp_bank is not None:
            row_idx = int(self.df.iloc[index][self.fp_row_col])
            if row_idx < 0 or row_idx >= self.fp_bank.shape[0]:
                raise IndexError(
                    f"row_idx {row_idx} out of range for fingerprint bank of "
                    f"size {self.fp_bank.shape[0]}"
                )
            siRNA_fp = torch.from_numpy(
                np.asarray(self.fp_bank[row_idx], dtype=np.float32)
            )  # (21, fp_input_dim)
            result = result + (siRNA_fp,)
        if self.use_as_overhang:
            row_idx = int(self.df.iloc[index][self.overhang_row_col])
            if row_idx < 0 or row_idx >= self.overhang_base_bank.shape[0]:
                raise IndexError(
                    f"row_idx {row_idx} out of range for overhang bank of "
                    f"size {self.overhang_base_bank.shape[0]}"
                )
            overhang_base_ids = torch.from_numpy(
                np.asarray(self.overhang_base_bank[row_idx], dtype=np.int64)
            )
            overhang_modification_ids = torch.from_numpy(
                np.asarray(
                    self.overhang_modification_bank[row_idx],
                    dtype=np.int64,
                )
            )
            result = result + (
                overhang_base_ids,
                overhang_modification_ids,
            )
        if self.use_sense_encoder:
            sense_seq = self.df.iloc[index][self.sense_col]
            sense_encoded = encode_sequence(
                [*sense_seq], self.sequence_encoding
            )
            sense = np.expand_dims(sense_encoded, axis=2).transpose([2, 1, 0])
            result = result + (sense,)
        if self.sense_fp_bank is not None:
            row_idx = int(self.df.iloc[index][self.fp_row_col])
            if row_idx < 0 or row_idx >= self.sense_fp_bank.shape[0]:
                raise IndexError(
                    f"row_idx {row_idx} out of range for sense fingerprint "
                    f"bank of size {self.sense_fp_bank.shape[0]}"
                )
            sense_fp = torch.from_numpy(
                np.asarray(self.sense_fp_bank[row_idx], dtype=np.float32)
            )
            result = result + (sense_fp,)
        if self.use_spot:
            mRNA_spot = torch.from_numpy(self.spot_bank[index])  # (63, 8)
            result = result + (mRNA_spot,)
        # ====== ENV / CATEGORY PER-SAMPLE TENSORS ======
        if self.use_env:
            row = self.env_bank[index]  # [cell_id, conc_id, log_conc, cond_id]
            cell_id = torch.tensor(int(row[0]), dtype=torch.long)
            conc_id = torch.tensor(int(row[1]), dtype=torch.long)
            log_conc = torch.tensor(float(row[2]), dtype=torch.float32)
            cond_id = torch.tensor(int(row[3]), dtype=torch.long)
            result = result + (cell_id, conc_id, log_conc, cond_id)
            if self.use_env_time:
                time_row = self.time_bank[index]  # [time_id, time_z]
                time_id = torch.tensor(int(time_row[0]), dtype=torch.long)
                time_z = torch.tensor(float(time_row[1]), dtype=torch.float32)
                result = result + (time_id, time_z)
        # ===============================================
        return result




# =====================================================================
# Shared batch-unpacking helper
# ---------------------------------------------------------------------
# All training / testing scripts use the same dataset tuple layout:
#   base 7-tuple
#   + (siRNA_fp,)                                     if has_fp
#   + (overhang_base_ids, overhang_mod_ids)           if has_as_overhang
#   + (sense,)                                        if has_sense_encoder
#   + (sense_fp,)                                     if has_sense_fp
#   + (mRNA_spot,)                                    if has_spot
#   + (cell_id, conc_id, log_conc, cond_id)           if has_env
#   + (time_id, time_z)                               if has_env_time
# This helper returns the optional tensors (already moved to ``device``)
# so the training loop can stay short.
# =====================================================================
def extras_from_batch(data_tuple, device, has_fp: bool,
                      has_sense_encoder: bool, has_sense_fp: bool,
                      has_spot: bool, has_env: bool,
                      has_env_time: bool = False,
                      has_as_overhang: bool = False):
    idx = 7
    siRNA_fp = None
    sense = None
    sense_fp = None
    mRNA_spot = None
    env_inputs = None
    overhang_inputs = None
    if has_fp:
        siRNA_fp = data_tuple[idx].to(device, non_blocking=True)
        idx += 1
    if has_as_overhang:
        overhang_inputs = (
            data_tuple[idx].to(
                device, dtype=torch.long, non_blocking=True
            ),
            data_tuple[idx + 1].to(
                device, dtype=torch.long, non_blocking=True
            ),
        )
        idx += 2
    if has_sense_encoder:
        sense = data_tuple[idx].to(device, non_blocking=True)
        idx += 1
    if has_sense_fp:
        sense_fp = data_tuple[idx].to(device, non_blocking=True)
        idx += 1
    if has_spot:
        mRNA_spot = data_tuple[idx].to(device, non_blocking=True)
        idx += 1
    if has_env:
        # Base env slots: celltype_id, concentration_id, log_concentration,
        # condition_id. Time-aware datasets append time_id and time_z.
        env_inputs = (
            data_tuple[idx].to(device, non_blocking=True),
            data_tuple[idx + 1].to(device, non_blocking=True),
            data_tuple[idx + 2].to(device, non_blocking=True),
            data_tuple[idx + 3].to(device, non_blocking=True),
        )
        idx += 4
        if has_env_time:
            env_inputs = env_inputs + (
                data_tuple[idx].to(device, non_blocking=True),
                data_tuple[idx + 1].to(device, non_blocking=True),
            )
            idx += 2
    return (
        siRNA_fp, sense, sense_fp,
        mRNA_spot, env_inputs, overhang_inputs,
    )


def has_env_dataset(ds) -> bool:
    """Whether a (possibly wrapped) dataset emits the env-category trailing slots."""
    return bool(getattr(ds, "use_env", False))


def has_env_time_dataset(ds) -> bool:
    """Whether a dataset emits the two time-conditioning trailing slots."""
    return bool(getattr(ds, "use_env_time", False))


def has_as_overhang_dataset(ds) -> bool:
    """Whether a dataset emits Antisense overhang IDs."""
    return bool(getattr(ds, "use_as_overhang", False))
