"""Raw user CSV to aligned model features, without dataset cleaning or splitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from project_root import resolve_project_root, resolve_path
from rna_lm_common import sha256_file, write_json
from feature_contract import load_feature_reference, verify_generation_sources, write_prepared_manifest


REQUIRED = ("sense_sequence", "sense_modifications", "antisense_sequence",
            "antisense_modifications", "mrna_sequence")
RESULT_FIELDS = ("input_row", "prediction_status", "error_code", "error_reason",
                 "predicted_score", "resolved_binding_site_start", "overhang_rule",
                 "sense_core", "antisense_core", "SS_overhang", "AS_overhang")


class RowError(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


@lru_cache(None)
def legacy_module(root, relative):
    path = Path(root) / "data/process_demo/scripts" / relative
    spec = importlib.util.spec_from_file_location("mute_legacy_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sequence_key(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def write_rows(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_input(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("CSV must have a header with unique column names")
        rows = list(reader)
    for index, row in enumerate(rows):
        row["input_row"] = index + 1
        row["sample_id"] = row.get("sample_id") or "row_{:06d}".format(index + 1)
        row.update(prediction_status="pending", error_code="", error_reason="", predicted_score="")
    return rows, list(dict.fromkeys(fields + ["sample_id"] + list(RESULT_FIELDS)))


def normalize_sequence(value, field):
    sequence = "".join(str(value or "").split()).upper().replace("T", "U")
    if not sequence:
        raise RowError("MISSING_SEQUENCE", field + " is required")
    invalid = sorted(set(sequence) - set("ACGUX"))
    if invalid:
        raise RowError("INVALID_NUCLEOTIDE", field + " contains unsupported characters: " + ",".join(invalid))
    return sequence


def prepare_sequence_identity(row, root, tokens):
    if None in row:
        raise RowError("INVALID_CSV_ROW", "row has more values than the CSV header")
    sense = normalize_sequence(row.get("sense_sequence"), "sense_sequence")
    antisense = normalize_sequence(row.get("antisense_sequence"), "antisense_sequence")
    mrna = normalize_sequence(row.get("mrna_sequence"), "mrna_sequence")
    modifications = []
    for strand, sequence in (("sense", sense), ("antisense", antisense)):
        values = str(row.get(strand + "_modifications") or "").split()
        if len(values) != len(sequence):
            raise RowError("MODIFICATION_LENGTH", "{} requires {} modification tokens, got {}".format(strand, len(sequence), len(values)))
        for position, token in enumerate(values, 1):
            if token not in tokens:
                raise RowError("UNKNOWN_MODIFICATION", "{} position {}: unsupported modification {!r}".format(strand, position, token))
        modifications.append(values)
    splitter = legacy_module(str(root), "remove_3prime_overhang.py")
    sc, ac, so, ao, st, at, rule = splitter.find_overhangs(sense, antisense)
    matcher = legacy_module(str(root), "utils/sense_filter.py")
    supplied = str(row.get("binding_site_start") or "").strip()
    if supplied:
        if not re.fullmatch(r"[+-]?\d+", supplied):
            raise RowError("INVALID_BINDING_SITE", "binding_site_start must be an integer")
        site = int(supplied)
        if not 0 <= site < len(mrna):
            raise RowError("INVALID_BINDING_SITE", "binding_site_start is outside the full mRNA")
        # Antisense 5' base is at the RIGHT end of the fixed 21-nt model center.
        center_start = site - 20
        window = matcher._build_window_63(center_start, mrna)
    else:
        first = matcher.stage1_match(sc, ac, mrna, sense_trim=19)
        if first is None:
            raise RowError("BINDING_SITE_NOT_FOUND", "automatic localization failed at stage 1")
        second = matcher.stage2_refine_pos(first[0], ac, mrna)
        if second is None:
            raise RowError("BINDING_SITE_NOT_FOUND", "automatic localization failed at stage 2")
        window, center_start = second
        site = center_start + 20
        if not 0 <= site < len(mrna):
            raise RowError("BINDING_SITE_NOT_FOUND", "automatic localization returned an out-of-range antisense coordinate")
    fragment, offset = matcher.build_spot_window_463_sliding(center_start, mrna)
    row.update(resolved_binding_site_start=site, overhang_rule=rule,
               sense_core=sc, antisense_core=ac, SS_overhang=so, AS_overhang=ao)
    return {"td_sequence": ac[:21], "siRNA": ac[:21].ljust(21, "X"), "sense": sc[:21].ljust(21, "X"),
            "mRNA": window, "fragment": fragment, "offset": offset,
            "sense_mods": modifications[0][:len(sc)][:21],
            "antisense_mods": modifications[1][:len(ac)][:21],
            "overhang_bases": ao, "overhang_mods": modifications[1][len(ac):]}


def prepare_row(row, root, tokens):
    item = prepare_sequence_identity(row, root, tokens)
    # Only tool-added positions are removed from TD; real terminal X is retained.
    td_input = pd.DataFrame([[item['td_sequence'], item['mRNA'], 0.0, 0]], columns=["siRNA", "mRNA", "label", "y"])
    td = legacy_module(str(root), "process.py").calculate_td(td_input, strip_padding=False).iloc[0]["td"]
    if len(td) != 24 or not np.isfinite(np.asarray(td, dtype=float)).all():
        raise RowError("TD_FAILED", "invalid thermodynamic features")
    item['td'] = td
    return item


def worker_python(override, name):
    if override:
        candidate = Path(override)
    elif name == "current":
        candidate = Path(sys.executable)
    else:
        candidate = Path(sys.prefix).parent / name / "bin/python"
    if not candidate.is_file():
        raise FileNotFoundError("feature interpreter missing: {}; specify its --*_python option".format(candidate))
    # The SPOT-RNA virtual environment uses a symlink to the system Python.
    return candidate.absolute() if name == "spot-rna" else candidate.resolve()


def run_worker(args, kind, requests):
    output = args.output_dir / kind
    output.mkdir(parents=True, exist_ok=True)
    request = output / "request.json"
    write_json(request, requests)
    names = {"chemistry": "current", "ernie": "ernie-rna-pilot", "spot": "spot-rna"}
    interpreter = worker_python(getattr(args, kind + "_python"), names[kind])
    device = args.spot_device if kind == "spot" else args.feature_device
    command = [str(interpreter), str(args.project_root / "scripts/feature_workers.py"),
               "--project_root", str(args.project_root), "--kind", kind,
               "--request", str(request), "--output_dir", str(output),
               "--device", device, "--threads", str(args.threads)]
    env = os.environ.copy()
    if kind == "spot" and device != "cpu":
        # TensorFlow's NVIDIA wheels ship shared libraries inside the Python environment.
        libraries = interpreter.parent.parent.glob("lib/python*/site-packages/nvidia/*/lib")
        library_paths = sorted(str(path) for path in libraries if path.is_dir())
        if library_paths:
            if env.get("LD_LIBRARY_PATH"):
                library_paths.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)
    print("[features] {}: {} unique inputs".format(kind, len(requests)), flush=True)
    with (output / "worker.log").open("w") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if process.returncode:
        raise RuntimeError("{} worker could not complete (exit {}); see {}".format(kind, process.returncode, output / "worker.log"))
    return json.loads((output / "status.json").read_text())


def prepare_features(args):
    os.environ["MUTE_ROOT"] = str(args.project_root)
    if args.output_dir.exists():
        raise FileExistsError("refusing to overwrite existing feature directory: " + str(args.output_dir))
    reference = load_feature_reference(args.project_root)
    source_hashes = verify_generation_sources(args.project_root, reference)
    args.output_dir.mkdir(parents=True)
    shutil.copy2(args.input_csv, args.output_dir / 'input.csv')
    rows, fields = read_input(args.input_csv)
    run_worker(args, "chemistry", {})
    with np.load(args.output_dir / "chemistry/chemistry.npz") as data:
        tokens = data["tokens"].tolist()
        chemistry = data["ecfp"].copy()
    token_ids = {token: index + 1 for index, token in enumerate(tokens)}
    chemistry = np.concatenate((np.zeros((1, 2048), dtype=np.uint8), chemistry))
    prepared = {}
    for index, row in enumerate(rows):
        try:
            missing_smiles = set(reference['metadata']['known_no_smiles_training_zero'])
            supplied = (str(row.get('sense_modifications') or '') + ' ' + str(row.get('antisense_modifications') or '')).split()
            missing = sorted(set(supplied) & missing_smiles)
            if missing:
                raise RowError('MISSING_SMILES', 'known modification has no SMILES; user inference rejects: ' + ', '.join(missing))
            item = prepare_row(row, args.project_root, token_ids)
            prepared[index] = item
        except RowError as error:
            row.update(prediction_status="error", error_code=error.code, error_reason=str(error))
    write_rows(args.output_dir / "rows.csv", rows, fields)
    spot_requests = {sequence_key(item["fragment"]): item["fragment"] for item in prepared.values()}
    ernie_requests = {sequence_key(item[field]): item[field] for item in prepared.values() for field in ("siRNA", "mRNA")}
    spot_status = run_worker(args, "spot", spot_requests) if spot_requests else {}
    ernie_status = run_worker(args, "ernie", ernie_requests) if ernie_requests else {}
    features = []
    feature_rows = []
    structure = legacy_module(str(args.project_root), "SPOT_RNA_features.py")
    model_rows = []
    for index, item in prepared.items():
        row = rows[index]
        try:
            keys = (("spot", sequence_key(item["fragment"]), spot_status),
                    ("ernie", sequence_key(item["siRNA"]), ernie_status),
                    ("ernie", sequence_key(item["mRNA"]), ernie_status))
            for kind, key, status in keys:
                if status[key]["status"] != "ok":
                    raise RowError(kind.upper() + "_FAILED", status[key]["reason"])
            matrix = np.load(args.output_dir / "spot" / (keys[0][1] + ".npy"))
            vectors = structure.compute_window_features(matrix, item["offset"], sequence=item["fragment"])
            spot = np.stack([vectors[name] for name in structure.FEATURE_ORDER], axis=-1)
            fp = []
            for strand in ("antisense", "sense"):
                ids = [token_ids[token] for token in item[strand + "_mods"]]
                fp.append(chemistry[ids + [0] * (21 - len(ids))])
            bases = ["XACGU".index(base) for base in item["overhang_bases"]]
            mods = [token_ids[token] for token in item["overhang_mods"]]
            base_ids = np.array(bases + [0] * (2 - len(bases)), dtype=np.int64)
            mod_ids = np.array(mods + [0] * (2 - len(mods)), dtype=np.int64)
            features.append({"td": np.asarray(item["td"], dtype=np.float32),
                             "antisense_fp": fp[0], "sense_fp": fp[1], "spot": spot,
                             "overhang_base_ids": base_ids, "overhang_modification_ids": mod_ids,
                             "sirna_lm": np.load(args.output_dir / "ernie" / (keys[1][1] + ".npy")),
                             "mrna_lm": np.load(args.output_dir / "ernie" / (keys[2][1] + ".npy"))})
            feature_rows.append(index)
            model_rows.append({"row_idx": len(model_rows), "input_row": index + 1,
                               "sample_id": row["sample_id"], "siRNA": item["siRNA"],
                               "sense": item["sense"], "mRNA": item["mRNA"],
                               "td": json.dumps(item["td"]), "SPOT_Features": json.dumps(spot.tolist()),
                               "antisense_modifications": " ".join(item["antisense_mods"]),
                               "sense_modifications": " ".join(item["sense_mods"]),
                               "AS_overhang": item["overhang_bases"],
                               "AS_overhang_modifications": " ".join(item["overhang_mods"]),
                               "fragment": item["fragment"], "offset": item["offset"]})
            row["prediction_status"] = "ready"
        except (RowError, ValueError) as error:
            row.update(prediction_status="error", error_code=getattr(error, "code", "FEATURE_FAILED"), error_reason=str(error))
    arrays = {key: np.stack([item[key] for item in features]) for key in features[0]} if features else {}
    arrays.update(input_indices=np.asarray(feature_rows, dtype=np.int64), modification_ecfp_table=chemistry,
                  modification_vocab=np.asarray(["<PAD>"] + tokens))
    np.savez_compressed(args.output_dir / "features.npz", **arrays)
    write_rows(args.output_dir / "rows.csv", rows, fields)
    model_fields = ["row_idx", "input_row", "sample_id", "siRNA", "sense", "mRNA", "td", "SPOT_Features", "antisense_modifications", "sense_modifications", "AS_overhang", "AS_overhang_modifications", "fragment", "offset"]
    write_rows(args.output_dir / "model_inputs.csv", model_rows, model_fields)
    runtimes={kind:json.loads((args.output_dir/kind/'runtime.json').read_text())
              for kind in ('chemistry','spot','ernie') if (args.output_dir/kind/'runtime.json').is_file()}
    # 空请求未启动的 worker 没有生成相应特征；参考版本须明确记录，不能冒充已执行。
    used={'chemistry'} | ({'spot','ernie'} if prepared else set())
    if set(runtimes)!=used:
        raise ValueError('实际特征 worker 缺少运行版本记录')
    for kind,actual in runtimes.items():
        if actual!=reference['metadata']['worker_runtimes'][kind]:
            raise ValueError('特征 worker 的实际运行版本与冻结规范不符: '+kind)
    write_prepared_manifest(args.output_dir, args.project_root, reference, len(rows), len(features), source_hashes, runtimes)
    write_json(args.output_dir/'worker_execution.json', {'executed':sorted(used),'actual_runtimes':runtimes})
    print("[features] ready={}, errors={}".format(len(features), len(rows) - len(features)), flush=True)
    return args.output_dir


def add_feature_arguments(parser):
    parser.add_argument("--input_csv", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--chemistry_python")
    parser.add_argument("--spot_python")
    parser.add_argument("--ernie_python")
    parser.add_argument("--feature_device", default="cpu")
    parser.add_argument("--spot_device", default="auto",
                        help="SPOT-RNA device: auto (GPU if visible, otherwise CPU), cpu, or cuda:N")
    parser.add_argument("--threads", type=int, default=2)


def resolve_feature_args(args):
    args.project_root = resolve_project_root(args.project_root)
    args.output_dir = resolve_path(args.output_dir, args.project_root)
    if args.input_csv is not None:
        args.input_csv = resolve_path(args.input_csv, args.project_root)
    return args


def main():
    parser = argparse.ArgumentParser(description="Prepare MUTE features from a user CSV")
    parser.add_argument("--project_root")
    add_feature_arguments(parser)
    args = resolve_feature_args(parser.parse_args())
    if args.input_csv is None:
        parser.error("--input_csv is required")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    try:
        prepare_features(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, "Feature preparation failed: {}\n".format(error))


if __name__ == "__main__":
    main()
