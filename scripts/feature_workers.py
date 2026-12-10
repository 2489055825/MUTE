"""Feature workers for chemistry, ERNIE-RNA, and SPOT-RNA."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np


def chemistry(args, requests):
    from feature_contract import load_feature_reference
    reference = load_feature_reference(args.project_root)
    tokens = sorted(reference['inference_supported'])
    lookup = {token: i for i, token in enumerate(reference['tokens'])}
    table = reference['ecfp'][[lookup[token] for token in tokens]]
    np.savez_compressed(str(args.output_dir / 'chemistry.npz'), tokens=np.asarray(tokens), ecfp=table)
    errors = {token: 'standard token has no SMILES; user inference rejects this input'
              for token in reference['metadata']['known_no_smiles_training_zero']}
    return {'unsupported': errors, 'token_count': len(tokens)}


def ernie(args, requests):
    import torch
    repo = args.project_root / "third_party/ERNIE-RNA/repository"
    sys.path.insert(0, str(repo))
    from extract_embedding import seq_to_index
    from src.utils import ErnieRNAOnestage, load_pretrained_ernierna, prepare_input_for_ernierna

    torch.set_num_threads(args.threads)
    checkpoint = args.project_root / "third_party/ERNIE-RNA/pilot_run_20260711/ernie_rna/checkpoint/ERNIE-RNA_pretrain.pt"
    model = ErnieRNAOnestage(load_pretrained_ernierna(
        str(checkpoint), {"data": str(repo / "src/dict")}).encoder).to(args.device)
    model.eval()
    status = {}
    with torch.no_grad():
        for key, sequence in requests.items():
            try:
                indices, lengths = seq_to_index([sequence])
                one, two = prepare_input_for_ernierna(indices[0], lengths[0])
                output = model(one.to(args.device), two.to(args.device), layer_idx=11)[0, 0]
                tokens = output[1:len(sequence) + 1].cpu().numpy().astype(np.float32)
                if tokens.shape != (len(sequence), 768) or not np.isfinite(tokens).all():
                    raise ValueError("invalid ERNIE token features")
                np.save(str(args.output_dir / (key + ".npy")), tokens)
                status[key] = {"status": "ok"}
            except (ValueError, RuntimeError) as error:
                status[key] = {"status": "error", "reason": str(error)}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return status


def spot(args, requests):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        # Use the asynchronous CUDA allocator for SPOT-RNA's large intermediate tensors.
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
    import tensorflow as tf

    tf1 = tf.compat.v1
    tf1.disable_v2_behavior()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    gpus = tf.config.list_physical_devices("GPU") if args.device != "cpu" else []
    gpu_index = None
    if args.device == "auto" and gpus:
        gpu_index = 0
    elif args.device not in ("auto", "cpu"):
        match = re.fullmatch(r"cuda:([0-9]+)", args.device)
        if match is None:
            raise ValueError("SPOT-RNA device must be auto, cpu, or cuda:N")
        gpu_index = int(match[1])
        if gpu_index >= len(gpus):
            raise RuntimeError("SPOT-RNA cannot use {}: TensorFlow sees {} GPU(s)".format(args.device, len(gpus)))
    config = tf1.ConfigProto(intra_op_parallelism_threads=args.threads,
                             inter_op_parallelism_threads=args.threads,
                             allow_soft_placement=True)
    if gpu_index is None:
        config.device_count["GPU"] = 0
    else:
        config.gpu_options.visible_device_list = str(gpu_index)
        config.gpu_options.allow_growth = True
    print("SPOT-RNA device: {}".format("cpu" if gpu_index is None else "cuda:{}".format(gpu_index)), flush=True)

    repo = args.project_root / "third_party/SPOT-RNA"
    sys.path.insert(0, str(repo))
    from utils.utils import create_tfr_files, output_mask

    tf1.logging.set_verbosity(tf1.logging.ERROR)
    (args.output_dir / "input_tfr_files").mkdir(exist_ok=True)
    status = {}
    outputs = {}
    for key, sequence in requests.items():
        fasta = args.output_dir / (key + ".fasta")
        fasta.write_text(">" + key + "\n" + sequence + "\n")
        try:
            create_tfr_files(str(fasta), str(args.output_dir), fasta.name)
            status[key] = {"status": "ok"}
            outputs[key] = []
        except (ValueError, tf.errors.OpError) as error:
            status[key] = {"status": "error", "reason": str(error)}

    for model_index in range(5):
        graph = tf.Graph()
        with graph.as_default(), tf1.Session(graph=graph, config=config) as session:
            if gpu_index is not None and not any(device.device_type == "GPU" for device in session.list_devices()):
                raise RuntimeError("SPOT-RNA could not initialize the selected GPU")
            prefix = str(repo / "SPOT-RNA-models" / ("model" + str(model_index)))
            saver = tf1.train.import_meta_graph(prefix + ".meta")
            saver.restore(session, prefix)
            initializer = graph.get_operation_by_name("make_initializer_2")
            prediction = graph.get_tensor_by_name("output_FC/fully_connected/BiasAdd:0")
            filename = graph.get_tensor_by_name("tensors_2/component_0:0")
            label_mask = graph.get_tensor_by_name("IteratorGetNext:4")
            for key, sequence in requests.items():
                if status[key]["status"] != "ok":
                    continue
                try:
                    if not np.triu(output_mask(sequence), 2).any():
                        outputs[key].append(np.zeros((len(sequence), len(sequence)), dtype=np.float32))
                        continue
                    record = args.output_dir / "input_tfr_files" / (key + ".fasta.tfrecords")
                    session.run(initializer, feed_dict={filename: [str(record)]})
                    raw, mask = session.run([prediction, label_mask], feed_dict={"dropout:0": 1})
                    probability = 1 / (1 + np.exp(-np.asarray(raw, dtype=np.float128)))
                    matrix = np.zeros((len(sequence), len(sequence)), dtype=np.float32)
                    indices = np.where(mask == 1)
                    matrix[indices] = probability.reshape(-1)
                    matrix *= output_mask(sequence)
                    outputs[key].append(matrix)
                except (ValueError, tf.errors.OpError) as error:
                    if gpu_index is not None and isinstance(error, tf.errors.OpError):
                        raise RuntimeError("SPOT-RNA GPU execution failed for window {}".format(key)) from error
                    status[key] = {"status": "error", "reason": str(error)}
        print("SPOT model {}/5 complete".format(model_index + 1), flush=True)
    for key, values in outputs.items():
        if status[key]["status"] != "ok":
            continue
        matrix = np.mean(values, axis=0)
        matrix += matrix.T.copy()
        np.fill_diagonal(matrix, 0)
        if not np.isfinite(matrix).all():
            status[key] = {"status": "error", "reason": "non-finite SPOT probability matrix"}
        else:
            np.save(str(args.output_dir / (key + ".npy")), matrix)
    return status


def runtime_metadata(kind):
    result = {'python':sys.version.split()[0], 'numpy':np.__version__}
    if kind == 'chemistry':
        from rdkit import rdBase
        result['rdkit'] = rdBase.rdkitVersion
    elif kind == 'ernie':
        import torch
        result['torch'] = torch.__version__
    elif kind == 'spot':
        import tensorflow as tf
        result['tensorflow'] = tf.__version__
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=Path, required=True)
    parser.add_argument("--kind", choices=("chemistry", "ernie", "spot"), required=True)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--probe_runtime", action="store_true")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.probe_runtime:
        print(json.dumps(runtime_metadata(args.kind),sort_keys=True))
        return
    if args.request is None or args.output_dir is None:
        parser.error('--request and --output_dir are required for generation')
    args.project_root = args.project_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requests = json.loads(args.request.read_text())
    status = {"chemistry": chemistry, "ernie": ernie, "spot": spot}[args.kind](args, requests)
    (args.output_dir / "runtime.json").write_text(json.dumps(runtime_metadata(args.kind),sort_keys=True)+"\n")
    (args.output_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
