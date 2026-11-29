# Retrain MUTE on MIB

The MIB data package supplies the raw and standardized metadata, the frozen
train, validation and test sets, and the precomputed training features. The
same package covers both `formal80` (Test-I) and `strict80` (Test-II).

[The file list with SHA-256 checksums](data/MIB_FILES.sha256) identifies the
external files and their paths relative to the repository root. Place these files
at those paths after downloading the MIB package. The association files and
model-bound configuration included in the Git checkout are used with this
data version.

```bash
cd "$MUTE_ROOT"
sha256sum -c data/MIB_FILES.sha256
```

| MIB split | Training | Validation | Test |
|---|---:|---:|---:|
| formal80 | 31,975 | 3,994 | 3,993 |
| strict80 | 31,975 | 3,995 | 3,992 |

## Start a training run

Use the `mute` environment. The following command starts the three-stage
training sequence (intrinsic, environment calibration, and joint fine-tuning)
from the prepared MIB data. Set `split` to `formal80` or `strict80`, and run each
seed independently if training an ensemble. The official seeds were
`0`, `42`, `2026`, `3407`, and `1337`.

```bash
split=strict80
seed=42
package="data/reference/overhang_shared_site_20260802/$split"

python "$MUTE_ROOT/scripts/main.py" \
  --project_root "$MUTE_ROOT" \
  --formal_config configs/formal_architecture.json \
  --three_stage \
  --datasets "MIB_ss_${split}_train" "MIB_ss_${split}_valid" \
  --path "$package/data" \
  --env_config "$package/features/data_config_MIB_ss_${split}.json" \
  --cuda 0 --seed "$seed" --label_threshold 0.6 \
  --fp_npz "$package/features/fingerprint/MIB_ss/fingerprints_21nt_dense.npz" \
  --rna_lm_root "$package/features/RNA_LM/${split}_v1" \
  --zero_x_spot \
  --output_dir "result/training/${split}_seed${seed}" \
  --run_name "MUTE_${split}_seed${seed}"
```

The architecture configuration supplies the remaining official training
parameters. Use a separate output directory for each run. The dataset config
defines label binarization and the environment vocabulary for each split. The
`--label_threshold 0.6` option is the prediction classification threshold.
