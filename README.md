# MUTE

MUTE predicts knockdown efficiency for chemically modified siRNAs. This
repository includes the current model, inference and training code, and the
official five-seed checkpoints for each MIB split.

## Setup

The main environment is defined in [environment.yml](environment.yml). The
verified platform is Linux x86-64.

```bash
conda env create -f environment.yml
conda activate mute
export MUTE_ROOT="$PWD"
```

## Inference and retraining

- [Inference](INFERENCE.md) describes CSV inputs and inference using prepared
  features. `strict80` (Test-II) is the default ensemble. Pass
  `--model_split formal80` to use Test-I.
- [Retraining on MIB](MIB.md) describes the separately distributed MIB files
  and the command for either split.
- [Two-row CSV example](data/inference_examples/patent_example.csv) contains two
  inference inputs from WO2025096355A1.

**Private review status.** This snapshot supports inference with matching
prepared features. The SMILES source workbook required by the CSV feature
generation check is pending. The MIB data package is distributed separately.

## MIB data package

Download the complete MIB retraining package from NJU Box.

- [NJU Box file page](https://box.nju.edu.cn/f/83774377e0f3460e8522/)
- [Direct download](https://box.nju.edu.cn/seafhttp/f/83774377e0f3460e8522/?op=view)

After downloading, extract `MUTE_MIB_20261128.zip` into the MUTE project root.
The archive preserves paths beginning with `data/`, so the files are placed in
the locations expected by the training and inference workflows.

## Licenses

MUTE source code is under the [MIT License](LICENSE). The official MUTE model
checkpoints at the paths listed in `configs/inference_models.json` are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
