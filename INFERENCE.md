# MUTE 推理流程说明

两套模型各使用五个正式 checkpoint，对每条输入的五个预测概率取算术平均。
`strict80` 是默认集成。

## 1. 环境准备

主环境通过 [environment.yml](environment.yml) 创建，运行时用 `--project_root`
或 `MUTE_ROOT` 指定项目根目录。从 CSV 生成特征还使用独立的 SPOT-RNA 和
ERNIE-RNA 环境。

| 环境 | 校验的版本 |
| --- | --- |
| `mute` | Python 3.8.20、NumPy 1.24.3、RDKit 2023.09.6 |
| `spot-rna` | Python 3.10.12、NumPy 1.26.4、TensorFlow 2.15.1 |
| `ernie-rna-pilot` | Python 3.9.16、NumPy 1.24.3、PyTorch 1.10.0 |

在 `spot-rna` 的 Python 3.10.12 环境中安装 `tensorflow[and-cuda]==2.15.1`、
`numpy==1.26.4`、`pandas==2.2.3`、`tqdm==4.67.1` 和 `six==1.17.0`。
SPOT-RNA 通过 TensorFlow 的 `tf.compat.v1` 接口加载现有的五套权重。
ERNIE-RNA 的 Linux 使用说明见对应版本的上游仓库。环境安装在其他路径时，
可以用 `--spot_python`、`--ernie_python` 和 `--chemistry_python`
指定三个解释器。

### 从上游准备模型及源码

- [SPOT-RNA](https://github.com/jaswindersingh2/SPOT-RNA/tree/dfd027727b3890d2a80aee189b2a48ca27063163)。
  将该提交放到 `third_party/SPOT-RNA/`，按上游说明获得五套模型，
  解压到 `third_party/SPOT-RNA/SPOT-RNA-models/`。
- [ERNIE-RNA](https://github.com/Bruce-ywj/ERNIE-RNA/tree/43bc06de1088ed03ffd7de918ad4b2c2a3346a43)。
  将该提交放到 `third_party/ERNIE-RNA/repository/`，按上游说明获取
  `ERNIE-RNA_pretrain.pt`，放到
  `third_party/ERNIE-RNA/pilot_run_20260711/ernie_rna/checkpoint/`。

特征、代码和权重的校验值见
[特征参考](data/reference/overhang_shared_site_20260802/features/modification_feature_reference.json)。
第三方依赖用于从原始 CSV 计算特征，重用匹配的预计算特征时可直接运行 MUTE。

## 2. CSV 输入格式

单条预测和批量预测使用同一套 CSV 格式。CSV 可以只有一行数据，也可以包含多行数据；每行对应一个样本。CSV 不需要真实标签。

表头为：

```text
sample_id,sense_sequence,sense_modifications,antisense_sequence,antisense_modifications,mrna_sequence,binding_site_start,cell_type,concentration,time_of_administration
```

字段要求如下：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `sample_id` | 否 | 用户定义的样本标识。省略或留空时按行号生成。 |
| `sense_sequence` | 是 | 完整正义链，5' 到 3'。 |
| `sense_modifications` | 是 | 与正义链逐位对应的修饰 token，使用空格分隔。 |
| `antisense_sequence` | 是 | 完整反义链，5' 到 3'。 |
| `antisense_modifications` | 是 | 与反义链逐位对应的修饰 token，使用空格分隔。 |
| `mrna_sequence` | 是 | 完整 mRNA 序列，不是只截取的靶位点片段。 |
| `binding_site_start` | 否 | 反义链 5' 端第一个碱基在 mRNA 上对应的 0-based 坐标。留空时自动定位。 |
| `cell_type` | 否 | 细胞类型，例如 `Hep3B`。 |
| `concentration` | 否 | 浓度，例如 `0.1nM`、`1nM` 或 `10nM`。 |
| `time_of_administration` | 否 | 检测时间（接口名沿用 `time_of_administration`），可用 `24h`、`48h` 或 `72h`。 |

序列中的空格会被移除，`T` 会转换为 `U`。允许的碱基为 `A`、`C`、`G`、`U` 和 `X`；`X` 表示该位置的碱基未知，`N` 和其他字符会导致该行报错。用户提供的 `X` 会保留原位置，不能用 `N` 代替。

修饰 token 必须逐位提供，数量必须与对应序列长度完全相同。未修饰位置也要使用项目标准 token（例如 `OA`、`OC`、`OG`、`OU`），不能留空、使用 `none` 或使用未知修饰占位。未知修饰（包括 `OX`）会导致该行报错。已知但缺少 SMILES 的 token（当前为 `H*`）在用户推理中以 `MISSING_SMILES` 拒绝；训练准备保留其既有显式零指纹并记录，不能合并为未知修饰或计算失败。已提供无效 SMILES 和指纹计算异常直接报错。

用户应填写包含原有 3' overhang 的完整两条链。每条链均须非空，可以提交不同长度的完整链。程序先识别并拆分 overhang，再将每条核心链各自规范化为模型所需的 21 nt。

示例见 [两行专利输入](data/inference_examples/patent_example.csv)。

## 3. 环境路由

环境路由由 `--prediction_mode` 控制，不是 CSV 中的额外列：

| 模式 | 行为 |
| --- | --- |
| `auto` | 推荐模式。三个环境字段全为空时关闭环境分支；至少一个字段非空时使用条件化分支。 |
| `average` | 始终关闭环境分支，即使 CSV 填写了环境信息。输出是模型定义的平均环境性能。 |
| `conditioned` | 使用已填写的环境字段；三个字段全为空时仍关闭环境分支。 |

默认加载 `strict80` 的五种子集成。使用 `--model_split formal80` 可切换到 `formal80`。显式传入 `--checkpoint` 可加载满足侧车契约的单个模型。

每个划分的种子为 `0、42、2026、3407、1337`，两个划分分别集成。输入特征只计算一次，五个模型共用特征与环境路由。加载前逐一校验五个权重及其 JSON sidecar 的 SHA-256；成员缺失、重复或校验失败时终止任务。这里的五模型平均与 `--prediction_mode average` 是两个独立概念：后者控制是否关闭环境分支，所有路由都使用同样的五模型概率平均。

环境 schema3 使用父目录唯一共享表 `data/reference/overhang_shared_site_20260802/condition_id_map.json`，由两个划分引用相同版本和 SHA-256。浓度×检测时间的11个完整训练已见组合编号1–11，0号是关闭联合向量，embedding共12槽；细胞保持独立。浓度或时间原始缺失、遮罩后任一缺失，或者两字段各自已知但组合训练未见时，联合项为0；已知独立值和真实presence保持。完整训练未见组合与缺失字段在 `condition_status` 分别记录。只遮罩细胞不关闭已知的浓度×时间组合。

环境值非空但不在模型词表中会报错，不会被当成缺失值。缺失字段由程序内部编码为 missing ID `0`、连续值 `0` 和显式 presence mask；用户不需要在 CSV 中填写数字 ID。

## 4. 从 CSV 到模型输入

执行 `scripts/infer.py --input_csv ...` 时，程序按以下顺序处理每一行：

1. 读取 CSV，保留原始字段、输入行号和 `sample_id`。
2. 校验序列非空、碱基字符、修饰数量和修饰 token。
3. 使用现有 overhang 算法拆分 3' overhang，并保持序列与修饰逐位对齐。
4. 使用用户提供的 `binding_site_start`，或执行两阶段自动定位。
5. 构造 63 nt 的 mRNA 模型窗口。每条核心链和对应修饰各自保留 5' 端前 21 位，短核心的序列在 3' 端补 `X`，修饰指纹补零。短 mRNA 的 SPOT-RNA 计算使用真实全长；只有模型窗口越过真实边界的位置才用 `X` 和零结构特征补齐。
6. 计算 24 维 TD 热力学特征。
7. 对标准修饰 token 逐位查表，生成正义链和反义链各 `21 x 2048` 的 ECFP。
8. 调用 SPOT-RNA 计算结构，再提取 `63 x 8` 的结构特征。
9. 调用 ERNIE-RNA，生成反义链 `21 x 768` 和 mRNA `63 x 768` 的表示。
10. 将环境字段按训练时词表和统计量编码；当前活动线的组合 ID 是给药浓度 × measurement time，细胞类型保持独立输入。
11. 批量执行每个模型的前向，再对五个模型的预测概率取算术平均。单个模型按下列方式计算分数：

    ```text
    有环境：predicted_score = sigmoid(base_logit + env_logit)
    无环境：predicted_score = sigmoid(base_logit)
    ```

特征计算请求会按相同序列去重，以避免同一批次重复调用 SPOT-RNA 或 ERNIE-RNA。所有中间特征都通过成功行的原始 0-based 行号对齐，不会因错误行而错位。

## 5. 运行推理

### 从预计算特征推理

```bash
python "$MUTE_ROOT/scripts/infer.py" \
  --project_root "$MUTE_ROOT" \
  --prepared_dir "/path/to/prepared_features" \
  --output_dir "result/inference/my_prediction" \
  --prediction_mode auto --device cpu
```

命令默认使用 `strict80`。使用 `--model_split formal80` 切换集成。
输出目录应是新目录。预计算特征须使用匹配的 `MUTE_prepared_features_v2`，
并符合模型绑定的来源、运行环境和文件校验值。

特征包的清单必须匹配当前源码和冻结的特征生成来源。由较早版本生成的特征包须从原始 CSV 重新生成后再复用，可以使用旧包内保存的 `input.csv`。

### 从 CSV 推理

GitHub 仓库未随源码提供特征来源校验所需的 SMILES 工作簿。补齐该文件及
上述第三方依赖后，可用以下命令运行两行示例。

```bash
python "$MUTE_ROOT/scripts/infer.py" \
  --project_root "$MUTE_ROOT" \
  --input_csv "data/inference_examples/patent_example.csv" \
  --output_dir "result/inference/patent_example" \
  --prediction_mode auto --device cpu --feature_device cpu --spot_device auto
```

`--spot_device auto` 为默认值，使用 SPOT-RNA 环境中 TensorFlow 可见的第一张 GPU，
无可见 GPU 时使用同一环境的 CPU。`--spot_device cpu` 强制用 CPU，
`--spot_device cuda:N` 指定 TensorFlow 可见列表中的编号。显式指定的 GPU 不可用，
或者选中的 GPU 在初始化或执行时失败，任务会报错。实际选中的设备记录在
`features/spot/worker.log`。`--device` 和 `--feature_device` 分别指定 MUTE 主模型和
ERNIE-RNA 的设备。

## 6. 输出文件

推理输出目录包含：

| 文件 | 内容 |
| --- | --- |
| `predictions.csv` | 按输入顺序保存原始字段、预测分数、路由和逐行状态。 |
| `prediction_summary.json` | 使用的单个 checkpoint 或五个集成 checkpoint、对应哈希、聚合方式、输入行数、成功行数和错误行数。 |
| `features/` | 从原始 CSV 直接推理时生成的可复用特征包。 |

`predictions.csv` 的关键新增列包括：

| 列 | 含义 |
| --- | --- |
| `prediction_status` | `ok` 或 `error`。 |
| `prediction_route` | `average` 或 `conditioned`。 |
| `predicted_score` | 成功时为 0 到 1 的模型输出；错误行为空。 |
| `error_code` | 错误类别，例如 `INVALID_BINDING_SITE` 或 `UNKNOWN_MODIFICATION`。 |
| `error_reason` | 面向用户的具体错误原因。 |
| `resolved_binding_site_start` | 实际使用的 0-based 位点。 |
| `overhang_rule` | 实际采用的 overhang 识别规则。 |

`features/` 目录包含原始 `input.csv` 快照、`rows.csv`、`model_inputs.csv`、`features.npz` 和 `manifest.json`。新格式名为 `MUTE_prepared_features_v2`，prepared schema2 与训练 LM manifest2 是不同契约。其中 `features.npz` 保存 TD、ECFP、SPOT、overhang 和 ERNIE 数组，`input_indices` 记录每个成功特征行对应的原始输入行。

新包记录输入与三份产物的实际 hash、逐行身份、成功/错误映射、生成代码与化学映射、SPOT五模型和ERNIE权重/编码规则签名，以及实际 worker 的 Python/NumPy/Torch/TensorFlow/RDKit 版本。未运行的 worker 不冒充已执行。读取时按 token 名称逐 bit 核对化学表和逐位 ID，PAD固定为零；验收通过后才将表绑定给每个集成成员。

生成特征包时，程序计算当前 `feature_contract.py` 和 `feature_preparation.py` 的 SHA-256，核对其他来源与冻结特征参考的一致性，并记录实际签名。复用时，程序重新计算这两份源码的 SHA-256，结合冻结特征参考核对包的来源。

## 7. 错误处理

可以隔离到单行的输入错误、自动定位失败或单条特征计算失败，会保留该行并继续处理其他行。失败行不会生成预测分数，而是在 `predictions.csv` 中写入错误状态和原因；输出行数与输入行数相同，顺序不变。

以下情况会终止整个任务：CSV 表头无效、公共特征 worker 无法启动、模型权重或 sidecar 缺失/校验失败、特征包 manifest 或数组维度不一致。这些情况不能安全地按行继续。

程序退出码为 0 也不表示每一行都成功；请同时检查 `prediction_summary.json` 和 `predictions.csv` 中的 `prediction_status`。
