# -*- coding: utf-8 -*-
"""SMILES 数据库加载器。

从 `gpt/trie_mapping_table_with_smiles.xlsx` 读取 `标准化简称 -> 标准SMILES`
映射。缺失或空 SMILES 保留为 None，训练编码器为这类已知 token
保留显式零指纹；用户推理拒绝对应行。非空 SMILES 原样交给编码器校验，
无效结构或计算失败必须报错。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


# 迁移到 MUTE 后目录层级为
#   .../scripts/fingerprint/code/smiles_db.py
# 因此 SMILES 映射表放在 .../scripts/fingerprint/gpt/ (parents[1] = fingerprint)。
DEFAULT_XLSX_PATH = (
    Path(__file__).resolve().parents[1]
    / "gpt"
    / "trie_mapping_table_with_smiles.xlsx"
)


def load_smiles_db(
    xlsx_path: Path | str = DEFAULT_XLSX_PATH,
    sheet_name: str = "主表",
    token_col: str = "标准化简称",
    smiles_col: str = "标准SMILES",
) -> Dict[str, Optional[str]]:
    """从 xlsx 加载 token -> SMILES 映射。

    - 缺失 / 空字符串 / NaN 的 SMILES 会在字典中保留为 None
    - 相同 token 若出现多次，后者覆盖前者（发出 print 警告）
    """
    xlsx_path = Path(xlsx_path).expanduser().resolve()
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"找不到 SMILES 映射文件: {xlsx_path}")

    df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    for col in (token_col, smiles_col):
        if col not in df.columns:
            raise KeyError(
                f"xlsx 表 `{sheet_name}` 缺少列 `{col}`，实际列: {list(df.columns)}"
            )

    db: Dict[str, Optional[str]] = {}
    for _, row in df.iterrows():
        token = row[token_col]
        if pd.isna(token):
            continue
        token = str(token).strip()
        if not token:
            continue

        smi = row[smiles_col]
        if pd.isna(smi):
            smi_val: Optional[str] = None
        else:
            smi_val = str(smi).strip() or None

        if token in db and db[token] != smi_val:
            print(
                f"[smiles_db] 警告: token `{token}` 重复，"
                f"后值覆盖前值 (旧={db[token]!r} -> 新={smi_val!r})"
            )
        db[token] = smi_val

    return db


if __name__ == "__main__":
    db = load_smiles_db()
    n_total = len(db)
    n_missing = sum(1 for v in db.values() if v is None)
    print(f"加载 token 数: {n_total}")
    print(f"缺失 SMILES 的 token 数: {n_missing}")
    print("缺失 SMILES 的 token 示例:")
    for tok, smi in db.items():
        if smi is None:
            print(f"  {tok}")
