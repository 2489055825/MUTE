# -*- coding: utf-8 -*-
"""化学修饰 siRNA 的 MACCS（166 维）编码器。

SMILES 数据库来源于 `gpt/trie_mapping_table_with_smiles.xlsx`，
某 token 若在表中没有 SMILES，则该位点指纹全部为 0。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys

from smiles_db import load_smiles_db


MACCS_DIM = 166


class CmSiRNAMACCSEncoder:
    """修饰 token -> 166 维 MACCS bit 向量。"""

    def __init__(self, smiles_db: Optional[Dict[str, Optional[str]]] = None):
        self.smiles_db: Dict[str, Optional[str]] = (
            smiles_db if smiles_db is not None else load_smiles_db()
        )
        self._fp_cache: Dict[str, np.ndarray] = self._precompute_fingerprints()

    def _compute_maccs(self, smiles: Optional[str]) -> np.ndarray:
        if smiles is None:
            return np.zeros(MACCS_DIM, dtype=np.int8)
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError("已提供的 SMILES 无效: {!r}".format(smiles))
            fp = MACCSkeys.GenMACCSKeys(mol)
            # RDKit MACCS 实际是 167 位，索引 0 保留，取 1..166 共 166 位
            return np.array(
                [fp.GetBit(i) for i in range(1, MACCS_DIM + 1)], dtype=np.int8
            )
        except Exception as error:
            raise ValueError("MACCS 计算失败，禁止用零指纹替代: {!r}".format(smiles)) from error

    def _precompute_fingerprints(self) -> Dict[str, np.ndarray]:
        return {tok: self._compute_maccs(smi) for tok, smi in self.smiles_db.items()}

    def encode(self, token: str) -> np.ndarray:
        """单个已知 token -> (166,) int8 数组；未知 token 明确报错。"""
        if token in self._fp_cache:
            return self._fp_cache[token]
        raise ValueError("修饰 token 不在 SMILES 映射表中: {!r}".format(token))

    def encode_sequence(self, tokens: List[str]) -> np.ndarray:
        """token 序列 -> (L, 166) int8 矩阵，L=len(tokens)。"""
        if not tokens:
            return np.zeros((0, MACCS_DIM), dtype=np.int8)
        return np.stack([self.encode(t) for t in tokens], axis=0)


if __name__ == "__main__":
    enc = CmSiRNAMACCSEncoder()
    demo = ["Cm", "Am", "Gm", "Um", "Uf", "OA", "dT"]
    mat = enc.encode_sequence(demo)
    print(f"demo tokens: {demo}")
    print(f"matrix shape: {mat.shape}")
    print(f"non-zero bits per position: {mat.sum(axis=1).tolist()}")
