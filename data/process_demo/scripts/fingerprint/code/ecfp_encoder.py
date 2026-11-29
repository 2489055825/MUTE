# -*- coding: utf-8 -*-
"""化学修饰 siRNA 的 ECFP（Morgan Fingerprint）编码器。

SMILES 数据库来源于 `gpt/trie_mapping_table_with_smiles.xlsx`，
某 token 若在表中没有 SMILES，则该位点指纹全部为 0。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from smiles_db import load_smiles_db


DEFAULT_RADIUS = 2
DEFAULT_FP_SIZE = 2048


class CmSiRNAECFPEncoder:
    """修饰 token -> ECFP bit 向量（默认 ECFP4, 2048 bit）。"""

    def __init__(
        self,
        radius: int = DEFAULT_RADIUS,
        fp_size: int = DEFAULT_FP_SIZE,
        use_counts: bool = False,
        smiles_db: Optional[Dict[str, Optional[str]]] = None,
    ):
        self.radius = radius
        self.fp_size = fp_size
        self.use_counts = use_counts

        self.smiles_db: Dict[str, Optional[str]] = (
            smiles_db if smiles_db is not None else load_smiles_db()
        )

        self._fpgen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius,
            fpSize=self.fp_size,
            countSimulation=False,
        )

        self._fp_cache: Dict[str, np.ndarray] = self._precompute_fingerprints()

    def _compute_ecfp(self, smiles: Optional[str]) -> np.ndarray:
        zero = np.zeros(self.fp_size, dtype=np.int32 if self.use_counts else np.int8)
        if smiles is None:
            return zero
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError("已提供的 SMILES 无效: {!r}".format(smiles))
            if self.use_counts:
                fp = self._fpgen.GetCountFingerprint(mol)
                arr = np.zeros(self.fp_size, dtype=np.int32)
                for idx, cnt in fp.GetNonzeroElements().items():
                    arr[idx % self.fp_size] += cnt
                return arr
            fp = self._fpgen.GetFingerprint(mol)
            arr = np.zeros(self.fp_size, dtype=np.int8)
            for bit in fp.GetOnBits():
                arr[bit] = 1
            return arr
        except Exception as error:
            raise ValueError("ECFP 计算失败，禁止用零指纹替代: {!r}".format(smiles)) from error

    def _precompute_fingerprints(self) -> Dict[str, np.ndarray]:
        return {tok: self._compute_ecfp(smi) for tok, smi in self.smiles_db.items()}

    def encode(self, token: str) -> np.ndarray:
        if token in self._fp_cache:
            return self._fp_cache[token]
        raise ValueError("修饰 token 不在 SMILES 映射表中: {!r}".format(token))

    def encode_sequence(self, tokens: List[str]) -> np.ndarray:
        """token 序列 -> (L, fp_size) 矩阵。"""
        if not tokens:
            dtype = np.int32 if self.use_counts else np.int8
            return np.zeros((0, self.fp_size), dtype=dtype)
        return np.stack([self.encode(t) for t in tokens], axis=0)


if __name__ == "__main__":
    enc = CmSiRNAECFPEncoder(radius=2, fp_size=2048, use_counts=False)
    demo = ["Cm", "Am", "Gm", "Um", "Uf", "OA", "dT"]
    mat = enc.encode_sequence(demo)
    print(f"demo tokens: {demo}")
    print(f"matrix shape: {mat.shape}")
    print(f"non-zero bits per position: {mat.sum(axis=1).tolist()}")
