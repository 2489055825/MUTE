"""Formal MUTE model components used by the training pipeline."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from sequence_encoding import sequence_OneHot, sequence_input_dim


ENV_MODE_LOGIT = "env_logit"
ALL_ENV_MODES = (ENV_MODE_LOGIT,)
OVERHANG_ARCHITECTURE = "shared_site_ordered_linear_v1"


def normalize_env_mode(env_mode):
    mode = str(env_mode).strip().lower()
    if mode != ENV_MODE_LOGIT:
        raise ValueError(
            f"unsupported MUTE environment mode {env_mode!r}; "
            f"formal training supports only {ENV_MODE_LOGIT!r}"
        )
    return mode


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        indices = torch.arange(0, d_model, step=2).float()
        encoding[:, 0::2] = torch.sin(position / (10000 ** (indices / d_model)))
        encoding[:, 1::2] = torch.cos(position / (10000 ** (indices / d_model)))
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(self, x):
        return self.encoding[: x.size(1), :].to(x.device)


class TransformerEmbedding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        self.pos_emb = PositionalEncoding(d_model, max_len)

    def forward(self, x):
        return x + self.pos_emb(x)


class ScaleDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        d_tensor = k.size(-1)
        score = (q @ k.transpose(2, 3)) / math.sqrt(d_tensor)
        if mask is not None:
            score = score.masked_fill(mask == 0, -10000)
        score = self.softmax(score)
        return score @ v, score


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.attention = ScaleDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)
        q, k, v = self.split(q), self.split(k), self.split(v)
        out, attention = self.attention(q, k, v, mask=mask)
        return self.w_concat(self.concat(out)), attention

    def split(self, tensor):
        batch_size, length, d_model = tensor.size()
        d_tensor = d_model // self.n_head
        return tensor.view(batch_size, length, self.n_head, d_tensor).transpose(1, 2)

    @staticmethod
    def concat(tensor):
        batch_size, head, length, d_tensor = tensor.size()
        return tensor.transpose(1, 2).contiguous().view(batch_size, length, head * d_tensor)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.attention = MultiHeadAttention(d_model=d_model, n_head=n_head)
        self.dropout = nn.Dropout(0.02)

    def forward(self, embed, src_mask):
        attn, attention = self.attention(q=embed, k=embed, v=embed, mask=src_mask)
        attn = self.dropout(attn)
        return attn, attention


class Encoder(nn.Module):
    def __init__(self, max_len, d_model, n_head, n_layers):
        super().__init__()
        self.emb = TransformerEmbedding(d_model=d_model, max_len=max_len)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model=d_model, n_head=n_head) for _ in range(n_layers)]
        )

    def forward(self, x, src_mask):
        x = self.emb(x)
        attention = None
        for layer in self.layers:
            x, attention = layer(x, src_mask)
        return x, attention


class siRNAEncoder(nn.Module):
    """Encode a 21 nt sequence with optional per-position ECFP features."""

    def __init__(
        self,
        lstm_dim,
        n_head,
        n_layers,
        fp_input_dim: int = 0,
        fp_dim: int = 0,
        sequence_input_dim: int = 5,
    ):
        super().__init__()
        self.sequence_input_dim = int(sequence_input_dim)
        if self.sequence_input_dim != sequence_input_dim_from_formal_onehot():
            raise ValueError("formal MUTE sequence encoders require one-hot input")
        self.conv2d = nn.Conv2d(1, 64, kernel_size=(1, self.sequence_input_dim), stride=1, padding=0)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.02)
        self.avgpool = nn.AvgPool1d(kernel_size=2)
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        self.fp_input_dim = int(fp_input_dim)
        self.fp_dim = int(fp_dim)
        self.fp_proj = (
            nn.Linear(self.fp_input_dim, self.fp_dim)
            if self.fp_input_dim > 0 and self.fp_dim > 0
            else None
        )
        if self.fp_proj is None:
            self.fp_dim = 0
        self.biLSTM = nn.LSTM(
            self.sequence_input_dim + 64 + self.fp_dim,
            lstm_dim,
            2,
            bidirectional=True,
            batch_first=True,
        )
        self.encoder = Encoder(21, lstm_dim * 2, n_head, n_layers)

    def forward(self, x, fp=None):
        x = x.float()
        raw = x.squeeze(1)
        x = self.relu(self.conv2d(x)).squeeze(-1).transpose(1, 2)
        features = [raw, self.avgpool(x), self.maxpool(x)]
        if self.fp_proj is not None:
            if fp is None:
                raise ValueError("siRNA encoder requires fingerprint input")
            features.append(self.fp_proj(fp.float()))
        x = torch.cat(features, dim=-1)
        x, _ = self.biLSTM(x)
        x = self.dropout(self.relu(x))
        return self.encoder(x, src_mask=None)


def sequence_input_dim_from_formal_onehot():
    return sequence_input_dim("onehot")


class AntisenseOverhangEncoder(nn.Module):
    """Encode two ordered antisense overhang sites with shared local fusion."""

    def __init__(self, modification_ecfp_table, output_dim: int = 32):
        super().__init__()
        table = torch.as_tensor(modification_ecfp_table, dtype=torch.float32)
        if table.ndim != 2 or table.shape[0] < 2:
            raise ValueError("overhang ECFP table must have shape (V, D)")
        if not torch.isfinite(table).all() or torch.count_nonzero(table[0]).item() != 0:
            raise ValueError("overhang ECFP table is invalid")
        self.num_positions = 2
        self.output_dim = int(output_dim)
        self.base_encoding_dim = sequence_input_dim("onehot")
        base_table = sequence_OneHot(["X", "A", "C", "G", "U"]).T.astype(np.float32, copy=False)
        self.register_buffer("base_onehot_table", torch.from_numpy(base_table))
        self.register_buffer("modification_ecfp_table", table)
        self.modification_projection = nn.Sequential(nn.Linear(int(table.shape[1]), self.output_dim), nn.GELU())
        position_dim = self.base_encoding_dim + self.output_dim
        self.site_encoder = nn.Sequential(
            nn.Linear(position_dim, self.output_dim),
            nn.GELU(),
            nn.Dropout(0.02),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(self.num_positions * self.output_dim, self.output_dim),
            nn.GELU(),
            nn.Dropout(0.02),
        )

    def forward(self, base_ids, modification_ids):
        if base_ids.ndim != 2 or base_ids.shape[1] != self.num_positions:
            raise ValueError(f"overhang base IDs must have shape (B, 2), got {tuple(base_ids.shape)}")
        if modification_ids.shape != base_ids.shape:
            raise ValueError("overhang modification IDs must match base IDs")
        # A real X uses base ID 0 with known chemistry; absent sites have both IDs 0.
        padding = modification_ids.eq(0)
        if torch.any(padding & base_ids.ne(0)):
            raise ValueError("overhang padding cannot carry a known base")
        present = ~padding
        base = torch.nn.functional.embedding(base_ids.long(), self.base_onehot_table)
        modification = self.modification_projection(
            torch.nn.functional.embedding(
                modification_ids.long(), self.modification_ecfp_table, padding_idx=0
            )
        )
        position = torch.cat([base, modification], dim=-1)
        position = position * present.unsqueeze(-1).to(position.dtype)
        site = self.site_encoder(position) * present.unsqueeze(-1).to(position.dtype)
        output = self.output_projection(site.flatten(1))
        return output * present.any(dim=1, keepdim=True).to(output.dtype)


class mRNAEncoder(nn.Module):
    """Encode the 63 nt target window with optional SPOT features."""

    def __init__(
        self,
        lstm_dim,
        n_head,
        n_layers,
        lm1,
        lm2,
        spot_input_dim: int = 0,
        spot_dim: int = 0,
        sequence_input_dim: int = 5,
    ):
        super().__init__()
        self.sequence_input_dim = int(sequence_input_dim)
        if self.sequence_input_dim != sequence_input_dim_from_formal_onehot():
            raise ValueError("formal MUTE sequence encoders require one-hot input")
        self.conv2d = nn.Conv2d(1, 64, kernel_size=(5, self.sequence_input_dim), stride=1, padding=(2, 0))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.02)
        self.avgpool = nn.AvgPool1d(kernel_size=2)
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        self.spot_input_dim = int(spot_input_dim)
        self.spot_dim = int(spot_dim)
        self.spot_proj = (
            nn.Sequential(nn.Linear(self.spot_input_dim, self.spot_dim), nn.ReLU(), nn.Linear(self.spot_dim, self.spot_dim))
            if self.spot_input_dim > 0 and self.spot_dim > 0
            else None
        )
        if self.spot_proj is None:
            self.spot_dim = 0
        self.biLSTM = nn.LSTM(
            64 + self.spot_dim,
            lstm_dim,
            2,
            bidirectional=True,
            batch_first=True,
        )
        self.encoder = Encoder(21 + lm1 + lm2, lstm_dim * 2, n_head, n_layers)

    def forward(self, x, spot=None):
        x = x.float()
        x = self.relu(self.conv2d(x)).squeeze(-1).transpose(1, 2)
        features = [self.avgpool(x), self.maxpool(x)]
        if self.spot_proj is not None:
            if spot is None:
                raise ValueError("mRNA encoder requires SPOT input")
            features.append(self.spot_proj(spot.float()))
        x = torch.cat(features, dim=-1)
        x, _ = self.biLSTM(x)
        x = self.dropout(self.relu(x))
        return self.encoder(x, src_mask=None)


class EnvironmentLogitBranch(nn.Module):
    """Direct environment logit branch used by the formal architecture."""

    def __init__(
        self,
        num_cell_type: int,
        num_concentration: int,
        num_condition: int = None,
        emb_dim: int = 8,
        use_env_time: bool = False,
        num_time: int = 4,
        time_emb_dim: int = 4,
        hidden_dim: int = 32,
        dropout: float = 0.1,
        missing_inputs: bool = False,
        condition_id_scheme: str = "concentration_time",
        condition_id_lookup=None,
    ):
        super().__init__()
        if num_condition is None or int(num_condition) <= 0:
            raise ValueError("显式联合表维度num_condition必填")
        if condition_id_scheme != "concentration_time" or condition_id_lookup is None:
            raise ValueError("环境分支须提供已验收的浓度×时间共享表")
        lookup = torch.as_tensor(condition_id_lookup, dtype=torch.long)
        if tuple(lookup.shape) != (int(num_concentration), int(num_time)):
            raise ValueError("共享联合查找表维度不符")
        self.register_buffer("condition_id_lookup", lookup)
        self.use_env_time = bool(use_env_time)
        self.missing_inputs = bool(missing_inputs)
        self.condition_id_scheme = str(condition_id_scheme)
        self.num_concentration = int(num_concentration)
        self.num_time = int(num_time)
        if self.missing_inputs:
            self.register_buffer("missing_schema_version", torch.tensor(3))
        padding_idx = 0 if self.missing_inputs else None
        self.time_emb = nn.Embedding(num_time, time_emb_dim, padding_idx=0) if self.use_env_time else None
        self.celltype_emb = nn.Embedding(int(num_cell_type), int(emb_dim), padding_idx=padding_idx)
        self.concentration_emb = nn.Embedding(int(num_concentration), int(emb_dim), padding_idx=padding_idx)
        self.condition_emb = nn.Embedding(int(num_condition), int(emb_dim), padding_idx=0)
        in_dim = 3 * int(emb_dim) + 1 + (int(time_emb_dim) + 1 if self.use_env_time else 0)
        if self.missing_inputs:
            in_dim += 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), 1),
        )
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-3)

    def forward(self, celltype_id, concentration_id, log_concentration, condition_id, time_id=None, time_z=None):
        presence = None
        if self.missing_inputs:
            from environment_inputs import environment_presence, mask_environment
            inputs = (celltype_id, concentration_id, log_concentration, condition_id)
            if self.use_env_time:
                if time_id is None or time_z is None:
                    raise ValueError("time-aware environment branch requires time inputs")
                inputs += (time_id, time_z)
            presence = environment_presence(inputs)
            masked = mask_environment(
                inputs,
                presence,
                condition_id_lookup=self.condition_id_lookup,
            )
            celltype_id, concentration_id, log_concentration, condition_id = masked[:4]
            if self.use_env_time:
                time_id, time_z = masked[4:]
        if log_concentration.dim() == 1:
            log_concentration = log_concentration.unsqueeze(-1)
        features = [
            self.celltype_emb(celltype_id),
            self.concentration_emb(concentration_id),
            log_concentration,
            self.condition_emb(condition_id),
        ]
        if self.use_env_time:
            if time_id is None or time_z is None:
                raise ValueError("time-aware environment branch requires time inputs")
            if time_z.dim() == 1:
                time_z = time_z.unsqueeze(-1)
            features.extend([self.time_emb(time_id), time_z])
        if presence is not None:
            features.append(presence.to(log_concentration.dtype))
        result = self.mlp(torch.cat(features, dim=-1)).squeeze(-1)
        return result if presence is None else result * presence.any(dim=-1).to(result.dtype)


class RNALMMeanPool(nn.Module):
    def __init__(self, input_dim=768, output_dim=128):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim), nn.GELU())

    def forward(self, tokens, mask=None):
        features = self.project(tokens.float())
        if mask is None:
            return features.mean(dim=1)
        weights = mask.to(features.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.sum(features * weights.unsqueeze(-1), dim=1)


class MUTEModel(nn.Module):
    """Modification-aware unified model used by MUTE training."""

    def __init__(
        self,
        lstm_dim=32,
        n_head=8,
        n_layers=1,
        lm1=21,
        lm2=21,
        sequence_encoding="onehot",
        use_td=True,
        fp_input_dim=0,
        fp_dim=0,
        sense_fp_input_dim=0,
        sense_fp_dim=0,
        use_sense_encoder=False,
        overhang_ecfp_table=None,
        overhang_dim=32,
        spot_input_dim=0,
        spot_dim=0,
        num_cell_type=0,
        num_concentration=0,
        num_condition=0,
        env_emb_dim=8,
        env_hidden_dim=32,
        env_dropout=0.1,
        env_missing_inputs=False,
        use_env=False,
        env_mode=ENV_MODE_LOGIT,
        use_env_time=False,
        num_time=4,
        time_emb_dim=4,
        condition_id_scheme="concentration_time",
        condition_id_lookup=None,
    ):
        super().__init__()
        if str(sequence_encoding).lower() != "onehot":
            raise ValueError("formal MUTE architecture uses sequence_encoding='onehot'")
        self.sequence_input_dim = sequence_input_dim("onehot")
        self.use_td = bool(use_td)
        self.fp_input_dim = int(fp_input_dim)
        self.fp_dim = int(fp_dim) if self.fp_input_dim > 0 else 0
        self.use_sense_encoder = bool(use_sense_encoder)
        self.sense_fp_input_dim = int(sense_fp_input_dim)
        self.sense_fp_dim = int(sense_fp_dim) if self.sense_fp_input_dim > 0 else 0
        self.use_as_overhang = overhang_ecfp_table is not None
        self.overhang_dim = int(overhang_dim) if self.use_as_overhang else 0
        self.overhang_architecture = OVERHANG_ARCHITECTURE if self.use_as_overhang else None
        self.spot_input_dim = int(spot_input_dim)
        self.spot_dim = int(spot_dim) if self.spot_input_dim > 0 else 0

        self.siRNA_encoder = siRNAEncoder(
            lstm_dim, n_head, n_layers,
            fp_input_dim=self.fp_input_dim, fp_dim=self.fp_dim,
            sequence_input_dim=self.sequence_input_dim,
        )
        self.sense_encoder = None
        if self.use_sense_encoder:
            self.sense_encoder = siRNAEncoder(
                lstm_dim, n_head, n_layers,
                fp_input_dim=self.sense_fp_input_dim, fp_dim=self.sense_fp_dim,
                sequence_input_dim=self.sequence_input_dim,
            )
        self.antisense_overhang_encoder = None
        if self.use_as_overhang:
            self.antisense_overhang_encoder = AntisenseOverhangEncoder(overhang_ecfp_table, output_dim=self.overhang_dim)
        self.mRNA_encoder = mRNAEncoder(
            lstm_dim, n_head, n_layers, lm1, lm2,
            spot_input_dim=self.spot_input_dim, spot_dim=self.spot_dim,
            sequence_input_dim=self.sequence_input_dim,
        )
        self.siRNA_rna_lm_pool = RNALMMeanPool(768, 128)
        self.mRNA_rna_lm_pool = RNALMMeanPool(768, 128)

        td_dim = 24 if self.use_td else 0
        sirna_dim = 21 * lstm_dim * 2
        sense_dim = 21 * lstm_dim * 2 if self.use_sense_encoder else 0
        mrna_dim = (21 + lm1 + lm2) * lstm_dim * 2
        self.classifier_input_dim = sirna_dim + sense_dim + mrna_dim + 256 + td_dim + self.overhang_dim
        self.efficacy_head = nn.Sequential(
            nn.Linear(self.classifier_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.02),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.02),
            nn.Linear(64, 1),
        )
        self.flatten = nn.Flatten()

        self.use_env = bool(use_env)
        normalize_env_mode(env_mode)
        self.use_env_time = bool(use_env_time)
        self.environment_logit_branch = None
        if self.use_env:
            if int(num_cell_type) <= 0 or int(num_concentration) <= 0:
                raise ValueError("environment dimensions are required when use_env=True")
            self.environment_logit_branch = EnvironmentLogitBranch(
                num_cell_type=num_cell_type,
                num_concentration=num_concentration,
                num_condition=num_condition,
                emb_dim=env_emb_dim,
                use_env_time=self.use_env_time,
                num_time=num_time,
                time_emb_dim=time_emb_dim,
                hidden_dim=env_hidden_dim,
                dropout=env_dropout,
                missing_inputs=env_missing_inputs,
                condition_id_scheme=condition_id_scheme,
                condition_id_lookup=condition_id_lookup,
            )

    def env_conditioning_prefixes(self):
        return ("environment_logit_branch.",) if self.environment_logit_branch is not None else ()

    def env_modules(self):
        return (self.environment_logit_branch,) if self.environment_logit_branch is not None else ()

    def forward(
        self,
        siRNA,
        mRNA,
        siRNA_LLMemb,
        mRNA_LLMemb,
        td,
        siRNA_fp=None,
        mRNA_spot=None,
        overhang_inputs=None,
        sense=None,
        sense_fp=None,
        env_inputs=None,
        use_env=None,
    ):
        effective_env = self.use_env if use_env is None else bool(use_env)
        if effective_env:
            if env_inputs is None or self.environment_logit_branch is None:
                raise RuntimeError("environment inputs and branch are required")
        siRNA, siRNA_attention = self.siRNA_encoder(siRNA, fp=siRNA_fp)
        mRNA, mRNA_attention = self.mRNA_encoder(mRNA, spot=mRNA_spot)
        sense_encoded = None
        if self.sense_encoder is not None:
            if sense is None:
                raise ValueError("sense input is required by the formal sense branch")
            sense_encoded, _ = self.sense_encoder(sense, fp=sense_fp)
        lm_feature = torch.cat(
            [self.siRNA_rna_lm_pool(siRNA_LLMemb), self.mRNA_rna_lm_pool(mRNA_LLMemb)],
            dim=-1,
        )
        merge_features = [self.flatten(siRNA)]
        if self.antisense_overhang_encoder is not None:
            if overhang_inputs is None or len(overhang_inputs) != 2:
                raise ValueError("overhang inputs are required")
            merge_features.append(self.antisense_overhang_encoder(*overhang_inputs))
        if sense_encoded is not None:
            merge_features.append(self.flatten(sense_encoded))
        merge_features.extend([self.flatten(mRNA), lm_feature])
        if self.use_td:
            merge_features.append(self.flatten(td))
        base_logit = self.efficacy_head(torch.cat(merge_features, dim=-1)).squeeze(-1)
        env_output = None
        final_logit = base_logit
        if effective_env:
            env_output = self.environment_logit_branch(*env_inputs)
            final_logit = base_logit + env_output
        score = torch.sigmoid(final_logit)
        output = torch.stack([1.0 - score, score], dim=-1)
        return output, siRNA_attention, mRNA_attention, base_logit, env_output
