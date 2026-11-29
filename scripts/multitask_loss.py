"""Multi-task loss for MUTE.

Combines three objectives that all supervise the SAME scalar model output
``out[:, 1]`` (the sigmoid efficacy probability produced in model.py):

    total = MSE(regression) + lambda_cls * Focal(classification)
                            + lambda_rank * MarginRanking(ranking)

Design notes
------------
* The model head is a single-logit + sigmoid (NOT a 2-way softmax), so
  ``out[:, 1]`` is a Bernoulli probability ``p`` and ``out[:, 0] = 1 - p``.
  The classification term is therefore the **binary/sigmoid** Focal Loss with
  ``p_t = c * p + (1 - c) * (1 - p)``.
* Focal Loss uses ``alpha`` as a plain scalar multiplier (``alpha = 1`` means
  "no reweighting"), matching the requirement doc's formula
  ``L = alpha * (1 - p_t)^gamma * L_CE``. It is intentionally NOT the
  class-balanced ``alpha_t`` form (which at ``alpha = 1`` would zero out the
  negative class).
* The ranking term uses every valid pair in the batch (full pairwise,
  vectorized upper-triangle). With the typical batch size of 16 that is at
  most C(16, 2) = 120 pairs, so there is no need to sample. An optional
  ``max_pairs`` cap is provided purely as a safety valve for very large
  batches; ``0`` (the default) means "no cap".

All terms average over their valid population and return ``0.0`` when that
population is empty (e.g. a batch with no pair whose label gap exceeds the
threshold), so the loss is always well-defined and differentiable.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def binary_focal_loss(prob: torch.Tensor, target: torch.Tensor,
                      alpha: float = 1.0, gamma: float = 2.0,
                      eps: float = 1e-7) -> torch.Tensor:
    """Sigmoid (binary) Focal Loss, averaged over the batch.

    Parameters
    ----------
    prob   : (N,) predicted probability of the positive class (``out[:, 1]``).
    target : (N,) binary class label ``c_i in {0, 1}``.
    alpha  : scalar multiplier (1.0 = no reweighting).
    gamma  : focusing parameter.
    eps    : clamp to keep ``log`` finite; ``prob`` is a clean sigmoid output
             in (0, 1), so a small eps is safe and mode-agnostic.
    """
    prob = prob.view(-1)
    target = target.view(-1).to(prob.dtype)
    p_t = target * prob + (1.0 - target) * (1.0 - prob)
    p_t = p_t.clamp(min=eps, max=1.0 - eps)
    # L_CE = -log(p_t); focal factor = (1 - p_t)^gamma; scalar alpha.
    loss = alpha * (1.0 - p_t).pow(gamma) * (-torch.log(p_t))
    return loss.mean()


def margin_ranking_loss(pred: torch.Tensor, y: torch.Tensor,
                        margin: float = 0.1, min_diff: float = 0.1,
                        max_pairs: int = 0) -> torch.Tensor:
    """Full-pairwise margin ranking loss on the predicted efficacy.

    Only pairs whose true efficacy gap exceeds ``min_diff`` contribute:

        P = {(i, j) : i < j and |y_i - y_j| > min_diff}
        s_ij = sign(y_i - y_j)
        L    = mean over P of max(0, margin - s_ij * (pred_i - pred_j))

    Returns a differentiable ``0.0`` tensor when ``P`` is empty.

    Parameters
    ----------
    pred      : (N,) predicted efficacy (``out[:, 1]``).
    y         : (N,) continuous true efficacy label.
    margin    : desired minimum separation between predictions.
    min_diff  : minimum true-label gap for a pair to be considered reliable.
    max_pairs : optional cap; ``0`` = use all valid pairs (recommended).
    """
    pred = pred.view(-1)
    y = y.view(-1).to(pred.dtype)
    n = pred.shape[0]
    zero = pred.sum() * 0.0  # keeps the graph/device/dtype, value 0.0
    if n < 2:
        return zero
    d_y = y.unsqueeze(1) - y.unsqueeze(0)        # (N, N): y_i - y_j
    d_p = pred.unsqueeze(1) - pred.unsqueeze(0)  # (N, N): pred_i - pred_j
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pred.device),
                      diagonal=1)
    mask = triu & (d_y.abs() > min_diff)
    if not bool(mask.any()):
        return zero
    s = torch.sign(d_y)
    per_pair = torch.clamp(margin - s * d_p, min=0.0)[mask]  # (P,)
    if max_pairs and per_pair.numel() > max_pairs:
        # Safety valve for very large batches: uniformly subsample pairs.
        # Deterministic (no RNG) slice keeps runs reproducible.
        idx = torch.linspace(0, per_pair.numel() - 1, steps=max_pairs,
                             device=per_pair.device).long()
        per_pair = per_pair[idx]
    return per_pair.mean()


class MultiTaskLoss(nn.Module):
    """Weighted sum of regression (MSE) + classification (Focal) + ranking.

    ``forward`` returns ``(total, components)`` where ``components`` is a dict
    of detached float scalars for logging (``mse`` / ``cls`` / ``rank`` /
    ``total``).
    """

    def __init__(self, lambda_mse: float = 1.0,
                 lambda_cls: float = 1.0, lambda_rank: float = 1.0,
                 focal_alpha: float = 1.0, focal_gamma: float = 2.0,
                 rank_margin: float = 0.1, rank_min_diff: float = 0.1,
                 rank_max_pairs: int = 0):
        super().__init__()
        self.lambda_mse = float(lambda_mse)
        self.lambda_cls = float(lambda_cls)
        self.lambda_rank = float(lambda_rank)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.rank_margin = float(rank_margin)
        self.rank_min_diff = float(rank_min_diff)
        self.rank_max_pairs = int(rank_max_pairs)
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, label: torch.Tensor,
                y_cls: torch.Tensor):
        """Compute the combined loss.

        Parameters
        ----------
        pred  : (N,) predicted efficacy ``out[:, 1]`` (sigmoid probability).
        label : (N,) continuous efficacy label (for MSE + ranking order).
        y_cls : (N,) binary class label ``c_i`` (for Focal classification).
        """
        pred = pred.view(-1)
        label = label.view(-1).to(pred.dtype)
        loss_mse = self.mse(pred, label)
        loss_cls = binary_focal_loss(
            pred, y_cls, alpha=self.focal_alpha, gamma=self.focal_gamma,
        )
        loss_rank = margin_ranking_loss(
            pred, label, margin=self.rank_margin,
            min_diff=self.rank_min_diff, max_pairs=self.rank_max_pairs,
        )
        total = self.lambda_mse * loss_mse + self.lambda_cls * loss_cls + self.lambda_rank * loss_rank
        components = {
            'mse': float(loss_mse.detach()),
            'cls': float(loss_cls.detach()),
            'rank': float(loss_rank.detach()),
            'total': float(total.detach()),
        }
        return total, components
