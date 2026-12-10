"""Mất mát theo từng residue, có mặt nạ nhãn, cộng ràng buộc trực giao tuỳ chọn."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def masked_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    if mask.sum() == 0:
        return logits.sum() * 0.0
    weight = torch.ones_like(target)
    weight[target > 0.5] = float(pos_weight)
    loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="none")
    return (loss * mask).sum() / mask.sum()


def masked_focal(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Focal loss nhị phân, trung bình trên các residue có nhãn."""
    if mask.sum() == 0:
        return logits.sum() * 0.0
    prob = torch.sigmoid(logits)
    p_t = torch.where(target > 0.5, prob, 1.0 - prob).clamp(1e-6, 1.0 - 1e-6)
    alpha = torch.where(
        target > 0.5,
        torch.full_like(target, float(pos_weight)),
        torch.ones_like(target),
    )
    loss = -alpha * (1.0 - p_t) ** gamma * torch.log(p_t)
    return (loss * mask).sum() / mask.sum()


def orthogonality_penalty(
    g_features: torch.Tensor, seq_features: torch.Tensor
) -> torch.Tensor:
    """Ép biểu diễn của g không tương quan với biểu diễn của f_seq.

    Chỉ cần khi `model.g.use_sequence_embedding=True`: khi đó g thấy embedding
    nên có thể học lại chính thông tin trình tự mà f_seq đã dùng. Hình phạt là
    bình phương Frobenius của ma trận tương quan chéo đã chuẩn hoá.
    """
    if g_features.shape[0] < 2:
        return g_features.sum() * 0.0
    a = g_features - g_features.mean(0, keepdim=True)
    b = seq_features.detach() - seq_features.detach().mean(0, keepdim=True)
    a = a / (a.norm(dim=0, keepdim=True) + 1e-6)
    b = b / (b.norm(dim=0, keepdim=True) + 1e-6)
    cross = a.T @ b
    return (cross**2).sum() / (a.shape[1] * b.shape[1])


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    batch,
    loss_cfg: Dict[str, float],
    ortho_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    mask = batch.label_mask.float()
    kind = str(loss_cfg.get("type", "focal"))
    if kind == "focal":
        main = masked_focal(
            outputs["logits"], batch.y, mask,
            gamma=float(loss_cfg.get("gamma", 2.0)),
            pos_weight=float(loss_cfg.get("pos_weight", 1.0)),
        )
    elif kind == "bce":
        main = masked_bce(
            outputs["logits"], batch.y, mask, pos_weight=float(loss_cfg.get("pos_weight", 1.0))
        )
    else:
        raise ValueError(f"loss.type phải là focal hoặc bce, nhận {kind!r}")

    total = main
    parts = {"main": main.detach()}
    if ortho_weight > 0.0 and "g_features" in outputs and "seq_features" in outputs:
        pen = orthogonality_penalty(outputs["g_features"], outputs["seq_features"])
        total = total + ortho_weight * pen
        parts["ortho"] = pen.detach()
    parts["total"] = total
    return parts
