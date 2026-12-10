"""f_seq: bộ dự đoán theo từng residue CHỈ từ embedding trình tự.

Không có thông tin cấu trúc nào đi vào đây. Đây là mốc mà nhánh hình học phải
vượt qua ở giai đoạn 2, và là ô "chỉ trình tự" của bảng phân rã.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class SeqPredictor(nn.Module):
    """MLP hoặc CNN 1 chiều trên embedding từng residue.

    Args:
        in_dim: số chiều embedding (ESM-C 6B: 2560; ESM2-650M: 1280).
        hidden: số chiều ẩn.
        layers: số lớp ẩn.
        dropout: tỉ lệ dropout.
        kind: 'mlp' (không thấy residue lân cận) hoặc 'conv1d' (cửa sổ theo trình tự).
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = 512,
        layers: int = 2,
        dropout: float = 0.2,
        kind: str = "mlp",
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        if kind not in ("mlp", "conv1d"):
            raise ValueError(f"f_seq.type phải là mlp hoặc conv1d, nhận {kind!r}")
        self.kind = kind
        self.in_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden)

        if kind == "mlp":
            blocks = []
            for _ in range(layers):
                blocks += [
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            self.body = nn.Sequential(*blocks)
        else:
            self.body = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                    for _ in range(layers)
                ]
            )
            self.body_norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Linear(hidden, 1)

    def features(
        self, embedding: torch.Tensor, graph_id: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Trả biểu diễn ẩn [n, hidden] (dùng cho ràng buộc trực giao)."""
        h = self.proj(self.in_norm(embedding))
        if self.kind == "mlp":
            for i in range(0, len(self.body), 4):
                block = self.body[i : i + 4]
                h = h + block(h)
            return h
        if graph_id is None:
            graph_id = torch.zeros(len(h), dtype=torch.long, device=h.device)
        for conv, norm in zip(self.body, self.body_norm):
            out = torch.empty_like(h)
            normed = norm(h)
            for gid in torch.unique(graph_id):
                mask = graph_id == gid
                chunk = normed[mask].transpose(0, 1).unsqueeze(0)  # [1, C, L]
                out[mask] = conv(chunk).squeeze(0).transpose(0, 1)
            h = h + out
        return h

    def forward(
        self, embedding: torch.Tensor, graph_id: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        h = self.features(embedding, graph_id)
        return {"logits": self.head(h).squeeze(-1), "features": h}
