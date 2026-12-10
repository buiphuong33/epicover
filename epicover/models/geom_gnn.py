"""g: GNN hình học BẤT BIẾN phép quay thật.

Hai quyết định có chủ ý, cả hai là chỗ RoBep làm khác:
  1. Mô hình KHÔNG nhận toạ độ thô và KHÔNG cập nhật toạ độ. Mọi thông tin hình
     học vào qua đặc trưng cạnh vô hướng (khoảng cách, hình chiếu vào hệ quy
     chiếu cục bộ). Vì vậy bất biến đúng theo cấu tạo, không phải gần đúng.
     Không có InstanceNorm trên toạ độ — đó chính là chỗ RoBep phá bất biến.
  2. Không có đường tắt từ đặc trưng đỉnh ban đầu đến đầu ra. Đầu ra chỉ đọc từ
     biểu diễn sau truyền thông điệp, nên không thể bỏ qua nhánh hình học.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def scatter_sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, src.shape[-1], dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    total = scatter_sum(src, index, n)
    count = torch.zeros(n, 1, dtype=src.dtype, device=src.device).index_add_(
        0, index, torch.ones(len(index), 1, dtype=src.dtype, device=src.device)
    )
    return total / count.clamp(min=1.0)


class InvariantMessageLayer(nn.Module):
    """Một lượt truyền thông điệp trên các vô hướng bất biến."""

    def __init__(self, hidden: int, edge_dim: int, edge_hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, edge_hidden),
            nn.GELU(),
            nn.Linear(edge_hidden, hidden),
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, edge_hidden), nn.GELU(), nn.Linear(edge_hidden, 1)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(h + self.node_mlp(torch.cat([h, torch.zeros_like(h), torch.zeros_like(h)], -1)))
        src, dst = edge_index[0], edge_index[1]
        pair = torch.cat([h[dst], h[src], edge_attr], dim=-1)
        message = self.edge_mlp(pair) * torch.sigmoid(self.gate(pair))
        agg_sum = scatter_sum(message, dst, h.shape[0])
        agg_mean = scatter_mean(message, dst, h.shape[0])
        update = self.node_mlp(torch.cat([h, agg_sum, agg_mean], dim=-1))
        return self.norm(h + update)


class GeomGNN(nn.Module):
    """Nhánh hình học. Mặc định KHÔNG nhận embedding trình tự.

    Args:
        node_dim: số chiều đặc trưng kênh.
        edge_dim: số chiều đặc trưng cạnh.
        hidden, layers, dropout, edge_hidden: siêu tham số.
        zero_init_output: khởi tạo lớp cuối bằng 0, để ở giai đoạn 2 logit ban
            đầu đúng bằng f_seq (phần dư khởi điểm bằng 0).
        seq_dim: nếu > 0, g cũng nhận embedding trình tự (mặc định tắt).
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden: int = 128,
        layers: int = 3,
        dropout: float = 0.1,
        edge_hidden: int = 64,
        zero_init_output: bool = True,
        seq_dim: int = 0,
    ) -> None:
        super().__init__()
        self.seq_dim = int(seq_dim)
        in_dim = node_dim + (self.seq_dim if self.seq_dim > 0 else 0)
        self.node_norm = nn.LayerNorm(in_dim) if in_dim > 0 else nn.Identity()
        self.embed = nn.Linear(max(in_dim, 1), hidden)
        self.layers = nn.ModuleList(
            [InvariantMessageLayer(hidden, edge_dim, edge_hidden, dropout) for _ in range(layers)]
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        if zero_init_output:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        embedding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = node_feat
        if self.seq_dim > 0:
            if embedding is None:
                raise ValueError("g được cấu hình nhận embedding nhưng không nhận được")
            x = torch.cat([x, embedding], dim=-1)
        if x.shape[1] == 0:
            x = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        h = self.embed(self.node_norm(x))
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return {"logits": self.head(h).squeeze(-1), "features": h}
