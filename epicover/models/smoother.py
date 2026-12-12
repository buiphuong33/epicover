"""Làm trơn HỌC ĐƯỢC trên đồ thị bề mặt — tổng quát hoá phép trung bình 1 bước cố định.

Vì sao có module này: bước làm trơn hậu xử lý cho **+0,0223 ± 0,0074** AP trên
`seq_bce` (5/5 fold dương), nhưng nó là một phép trung bình **đều** trên láng giềng
với **một** trọng số trộn chọn trên val. Module này thay cả hai bằng tham số học
được, để trả lời: học có hơn một hằng số chọn trên val không?

Lý do nó học được mà `f_seq` thì không: `f_seq` là MLP **từng residue độc lập**, cố
tình không thấy cấu trúc, vì ô `seq_only` của bảng phân rã phải sạch cấu trúc. Module
này nằm **sau** `f_seq` và được phép dùng đồ thị — nó chỉ hợp lệ trong ngữ cảnh mà
cấu trúc đã được phép (ô `residual`), không bao giờ trong `seq_only`.

Vì sao nhãn cho phép làm trơn hoạt động (đã đo trên 718 kháng nguyên):

    P(láng giềng dương | residue DƯƠNG) = 0,6622
    P(láng giềng dương | residue ÂM)    = 0,0519      tỉ số 12,75×
    std sai số f_seq từng residue        = 0,3952
    std sai số TB trên láng giềng        = 0,3017      giảm 23,7%

Nhãn trơn sẵn, sai số thì không — nên lấy trung bình giữ tín hiệu, xoá nhiễu.

KHỞI TẠO = BẢN CỐ ĐỊNH
----------------------
`edge_mlp` lớp cuối khởi tạo 0 → mọi `w_ij` bằng nhau → phép trung bình đều.
`alpha` khởi tạo 0 → `sigmoid(0) = 0,5` → trộn 50/50. Nên **tại bước 0, module này
cho đúng kết quả của bản cố định với b = 0,5**. Mọi cải thiện sau đó là do học.
Cùng tinh thần với `zero_init_output` của `GeomGNN`: phần học khởi điểm từ 0.

BẪY ĐỐI XỨNG — lý do bản đầu của module này KHÔNG HỌC ĐƯỢC GÌ
--------------------------------------------------------------
Trọng số láng giềng không phụ thuộc `x`, nên mỗi vòng là một toán tử **tuyến tính**
`α_r·I + (1−α_r)·W`. Nếu mọi vòng dùng **cùng** một `W` thì các toán tử đó đều là đa
thức của cùng `W`, nên chúng **giao hoán**: đổi chỗ `α₀ ↔ α₁` cho đúng cùng một hàm.
Hàm mất mát khi đó đối xứng hoàn hảo theo các `α`, nên

    ∂L/∂α₀ = ∂L/∂α₁  tại mọi điểm α₀ = α₁

và nếu khởi tạo chúng bằng nhau thì chúng **bị khoá trên đường chéo vĩnh viễn**. Đo
được: gradient hai `α` trùng nhau tới 1e-9, `α` ra `[0.651, 0.651]` ở mọi fold. Mô
hình 2 vòng khi đó chỉ có **một** bậc tự do thật, tức không biểu đạt được gì hơn bản
cố định một tham số — và đó là lý do bản đầu cho đúng `−0,0007 ± 0,0008`.

Hai cách phá, module này dùng cả hai:
  - `alpha` khởi tạo **lệch nhau** (`0, 0.5, 1.0, …` trước sigmoid);
  - **một `edge_mlp` cho mỗi vòng**, nên `W` khác nhau giữa các vòng và các toán tử
    không còn giao hoán.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

__all__ = ["LearnedSmoother"]


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


class LearnedSmoother(nn.Module):
    """Làm trơn logit trên đồ thị, trọng số láng giềng học từ đặc trưng cạnh.

    Args:
        edge_dim: số chiều `edge_attr` (49 với cấu hình mặc định).
        hidden: số chiều ẩn của MLP tính trọng số cạnh.
        rounds: số vòng làm trơn. 1 vòng = bán kính 1 bước như bản cố định.
        use_edges: False thì bỏ `edge_attr`, trọng số láng giềng ĐỀU nhau và chỉ
            `alpha` được học. Đây là **đối chứng**: nó tách "học trọng số trộn" khỏi
            "học trọng số láng giềng theo hình học".
    """

    def __init__(
        self,
        edge_dim: int = 49,
        hidden: int = 32,
        rounds: int = 2,
        use_edges: bool = True,
    ) -> None:
        super().__init__()
        self.rounds = int(rounds)
        self.use_edges = bool(use_edges)

        # PHÁ ĐỐI XỨNG — bắt buộc, xem docstring mục "Bẫy đối xứng".
        # alpha lệch nhau giữa các vòng: 0, 0.5, 1.0, ... (trước sigmoid)
        self.alpha = nn.Parameter(torch.arange(self.rounds, dtype=torch.float32) * 0.5)

        if self.use_edges:
            # MỘT edge_mlp cho MỖI vòng: W khác nhau giữa các vòng nên các toán tử
            # không còn giao hoán, và mỗi vòng học được phép làm trơn riêng.
            self.edge_mlp = nn.ModuleList(
                nn.Sequential(
                    nn.Linear(edge_dim, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, 1),
                )
                for _ in range(self.rounds)
            )
            # lớp cuối bằng 0 -> logit trọng số bằng nhau -> trung bình ĐỀU
            for mlp in self.edge_mlp:
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
        else:
            self.edge_mlp = None

    def _neighbour_mean(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
        round_idx: int = 0,
    ) -> torch.Tensor:
        """Σ_j w_ij · x_j, với w chuẩn hoá softmax trên các cạnh VÀO cùng một đích."""
        n = x.shape[0]
        if edge_index.numel() == 0:
            return torch.zeros_like(x)
        src, dst = edge_index[0], edge_index[1]

        if self.edge_mlp is not None:
            logits = self.edge_mlp[round_idx](edge_attr).squeeze(-1)
        else:
            logits = torch.zeros(len(src), dtype=x.dtype, device=x.device)

        # softmax theo nhóm đích, trừ max để không tràn số.
        # `index_reduce_` còn là beta API nên dùng scatter_reduce_ (đã ổn định).
        mx = torch.full((n,), -1e30, dtype=logits.dtype, device=logits.device)
        mx = mx.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
        ex = torch.exp(logits - mx[dst])
        den = _scatter_sum(ex, dst, n).clamp(min=1e-12)
        w = ex / den[dst]
        return _scatter_sum(w * x[src], dst, n)

    def forward(
        self,
        logit: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """logit [n] -> logit đã làm trơn [n]."""
        if edge_attr is None and self.use_edges:
            raise ValueError("use_edges=True nhưng không nhận được edge_attr")
        x = logit
        for r in range(self.rounds):
            agg = self._neighbour_mean(x, edge_index, edge_attr, round_idx=r)
            a = torch.sigmoid(self.alpha[r])
            x = a * x + (1.0 - a) * agg
        return {"logits": x, "alpha": torch.sigmoid(self.alpha).detach()}
