"""Đầu ra VÙNG học được: trường ái lực + điểm tâm, cắm lên biểu diễn của GeomGNN.

Thiết kế này KHÔNG phải "cho điểm một danh sách vùng đã định trước" — đó là cơ chế
của RoBep và phép đo ở `runs/region_stage2` cho thấy nó trơ (quả cầu Euclid không
NMS: f1@25 0,028 so với 0,109 của mọc theo địa tuyến + NMS). Thay vào đó mô hình
học một **trường liên tục** trên bề mặt rồi mới trích vùng từ trường đó.

Hai đầu ra trên mỗi residue bề mặt, cả hai đọc từ `h` của `GeomGNN` (128 chiều, đã
bất biến phép quay theo cấu tạo):

  z_i  embedding ái lực vùng, 32 chiều, L2-normalised
       -> hai residue cùng một epitope thì z gần nhau; khác epitope hoặc không phải
          epitope thì xa. Học bằng tương phản TRONG TỪNG kháng nguyên.
  c_i  điểm "residue này là tâm của một dấu chân", một vô hướng.

Vì sao `z` chuẩn hoá L2: để khoảng cách trong không gian `z` là góc, nên ngưỡng
mọc vùng ở bước suy luận có cùng ý nghĩa trên mọi kháng nguyên — không phải chỉnh
lại theo từng protein.

GHI CHÚ VỀ BỐI CẢNH ĐO ĐƯỢC
---------------------------
Phép kiểm tiền đề (`runs/region_stage1/true_region_geometry.json`) cho thấy hình
dạng epitope gần như KHÔNG phân biệt được với mảng bề mặt liên thông ngẫu nhiên
cùng kích thước: AUC tốt nhất 0,636 (đường kính địa tuyến), SASA 0,538, độ phẳng
0,446. Nên đừng kỳ vọng phần học này thắng nhờ hình học. Nếu nó thắng, phải là nhờ
`z` học được thứ **không phải hình dạng** — ví dụ cụm residue nào hay bị kháng thể
chạm cùng nhau. Ablation `z` ngẫu nhiên cố định ở bước nghiệm thu đo đúng chuyện đó.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["RegionHead"]


class RegionHead(nn.Module):
    """Hai đầu ra vùng trên biểu diễn `h` của GeomGNN.

    Args:
        in_dim: số chiều của `h` (GeomGNN mặc định 128).
        z_dim: số chiều embedding ái lực vùng.
        hidden: số chiều ẩn của hai MLP.
        dropout: tỉ lệ dropout.
        learn_temperature: nhiệt độ của InfoNCE là tham số học được. Khởi tạo
            `log(1/0.1)` theo thông lệ CLIP, và bị chặn trên để không sụp về 0.
    """

    def __init__(
        self,
        in_dim: int = 128,
        z_dim: int = 32,
        hidden: int = 128,
        dropout: float = 0.1,
        learn_temperature: bool = True,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.z_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, z_dim),
        )
        self.center_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        if learn_temperature:
            self.log_inv_temp = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(10.0)))))
        else:
            self.register_buffer("log_inv_temp", torch.tensor(float(torch.log(torch.tensor(10.0)))))

    @property
    def inv_temperature(self) -> torch.Tensor:
        """1/τ, chặn trong [1, 100] để InfoNCE không phân kỳ."""
        return self.log_inv_temp.exp().clamp(1.0, 100.0)

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = F.normalize(self.z_mlp(h), dim=-1)
        return {
            "z": z,
            "center_logits": self.center_mlp(h).squeeze(-1),
            "inv_temperature": self.inv_temperature,
        }
