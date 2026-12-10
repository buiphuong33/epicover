"""Công thức phần dư: logit = f_seq(đóng băng).detach() + g.

Ba chế độ, dùng CHUNG một lớp để ba ô của bảng phân rã khác nhau đúng ở phần
thông tin, không khác ở phần mã:

  seq_only  : logit = f_seq(embedding)                      (giai đoạn 1)
  geom_only : logit = g(kênh hình học)                      (không embedding)
  residual  : logit = f_seq(embedding).detach() + g(...)    (giai đoạn 2)

Ở chế độ `residual`, f_seq bị đóng băng: `requires_grad_(False)`, luôn ở eval
mode, và đầu ra đi qua `.detach()`. Gradient không có đường nào chảy vào f_seq.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ..channels import channel_dim
from ..data.graph import edge_feature_dim
from .geom_gnn import GeomGNN
from .seq_model import SeqPredictor

MODES = ("seq_only", "geom_only", "residual")


class ResidualEpitopeModel(nn.Module):
    def __init__(
        self,
        mode: str,
        emb_dim: int,
        node_dim: int,
        edge_dim: int,
        f_seq_cfg: Dict[str, Any],
        g_cfg: Dict[str, Any],
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"model.arch phải thuộc {MODES}, nhận {mode!r}")
        self.mode = mode
        self.use_seq_embedding_in_g = bool(g_cfg.get("use_sequence_embedding", False))

        self.f_seq: Optional[SeqPredictor] = None
        if mode in ("seq_only", "residual"):
            self.f_seq = SeqPredictor(
                in_dim=emb_dim,
                hidden=int(f_seq_cfg.get("hidden", 512)),
                layers=int(f_seq_cfg.get("layers", 2)),
                dropout=float(f_seq_cfg.get("dropout", 0.2)),
                kind=str(f_seq_cfg.get("type", "mlp")),
                kernel_size=int(f_seq_cfg.get("kernel_size", 5)),
            )

        self.g: Optional[GeomGNN] = None
        if mode in ("geom_only", "residual"):
            self.g = GeomGNN(
                node_dim=node_dim,
                edge_dim=edge_dim,
                hidden=int(g_cfg.get("hidden", 128)),
                layers=int(g_cfg.get("layers", 3)),
                dropout=float(g_cfg.get("dropout", 0.1)),
                edge_hidden=int(g_cfg.get("edge_hidden", 64)),
                zero_init_output=bool(g_cfg.get("zero_init_output", True)) and mode == "residual",
                seq_dim=emb_dim if self.use_seq_embedding_in_g else 0,
            )

        if mode == "residual":
            self.freeze_f_seq()

    # ------------------------------------------------------------------ đóng băng
    def freeze_f_seq(self) -> None:
        if self.f_seq is None:
            return
        for param in self.f_seq.parameters():
            param.requires_grad_(False)
        self.f_seq.eval()

    def train(self, mode: bool = True) -> "ResidualEpitopeModel":
        super().train(mode)
        if self.mode == "residual" and self.f_seq is not None:
            self.f_seq.eval()  # giữ eval kể cả khi gọi model.train()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ forward
    def forward(self, batch) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        n = batch.node_feat.shape[0]
        device = batch.node_feat.device
        logits = torch.zeros(n, device=device)

        if self.f_seq is not None:
            if self.mode == "residual":
                with torch.no_grad():
                    seq_out = self.f_seq(batch.embedding, batch.graph_id)
                seq_logits = seq_out["logits"].detach()
                out["seq_features"] = seq_out["features"].detach()
            else:
                seq_out = self.f_seq(batch.embedding, batch.graph_id)
                seq_logits = seq_out["logits"]
                out["seq_features"] = seq_out["features"]
            out["seq_logits"] = seq_logits
            logits = logits + seq_logits

        if self.g is not None:
            g_out = self.g(
                batch.node_feat,
                batch.edge_index,
                batch.edge_attr,
                batch.embedding if self.use_seq_embedding_in_g else None,
            )
            out["g_logits"] = g_out["logits"]
            out["g_features"] = g_out["features"]
            logits = logits + g_out["logits"]

        out["logits"] = logits
        return out


def build_model(cfg: Dict[str, Any]) -> ResidualEpitopeModel:
    """Dựng mô hình từ cấu hình; số chiều đầu vào suy ra từ cấu hình kênh và đồ thị."""
    node_dim = channel_dim(cfg["channels"]["enabled"])
    edge_dim = edge_feature_dim(
        int(cfg["graph"]["num_rbf"]),
        int(cfg["graph"]["seq_sep_dim"]),
        bool(cfg["graph"]["use_local_frame"]),
    )
    return ResidualEpitopeModel(
        mode=cfg["model"]["arch"],
        emb_dim=int(cfg["data"]["embedding_dim"]),
        node_dim=node_dim,
        edge_dim=edge_dim,
        f_seq_cfg=cfg["model"]["f_seq"],
        g_cfg=cfg["model"]["g"],
    )
