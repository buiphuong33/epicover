"""Dataset: một kháng nguyên = một đồ thị = một phần tử.

Luồng dữ liệu:
  epitopes.csv (trình tự + nhãn)  ->  AntigenRecord
  tệp PDB                          ->  StructureData (toạ độ, RSA, nhãn đã căn)
  embedding .npy theo trình tự     ->  đặc trưng cho f_seq
  kênh đặc trưng                   ->  đặc trưng cho g
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..channels import ChannelContext, build_channels, channel_features
from .components import connected_epitope_components
from .graph import build_edges, edge_features
from .robep_io import AntigenRecord, RobepIndex
from .structure import StructureData, get_or_build

logger = logging.getLogger("epicover.dataset")


@dataclass
class Sample:
    """Một kháng nguyên đã số hoá."""

    name: str
    node_feat: torch.Tensor      # [n, D_ch] đặc trưng kênh (đi vào g)
    embedding: torch.Tensor      # [n, D_emb] embedding trình tự (đi vào f_seq)
    edge_index: torch.Tensor     # [2, E]
    edge_attr: torch.Tensor      # [E, D_edge]
    y: torch.Tensor              # [n] float 0/1
    label_mask: torch.Tensor     # [n] bool, False nếu nhãn không ánh xạ được
    component_id: torch.Tensor   # [n] long, -1 nếu âm hoặc thành phần quá nhỏ
    coords: torch.Tensor         # [n, 3] CHỈ để kiểm tra/chẩn đoán, mô hình không đọc
    n_res: int


def load_embedding(
    emb_dir: str | Path,
    antigen_name: str,
    seq_index: np.ndarray,
    expected_dim: int,
) -> np.ndarray:
    """Nạp embedding theo trình tự công bố rồi tán xạ về các residue của cấu trúc.

    Tệp cần có: `{emb_dir}/{antigen_name}.npy`, dạng [L_trình_tự, D].
    Residue không căn được (seq_index < 0) nhận véctơ 0.
    """
    path = Path(emb_dir) / f"{antigen_name}.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"thiếu embedding {path}. Chạy scripts/precompute_embeddings.py trước."
        )
    emb = np.load(path)
    if emb.ndim != 2:
        raise ValueError(f"{path}: embedding phải 2 chiều, nhận {emb.shape}")
    if expected_dim and emb.shape[1] != expected_dim:
        raise ValueError(
            f"{path}: embedding {emb.shape[1]} chiều nhưng data.embedding_dim={expected_dim}"
        )
    out = np.zeros((len(seq_index), emb.shape[1]), dtype=np.float32)
    valid = seq_index >= 0
    inside = valid & (seq_index < emb.shape[0])
    out[inside] = emb[seq_index[inside]]
    if valid.sum() and inside.sum() < valid.sum():
        logger.warning(
            "%s: %d residue có chỉ số trình tự vượt chiều dài embedding",
            antigen_name, int(valid.sum() - inside.sum()),
        )
    return out


def featurize(
    record: AntigenRecord,
    struct: StructureData,
    cfg: Dict[str, Any],
    channels: Sequence,
    embedding: Optional[np.ndarray] = None,
    coords_bb_override: Optional[np.ndarray] = None,
) -> Sample:
    """Biến một kháng nguyên thành `Sample`.

    `coords_bb_override` để bài test bất biến quay nạp vào toạ độ đã quay mà
    không phải đọc lại tệp.
    """
    data_cfg = cfg["data"]
    graph_cfg = cfg["graph"]
    label_cfg = cfg["labels"]

    coords_bb_full = (
        np.asarray(coords_bb_override, dtype=np.float64)
        if coords_bb_override is not None
        else struct.coords_bb
    )

    if data_cfg.get("surface_only", True):
        keep = np.flatnonzero(struct.rsa_chain >= float(data_cfg["rsa_threshold"]))
    else:
        keep = np.arange(struct.n_res)
    if keep.size == 0:  # kháng nguyên vùi hoàn toàn (hiếm): lấy 10% lộ nhất
        keep = np.argsort(-struct.rsa_chain)[: max(1, struct.n_res // 10)]
        keep.sort()
    max_res = int(data_cfg.get("max_residues", 0) or 0)
    if max_res and keep.size > max_res:
        keep = keep[np.argsort(-struct.rsa_chain[keep])[:max_res]]
        keep.sort()

    coords_bb = coords_bb_full[keep]
    ctx = ChannelContext(
        antigen_name=record.antigen_name,
        struct=struct,
        keep=keep,
        coords=coords_bb[:, 1, :],
        coords_cb=struct.coords_cb[keep],
        coords_bb=coords_bb,
        seq="".join(struct.seq[i] for i in keep),
        full_seq=struct.seq,
        full_coords=coords_bb_full[:, 1, :],
        rsa_chain=struct.rsa_chain[keep],
        rsa_context=struct.rsa_context[keep],
        resseq=struct.resseq[keep],
        options=dict(cfg["channels"].get("options", {})),
        paths={
            "msa_dir": data_cfg.get("msa_dir"),
            "ensemble_dir": data_cfg.get("ensemble_dir"),
            "apbs_dir": data_cfg.get("apbs_dir"),
        },
    )
    node_feat, _ = channel_features(channels, ctx)

    edge_index = build_edges(
        ctx.coords,
        mode=graph_cfg["mode"],
        k=int(graph_cfg["k"]),
        radius=float(graph_cfg["radius"]),
    )
    edge_attr = edge_features(
        edge_index,
        coords_bb,
        struct.resseq[keep],
        num_rbf=int(graph_cfg["num_rbf"]),
        rbf_dmin=float(graph_cfg["rbf_dmin"]),
        rbf_dmax=float(graph_cfg["rbf_dmax"]),
        seq_sep_dim=int(graph_cfg["seq_sep_dim"]),
        use_local_frame=bool(graph_cfg["use_local_frame"]),
    )

    label = struct.label[keep]
    label_mask = label >= 0
    y = np.where(label_mask, label, 0).astype(np.float32)

    if label_cfg["mode"] == "components":
        component_id = connected_epitope_components(
            ctx.coords, y > 0.5,
            distance=float(label_cfg["component_distance"]),
            min_size=int(label_cfg["min_component_size"]),
        )
    else:
        component_id = np.where(y > 0.5, 0, -1).astype(np.int32)

    if embedding is None:
        embedding = np.zeros((len(keep), 1), dtype=np.float32)
    else:
        # `load_embedding` đánh chỉ số theo TOÀN BỘ residue của cấu trúc, còn
        # đặc trưng đỉnh chỉ có các residue bề mặt (`keep`). Phải cắt theo
        # `keep`, nếu không `node_feat` và `embedding` lệch số hàng và
        # `collate` ghép ra batch sai mà không báo lỗi.
        embedding = np.asarray(embedding)
        if embedding.shape[0] == struct.n_res and len(keep) != struct.n_res:
            embedding = embedding[keep]
        elif embedding.shape[0] != len(keep):
            raise ValueError(
                f"{record.antigen_name}: embedding có {embedding.shape[0]} hàng, "
                f"cần {len(keep)} (residue bề mặt) hoặc {struct.n_res} (toàn chuỗi)"
            )

    return Sample(
        name=record.antigen_name,
        node_feat=torch.from_numpy(node_feat),
        embedding=torch.from_numpy(np.ascontiguousarray(embedding, dtype=np.float32)),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        y=torch.from_numpy(y),
        label_mask=torch.from_numpy(label_mask),
        component_id=torch.from_numpy(component_id.astype(np.int64)),
        coords=torch.from_numpy(ctx.coords.astype(np.float32)),
        n_res=len(keep),
    )


class EpitopeDataset(Dataset):
    """Dataset trên một danh sách tên kháng nguyên."""

    def __init__(
        self,
        names: Sequence[str],
        index: RobepIndex,
        cfg: Dict[str, Any],
        need_embedding: bool = True,
        structures: Optional[Dict[str, StructureData]] = None,
    ) -> None:
        self.names = list(names)
        self.index = index
        self.cfg = cfg
        self.need_embedding = need_embedding
        self.structures = structures or {}
        self.channels = build_channels(
            cfg["channels"]["enabled"], cfg["channels"].get("options", {})
        )

    def __len__(self) -> int:
        return len(self.names)

    def _structure(self, record: AntigenRecord) -> StructureData:
        if record.antigen_name in self.structures:
            return self.structures[record.antigen_name]
        return get_or_build(
            record,
            self.cfg["data"]["pdb_dir"],
            self.cfg["data"]["cache_dir"],
            exclude_antibody_chains=bool(self.cfg["data"]["exclude_antibody_chains"]),
        )

    def __getitem__(self, idx: int) -> Sample:
        record = self.index.records[self.names[idx]]
        struct = self._structure(record)
        embedding = None
        if self.need_embedding:
            embedding = load_embedding(
                self.cfg["data"]["emb_dir"],
                record.antigen_name,
                struct.seq_index,
                int(self.cfg["data"].get("embedding_dim", 0) or 0),
            )
        return featurize(record, struct, self.cfg, self.channels, embedding)


@dataclass
class Batch:
    """Nhiều đồ thị ghép thành một, chỉ số cạnh đã dịch."""

    names: List[str]
    node_feat: torch.Tensor
    embedding: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y: torch.Tensor
    label_mask: torch.Tensor
    component_id: torch.Tensor
    graph_id: torch.Tensor       # [n] đồ thị nào chứa residue này
    coords: torch.Tensor
    n_graphs: int

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(
            names=self.names,
            node_feat=self.node_feat.to(device),
            embedding=self.embedding.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            y=self.y.to(device),
            label_mask=self.label_mask.to(device),
            component_id=self.component_id.to(device),
            graph_id=self.graph_id.to(device),
            coords=self.coords.to(device),
            n_graphs=self.n_graphs,
        )


def collate(samples: Sequence[Sample]) -> Batch:
    offsets: List[int] = []
    cursor = 0
    for sample in samples:
        offsets.append(cursor)
        cursor += sample.n_res
    edge_index = torch.cat(
        [s.edge_index + off for s, off in zip(samples, offsets)], dim=1
    ) if samples else torch.zeros((2, 0), dtype=torch.long)
    graph_id = torch.cat(
        [torch.full((s.n_res,), i, dtype=torch.long) for i, s in enumerate(samples)]
    )
    comp = torch.cat(
        [torch.where(s.component_id >= 0, s.component_id + 1000 * i, s.component_id)
         for i, s in enumerate(samples)]
    )
    return Batch(
        names=[s.name for s in samples],
        node_feat=torch.cat([s.node_feat for s in samples], dim=0),
        embedding=torch.cat([s.embedding for s in samples], dim=0),
        edge_index=edge_index,
        edge_attr=torch.cat([s.edge_attr for s in samples], dim=0),
        y=torch.cat([s.y for s in samples], dim=0),
        label_mask=torch.cat([s.label_mask for s in samples], dim=0),
        component_id=comp,
        graph_id=graph_id,
        coords=torch.cat([s.coords for s in samples], dim=0),
        n_graphs=len(samples),
    )
