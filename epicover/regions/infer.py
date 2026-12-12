"""Trích vùng từ TRƯỜNG học được (`z`, `c`) của `RegionHead`.

Khác bộ trích ở `footprint.py`: ở đó hạt giống là mọi residue bề mặt và vùng mọc
theo hình học thuần. Ở đây **tâm do mô hình chọn** (`c_i`) và **biên do `z` quyết
định**, hình học chỉ còn là ràng buộc liên thông và loại vùng vô lý.

Ba bước:
  1. tâm ứng viên = residue có `c_i` cao, sau NMS theo ĐỊA TUYẾN (không Euclid);
  2. mọc quanh mỗi tâm trong không gian `z`, bắt buộc liên thông địa tuyến;
  3. loại vùng quá nhỏ / quá dài / không phẳng, rồi NMS trên IoU.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.sparse.csgraph import dijkstra

from ..data.geodesic import DEFAULT_CUTOFF, geodesic_diameter, surface_graph
from .footprint import RegionSet, nms_regions, plane_rms

__all__ = ["RegionInferenceConfig", "pick_centers", "grow_in_z", "extract_learned_regions"]


class RegionInferenceConfig:
    """Tham số suy luận vùng. Mặc định khớp `configs/region.yaml`."""

    def __init__(
        self,
        center_quantile: float = 0.80,
        min_center_sep: float = 15.0,
        z_threshold: float = 0.5,
        max_regions: int = 5,
        min_size: int = 5,
        max_diameter: float = 55.0,
        max_plane_rms: float = 2.9,
        nms_iou: float = 0.6,
        graph_cutoff: float = DEFAULT_CUTOFF,
    ) -> None:
        self.center_quantile = float(center_quantile)
        self.min_center_sep = float(min_center_sep)
        self.z_threshold = float(z_threshold)
        self.max_regions = int(max_regions)
        self.min_size = int(min_size)
        self.max_diameter = float(max_diameter)
        self.max_plane_rms = float(max_plane_rms)
        self.nms_iou = float(nms_iou)
        self.graph_cutoff = float(graph_cutoff)

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "RegionInferenceConfig":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls().__dict__})


def pick_centers(
    center_scores: np.ndarray,
    geo: np.ndarray,
    quantile: float = 0.80,
    min_sep: float = 15.0,
    max_centers: int = 5,
) -> np.ndarray:
    """Tâm ứng viên: điểm cao, cách nhau >= `min_sep` theo ĐỊA TUYẾN.

    Dùng địa tuyến thay Euclid vì hai tâm cách nhau 15 Å đường chim bay nhưng ở hai
    bờ một khe thì là hai dấu chân khác nhau, không phải một.
    """
    c = np.asarray(center_scores, dtype=np.float64)
    if len(c) == 0:
        return np.zeros(0, dtype=int)
    thr = np.quantile(c, quantile) if quantile > 0 else -np.inf
    cand = np.flatnonzero(c >= thr)
    if cand.size == 0:
        cand = np.array([int(np.argmax(c))])
    cand = cand[np.argsort(-c[cand], kind="stable")]

    picked: List[int] = []
    for i in cand:
        if len(picked) >= max_centers:
            break
        if all(not np.isfinite(geo[i, j]) or geo[i, j] >= min_sep for j in picked):
            picked.append(int(i))
    return np.asarray(picked, dtype=int)


def grow_in_z(
    z: np.ndarray,
    center: int,
    graph,
    z_threshold: float = 0.5,
    max_size: Optional[int] = None,
) -> np.ndarray:
    """Mọc từ `center` qua các cạnh đồ thị bề mặt, nhận residue nếu `z` đủ gần tâm.

    Mọc theo cạnh nên vùng **liên thông địa tuyến theo cấu tạo**. Khoảng cách trong
    không gian `z` là cosine (vì `z` đã L2-normalised), ngưỡng có cùng ý nghĩa trên
    mọi kháng nguyên.
    """
    n = len(z)
    mask = np.zeros(n, dtype=bool)
    mask[center] = True
    frontier = [center]
    indptr, indices = graph.indptr, graph.indices
    zc = z[center]
    while frontier:
        cur = frontier.pop()
        for k in indices[indptr[cur]:indptr[cur + 1]]:
            if mask[k]:
                continue
            if 1.0 - float(z[k] @ zc) <= z_threshold:
                mask[k] = True
                frontier.append(int(k))
                if max_size is not None and int(mask.sum()) >= max_size:
                    return mask
    return mask


def extract_learned_regions(
    coords: np.ndarray,
    z: np.ndarray,
    center_scores: np.ndarray,
    cfg: RegionInferenceConfig,
    name: str = "",
) -> RegionSet:
    """Trích vùng từ trường học được. Điểm vùng = `c` của tâm."""
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    graph = surface_graph(coords, cfg.graph_cutoff)
    geo = dijkstra(graph, directed=False)
    centers = pick_centers(
        center_scores, geo, cfg.center_quantile, cfg.min_center_sep, cfg.max_regions
    )
    masks, scores = [], []
    for c in centers:
        m = grow_in_z(z, int(c), graph, cfg.z_threshold)
        if m.sum() < cfg.min_size:
            continue
        if geodesic_diameter(coords, m, cfg.graph_cutoff) > cfg.max_diameter:
            continue
        if plane_rms(coords[m]) > cfg.max_plane_rms:
            continue
        masks.append(m)
        scores.append(float(center_scores[c]))
    if not masks:
        return RegionSet(name, np.zeros((0, n), dtype=bool), np.zeros(0), n)
    masks = np.array(masks, dtype=bool)
    scores = np.asarray(scores)
    keep = nms_regions(masks, scores, cfg.nms_iou)
    order = keep[np.argsort(-scores[keep], kind="stable")][: cfg.max_regions]
    return RegionSet(name, masks[order], scores[order], n)
