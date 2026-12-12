"""Bộ trích vùng dấu chân, KHÔNG HỌC. Baseline hình học thuần cho bài toán vùng.

Mục đích: có một mốc hình học **trước** khi thêm mạng. Nếu mốc này đã tốt thì phần
học phải vượt nó mới có giá trị; nếu nó tệ thì biết ngay prior hình học sai.

Khác RoBep ở ba trục:
  - **thước đo**: mọc vùng theo khoảng cách ĐỊA TUYẾN trên đồ thị bề mặt, không
    phải quả cầu Euclid — nên vùng không bắc qua khe (xem `data/geodesic.py`);
  - **ràng buộc**: theo DIỆN TÍCH và ĐỘ PHẲNG, không theo ngưỡng bán kính;
  - **số lượng**: NMS trên IoU, nên không giữ một vùng cho mỗi residue bề mặt.

NGƯỠNG LẤY TỪ ĐÂU
-----------------
Mọi ngưỡng ở đây là **tham số**, không cứng hoá. Giá trị mặc định trong
`FootprintConfig` phải được đặt từ **phân bố của chính epitope thật** trong tập
đang dùng (xem `runs/region_stage1/true_region_geometry.json`), không lấy từ mốc
tài liệu. Lý do: mốc dấu chân Fv ~700–900 Å² và đường kính ~25 Å nói về **vùng Fv
che phủ**, trong khi nhãn ở đây là **residue tiếp xúc**, hẹp hơn. Thống kê trên
718 kháng nguyên cho epitope thật trung vị chỉ ~9 residue, nên dùng 700–900 Å² sẽ
tạo vùng to hơn hẳn nhãn và IoU kém một cách hệ thống.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.csgraph import connected_components

from ..data.geodesic import (
    DEFAULT_CUTOFF,
    geodesic_diameter,
    grow_region_geodesic,
    surface_graph,
)

__all__ = [
    "FootprintConfig",
    "RegionSet",
    "plane_rms",
    "nms_regions",
    "score_regions",
    "extract_footprint_regions",
    "extract_robep_spheres",
    "extract_geodesic_unconstrained",
]


@dataclass
class FootprintConfig:
    """Ngưỡng của bộ trích, ĐẶT TỪ PHÂN BỐ EPITOPE THẬT.

    Nguồn: `runs/region_stage1/true_region_geometry.json`, 936 epitope thật trên
    718 kháng nguyên. Mặc định dưới đây KHÔNG phải mốc tài liệu dấu chân Fv
    (700–900 Å², đường kính 25–28 Å) vì mốc đó lệch hẳn dữ liệu này:

      SASA epitope thật      : trung vị 1118 Å², p25 835, p75 1548
         -> 700–900 nằm quanh p10–p25, dùng nó thì vùng mọc ra NHỎ HƠN nhãn thật
      đường kính địa tuyến   : trung vị 25,1 Å nhưng p75 34,2, p95 55,5
         -> cắt ở 28 Å LOẠI BỎ hơn 40% epitope thật
      độ phẳng RMS           : trung vị 1,2 Å, p95 2,9 Å

    Lý do khả dĩ của lệch: mốc tài liệu nói về vùng **Fv che phủ**, còn nhãn ở đây
    là **residue tiếp xúc** — hai thứ khác nhau.

    CẢNH BÁO về sức mạnh của các bộ lọc này: epitope thật gần như KHÔNG phân biệt
    được với mảng bề mặt liên thông ngẫu nhiên cùng số residue. AUC phân biệt:
    đường kính địa tuyến 0,636 (tốt nhất), SASA 0,538, độ phẳng 0,446, độ tròn
    0,468. Và dấu thì ngược giả thuyết — epitope thật TRẢI DÀI hơn đối chứng
    (28,2 so với 22,6 Å), không gọn hơn. Nên đừng kỳ vọng các ràng buộc này nâng
    được nhiều; chúng chủ yếu để giới hạn không gian ứng viên.
    """

    sasa_target: float = 1100.0       # Å², ~trung vị epitope thật
    max_diameter: float = 55.0        # Å, ~p95 epitope thật (không phải 28)
    max_plane_rms: float = 2.9        # Å, ~p95 epitope thật
    max_count: Optional[int] = None   # hoặc cắt theo số residue thay vì SASA
    nms_iou: float = 0.6
    graph_cutoff: float = DEFAULT_CUTOFF
    min_size: int = 5


@dataclass
class RegionSet:
    """Các vùng của một kháng nguyên, đã xếp theo điểm giảm dần."""

    name: str
    masks: np.ndarray          # [K, n] bool
    scores: np.ndarray         # [K]
    n_res: int

    def __len__(self) -> int:
        return len(self.masks)

    def as_list(self) -> List[np.ndarray]:
        return [m for m in self.masks]

    @property
    def coverage_per_residue(self) -> float:
        """Trung bình một residue bị bao nhiêu vùng phủ. RoBep ~29; càng thấp càng gọn."""
        if self.n_res == 0:
            return 0.0
        return float(self.masks.sum() / self.n_res) if len(self.masks) else 0.0


def plane_rms(xyz: np.ndarray) -> float:
    """RMS khoảng cách tới mặt phẳng bình phương tối thiểu khớp vào `xyz`.

    Mặt phẳng khớp = hai thành phần chính đầu; pháp tuyến = thành phần nhỏ nhất.
    Vùng càng phẳng thì số càng nhỏ. Epitope là mảng trên bề mặt nên phải tương
    đối phẳng; một "vùng" bắc qua khe sẽ có số này lớn.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) < 3:
        return 0.0
    c = xyz - xyz.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    normal = vt[-1]
    return float(np.sqrt(((c @ normal) ** 2).mean()))


def nms_regions(
    masks: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.6
) -> np.ndarray:
    """Non-maximum suppression trên IoU. Trả chỉ số các vùng được giữ.

    Đây là chỗ khác RoBep rõ nhất: RoBep giữ một quả cầu cho MỖI residue bề mặt,
    nên các vùng gần như đồng nhất và mỗi residue bị rất nhiều vùng phủ.
    """
    if len(masks) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-np.asarray(scores), kind="stable")
    m = masks.astype(np.float64)
    area = m.sum(1)
    keep: List[int] = []
    alive = np.ones(len(order), dtype=bool)
    for pos, idx in enumerate(order):
        if not alive[pos]:
            continue
        keep.append(int(idx))
        inter = m[order[pos + 1:]] @ m[idx]
        union = area[order[pos + 1:]] + area[idx] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / union, 0.0)
        alive[pos + 1:] &= iou <= iou_threshold
    return np.asarray(keep, dtype=int)


def score_regions(masks: np.ndarray, residue_scores: np.ndarray) -> np.ndarray:
    """Điểm vùng = trung bình điểm per-residue trong vùng.

    Dùng điểm của một mô hình ĐÃ CÓ (checkpoint `seq_only` hoặc `residual`); không
    huấn luyện gì mới. Vùng rỗng nhận -inf.
    """
    out = np.full(len(masks), -np.inf)
    for k, m in enumerate(masks):
        if m.any():
            out[k] = float(np.asarray(residue_scores)[m].mean())
    return out


def _dedup_masks(masks: List[np.ndarray]) -> np.ndarray:
    """Bỏ vùng trùng khít nhau trước khi NMS (nhiều seed cho cùng một vùng)."""
    if not masks:
        return np.zeros((0, 0), dtype=bool)
    seen = {}
    for m in masks:
        seen.setdefault(m.tobytes(), m)
    return np.array(list(seen.values()), dtype=bool)


def extract_footprint_regions(
    coords: np.ndarray,
    sasa: np.ndarray,
    residue_scores: np.ndarray,
    cfg: FootprintConfig,
    name: str = "",
) -> RegionSet:
    """(a) Vùng dấu chân: mọc theo địa tuyến tới ngưỡng SASA, lọc theo đường kính và
    độ phẳng, rồi NMS.

    Mỗi residue bề mặt làm một hạt giống. Vùng liên thông theo cấu tạo vì mọc theo
    địa tuyến từ seed.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    graph = surface_graph(coords, cfg.graph_cutoff)
    grown: List[np.ndarray] = []
    for seed in range(n):
        mask, _total = grow_region_geodesic(
            graph, seed, weight=None if cfg.max_count else sasa,
            max_total=None if cfg.max_count else cfg.sasa_target,
            max_count=cfg.max_count,
        )
        if mask.sum() < cfg.min_size:
            continue
        if geodesic_diameter(coords, mask, cfg.graph_cutoff) > cfg.max_diameter:
            continue
        if plane_rms(coords[mask]) > cfg.max_plane_rms:
            continue
        grown.append(mask)

    masks = _dedup_masks(grown)
    if len(masks) == 0:
        return RegionSet(name, np.zeros((0, n), dtype=bool), np.zeros(0), n)
    scores = score_regions(masks, residue_scores)
    keep = nms_regions(masks, scores, cfg.nms_iou)
    order = keep[np.argsort(-scores[keep], kind="stable")]
    return RegionSet(name, masks[order], scores[order], n)


def extract_robep_spheres(
    coords: np.ndarray,
    residue_scores: np.ndarray,
    radius: float = 19.0,
    min_size: int = 5,
    name: str = "",
) -> RegionSet:
    """(b) Đối chứng kiểu RoBep: quả cầu EUCLID bán kính 19 Å quanh mỗi residue bề
    mặt, KHÔNG NMS, không ràng buộc hình học.

    Giữ nguyên tinh thần của RoBep để so sánh công bằng: một vùng cho mỗi residue.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    masks = d <= float(radius)
    keep = masks.sum(1) >= min_size
    masks = masks[keep]
    if len(masks) == 0:
        return RegionSet(name, np.zeros((0, n), dtype=bool), np.zeros(0), n)
    scores = score_regions(masks, residue_scores)
    order = np.argsort(-scores, kind="stable")
    return RegionSet(name, masks[order], scores[order], n)


def extract_geodesic_unconstrained(
    coords: np.ndarray,
    residue_scores: np.ndarray,
    n_residues: int,
    nms_iou: float = 0.6,
    graph_cutoff: float = DEFAULT_CUTOFF,
    min_size: int = 5,
    name: str = "",
) -> RegionSet:
    """(c) Đối chứng: mọc theo địa tuyến nhưng KHÔNG ràng buộc phẳng và diện tích —
    chỉ cắt theo số residue (lấy trung vị của epitope thật).

    So (a) với (c) trả lời đúng một câu: ràng buộc dấu chân có đóng góp gì ngoài
    việc dùng địa tuyến thay Euclid? Nếu (a) không hơn (c) thì không.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    graph = surface_graph(coords, graph_cutoff)
    grown: List[np.ndarray] = []
    for seed in range(n):
        mask, _ = grow_region_geodesic(graph, seed, max_count=int(n_residues))
        if mask.sum() >= min_size:
            grown.append(mask)
    masks = _dedup_masks(grown)
    if len(masks) == 0:
        return RegionSet(name, np.zeros((0, n), dtype=bool), np.zeros(0), n)
    scores = score_regions(masks, residue_scores)
    keep = nms_regions(masks, scores, nms_iou)
    order = keep[np.argsort(-scores[keep], kind="stable")]
    return RegionSet(name, masks[order], scores[order], n)
