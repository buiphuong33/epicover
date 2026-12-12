"""Khoảng cách địa tuyến XẤP XỈ trên đồ thị residue bề mặt.

Vì sao cần: epitope là một mảng **trên bề mặt**. Hai residue ở hai bờ đối diện của
một khe sâu có khoảng cách Euclid nhỏ nhưng không nằm cùng một mảng bề mặt — kháng
thể không thể chạm cả hai bằng một dấu chân. Khoảng cách Euclid trộn lẫn hai trường
hợp đó; khoảng cách địa tuyến thì không.

Đây là chỗ khác RoBep về **thước đo**: RoBep lấy vùng bằng quả cầu Euclid bán kính
18–19 Å quanh một residue, nên một quả cầu có thể bắc qua khe và gộp hai mảng bề
mặt không liên quan.

GIỚI HẠN — đọc trước khi dùng
-----------------------------
Đây là xấp xỉ **trên đồ thị residue**, không phải địa tuyến trên lưới bề mặt phân
tử thật (SES/SAS). Cụ thể:

  - đỉnh là residue (C-alpha), không phải điểm trên mặt phân tử;
  - đường đi bị buộc phải nhảy giữa các C-alpha cách nhau <= `cutoff`, nên nó
    **ước lượng cao** khoảng cách thật khi residue thưa, và **ước lượng thấp** khi
    đường đi thật phải lượn quanh một chỗ lồi mà đồ thị lại cắt thẳng qua;
  - không biết gì về bán kính van der Waals hay phân tử nước thăm dò.

Muốn địa tuyến thật thì phải dựng lưới bề mặt (MSMS, FreeSASA, hoặc marching cubes
trên trường mật độ) rồi chạy fast marching trên lưới đó. Chưa làm ở đây.

Dù xấp xỉ, nó vẫn phân biệt được đúng cái cần phân biệt: đường đi men theo bề mặt
so với đường chim bay xuyên qua protein. `tests/test_geodesic.py` kiểm điều đó trên
một kháng nguyên thật có khe sâu, không chỉ trên hình tổng hợp.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

__all__ = [
    "surface_graph",
    "geodesic_distances",
    "geodesic_from_sources",
    "geodesic_diameter",
    "grow_region_geodesic",
]

DEFAULT_CUTOFF = 8.0


def surface_graph(coords: np.ndarray, cutoff: float = DEFAULT_CUTOFF) -> csr_matrix:
    """Đồ thị bề mặt: nối hai residue cách nhau <= `cutoff` (CA–CA).

    Trọng số cạnh là khoảng cách Euclid, nên đường đi ngắn nhất trên đồ thị là
    độ dài một đường gấp khúc men theo bề mặt.

    Args:
        coords: [n, 3] toạ độ C-alpha của các residue bề mặt.
        cutoff: ngưỡng nối cạnh, Å. Mặc định 8.0 — cùng giá trị
            `labels.component_distance`, nên thành phần liên thông của nhãn và
            tính liên thông của vùng dùng CÙNG một đồ thị.

    Returns:
        [n, n] csr_matrix, 0 nghĩa là không có cạnh.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    if n == 0:
        return csr_matrix((0, 0))
    if n == 1:
        return csr_matrix((1, 1))

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=float(cutoff), output_type="ndarray")
    if pairs.size == 0:
        return csr_matrix((n, n))

    i, j = pairs[:, 0], pairs[:, 1]
    w = np.linalg.norm(coords[i] - coords[j], axis=1)
    # cạnh vô hướng: nạp cả hai chiều
    rows = np.concatenate([i, j])
    cols = np.concatenate([j, i])
    vals = np.concatenate([w, w])
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def geodesic_from_sources(
    graph: csr_matrix, sources: np.ndarray | int, limit: float = np.inf
) -> np.ndarray:
    """Dijkstra từ một hoặc nhiều nguồn.

    Returns:
        [n] (một nguồn) hoặc [len(sources), n] khoảng cách; `inf` nếu không tới được.
    """
    return dijkstra(graph, directed=False, indices=sources, limit=float(limit))


def geodesic_distances(
    coords: np.ndarray, cutoff: float = DEFAULT_CUTOFF, limit: float = np.inf
) -> np.ndarray:
    """Ma trận khoảng cách địa tuyến đầy đủ [n, n]. O(n²log n) — chỉ dùng cho n nhỏ."""
    graph = surface_graph(coords, cutoff)
    return dijkstra(graph, directed=False, limit=float(limit))


def geodesic_diameter(
    coords: np.ndarray, member: np.ndarray, cutoff: float = DEFAULT_CUTOFF
) -> float:
    """Đường kính địa tuyến của một vùng: khoảng cách địa tuyến lớn nhất giữa hai
    residue trong vùng, đo **trên đồ thị con của chính vùng đó**.

    Đo trên đồ thị con, không trên đồ thị toàn bộ, vì đường kính của một dấu chân
    là khoảng cách đi **trong** dấu chân. Nếu vùng không liên thông thì trả `inf`.
    """
    member = np.asarray(member).astype(bool)
    idx = np.flatnonzero(member)
    if idx.size == 0:
        return float("nan")
    if idx.size == 1:
        return 0.0
    sub = surface_graph(np.asarray(coords, dtype=np.float64)[idx], cutoff)
    d = dijkstra(sub, directed=False)
    if not np.isfinite(d).all():
        return float("inf")
    return float(d.max())


def grow_region_geodesic(
    graph: csr_matrix,
    seed: int,
    weight: Optional[np.ndarray] = None,
    max_total: Optional[float] = None,
    max_count: Optional[int] = None,
    max_distance: float = np.inf,
) -> Tuple[np.ndarray, float]:
    """Mọc một vùng từ `seed` theo khoảng cách địa tuyến TĂNG DẦN.

    Thêm residue theo thứ tự địa tuyến gần dần, dừng khi đạt một trong các giới hạn.
    Vùng trả về **liên thông theo cấu tạo**, vì mọi residue đều tới được từ seed.

    Args:
        graph: đồ thị bề mặt từ `surface_graph`.
        seed: chỉ số residue hạt giống.
        weight: [n] đại lượng cần tích luỹ, ví dụ SASA từng residue. None thì đếm.
        max_total: dừng khi tổng `weight` vượt ngưỡng (ví dụ 900 Å² SASA).
        max_count: dừng khi số residue đạt ngưỡng.
        max_distance: không nhận residue xa hơn ngưỡng này (địa tuyến).

    Returns:
        (mặt nạ bool [n], tổng weight đã tích luỹ).
    """
    d = dijkstra(graph, directed=False, indices=seed)
    order = np.argsort(d, kind="stable")
    order = order[np.isfinite(d[order]) & (d[order] <= max_distance)]

    n = graph.shape[0]
    mask = np.zeros(n, dtype=bool)
    total = 0.0
    for k in order:
        w = 1.0 if weight is None else float(weight[k])
        if max_total is not None and total + w > max_total and mask.any():
            break
        mask[k] = True
        total += w
        if max_count is not None and int(mask.sum()) >= max_count:
            break
        if max_total is not None and total >= max_total:
            break
    return mask, total
