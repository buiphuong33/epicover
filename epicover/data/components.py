"""Tách mặt nạ epitope thành các thành phần liên thông theo hình học.

Dùng cho nhãn dạng `components`: mỗi epitope rời nhau là một thành phần riêng,
thay vì dồn tất cả vào một mặt nạ nhị phân.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["connected_epitope_components", "components_to_masks"]


def connected_epitope_components(
    coords: np.ndarray,
    label: np.ndarray,
    distance: float = 8.0,
    min_size: int = 5,
) -> np.ndarray:
    """Gán id thành phần cho từng residue.

    Args:
        coords: [n, 3] toạ độ (C-alpha) của các residue đang xét.
        label: [n] nhãn nhị phân.
        distance: ngưỡng khoảng cách (A) để hai residue dương coi là cùng thành phần.
        min_size: thành phần nhỏ hơn ngưỡng này bị bỏ (gán -1).

    Returns:
        [n] int32: -1 là residue âm hoặc thành phần quá nhỏ, còn lại là 0..K-1
        đánh số lại liên tục theo thứ tự kích thước giảm dần.
    """
    coords = np.asarray(coords, dtype=np.float64)
    label = np.asarray(label).astype(bool)
    out = np.full(len(label), -1, dtype=np.int32)
    idx = np.flatnonzero(label)
    if idx.size == 0:
        return out

    pos = coords[idx]
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=float(distance), output_type="ndarray")
    if pairs.size == 0:
        rows = np.arange(len(idx))
        adj = coo_matrix((np.ones(len(idx)), (rows, rows)), shape=(len(idx), len(idx)))
    else:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        adj = coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(idx), len(idx))
        )
    n_comp, comp = connected_components(adj.tocsr(), directed=False)

    sizes = np.bincount(comp, minlength=n_comp)
    keep = [c for c in range(n_comp) if sizes[c] >= min_size]
    keep.sort(key=lambda c: (-sizes[c], c))
    remap = {c: i for i, c in enumerate(keep)}
    for local, cid in enumerate(comp):
        if cid in remap:
            out[idx[local]] = remap[cid]
    return out


def components_to_masks(component_id: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """[n] id thành phần -> ([K, n] bool, danh sách kích thước)."""
    component_id = np.asarray(component_id)
    ids = sorted({int(c) for c in component_id if c >= 0})
    masks = np.zeros((len(ids), len(component_id)), dtype=bool)
    sizes: List[int] = []
    for row, cid in enumerate(ids):
        masks[row] = component_id == cid
        sizes.append(int(masks[row].sum()))
    return masks, sizes
