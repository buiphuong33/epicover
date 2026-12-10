"""Đồ thị thưa trên residue bề mặt và các đặc trưng cạnh BẤT BIẾN.

Một đồ thị cho mỗi kháng nguyên, một lượt forward. Không quét cầu, không top-k.

Mọi đặc trưng cạnh là vô hướng bất biến với phép quay và dịch:
  - RBF của khoảng cách CA-CA, phủ [rbf_dmin, rbf_dmax] (mặc định tới 32 A,
    KHÔNG chặn ở 10 A như `clamp(dist2, max=100)` trong mã RoBep);
  - mã hoá khoảng cách THẬT theo trình tự (hiệu resseq), có dấu, thang log;
  - hình chiếu của véctơ đơn vị nối hai residue vào hệ quy chiếu cục bộ của
    từng đầu (hệ quy chiếu quay cùng phân tử nên hình chiếu là bất biến), cộng
    cosin giữa các trục của hai hệ.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["build_edges", "edge_features", "local_frames", "edge_feature_dim"]


def build_edges(
    coords: np.ndarray,
    mode: str = "knn",
    k: int = 16,
    radius: float = 10.0,
    max_degree: int = 64,
) -> np.ndarray:
    """Sinh cạnh có hướng (cả hai chiều), không self-loop.

    Returns:
        [2, E] int64, hàng 0 là nguồn j, hàng 1 là đích i (thông điệp j -> i).
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    if n <= 1:
        return np.zeros((2, 0), dtype=np.int64)
    tree = cKDTree(coords)

    if mode == "knn":
        kk = int(min(k + 1, n))
        _, idx = tree.query(coords, k=kk)
        idx = np.atleast_2d(idx)
        dst = np.repeat(np.arange(n), idx.shape[1])
        src = idx.reshape(-1)
    elif mode == "radius":
        pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
        if pairs.size == 0:
            return np.zeros((2, 0), dtype=np.int64)
        src = np.concatenate([pairs[:, 0], pairs[:, 1]])
        dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
        if max_degree > 0:
            keep = _cap_degree(dst, src, coords, max_degree)
            src, dst = src[keep], dst[keep]
    else:
        raise ValueError(f"graph.mode phải là knn hoặc radius, nhận {mode!r}")

    keep = src != dst
    edges = np.stack([src[keep], dst[keep]]).astype(np.int64)
    # cạnh đối xứng: thêm chiều ngược rồi bỏ trùng, để thông điệp hai chiều
    both = np.concatenate([edges, edges[::-1]], axis=1)
    uniq = np.unique(both.T, axis=0).T
    return uniq.astype(np.int64)


def _cap_degree(dst: np.ndarray, src: np.ndarray, coords: np.ndarray, max_degree: int) -> np.ndarray:
    """Giữ tối đa `max_degree` láng giềng gần nhất cho mỗi đích."""
    dist = np.linalg.norm(coords[src] - coords[dst], axis=1)
    order = np.lexsort((dist, dst))
    keep = np.zeros(len(dst), dtype=bool)
    count = 0
    prev = -1
    for pos in order:
        if dst[pos] != prev:
            prev = dst[pos]
            count = 0
        if count < max_degree:
            keep[pos] = True
            count += 1
    return keep


def local_frames(coords_bb: np.ndarray) -> np.ndarray:
    """Hệ quy chiếu cục bộ [n, 3, 3] từ N, CA, C bằng Gram-Schmidt.

    Hàng của mỗi ma trận là ba trục đơn vị (e1, e2, e3). Hệ này quay cùng phân tử,
    nên bất kỳ đại lượng nào chiếu vào nó đều bất biến với phép quay toàn cục.
    """
    n_atom = coords_bb[:, 0, :]
    ca = coords_bb[:, 1, :]
    c_atom = coords_bb[:, 2, :]

    v1 = c_atom - ca
    v2 = n_atom - ca
    e1 = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8)
    proj = (v2 * e1).sum(axis=1, keepdims=True) * e1
    u2 = v2 - proj
    e2 = u2 / (np.linalg.norm(u2, axis=1, keepdims=True) + 1e-8)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=1)


def _rbf(dist: np.ndarray, num: int, d_min: float, d_max: float) -> np.ndarray:
    centers = np.linspace(d_min, d_max, num)
    sigma = (d_max - d_min) / num
    return np.exp(-(((dist[:, None] - centers[None, :]) / sigma) ** 2))


def _seq_sep_encoding(sep: np.ndarray, dim: int) -> np.ndarray:
    """Mã hoá hiệu chỉ số residue THẬT (resseq), có dấu, thang log.

    RoBep mã hoá hiệu chỉ số ĐỈNH cục bộ sau khi lọc bề mặt, nên các khoảng
    trống trình tự bị co lại. Ở đây dùng resseq gốc.
    """
    sign = np.sign(sep)
    mag = np.log1p(np.abs(sep).astype(np.float64))
    scales = np.logspace(0, 2, max(dim // 2, 1), base=np.e)
    feats = [np.exp(-np.abs(sep)[:, None] / scales[None, :]), (sign * mag)[:, None]]
    out = np.concatenate(feats, axis=1)
    if out.shape[1] < dim:
        out = np.pad(out, ((0, 0), (0, dim - out.shape[1])))
    return out[:, :dim]


def edge_feature_dim(num_rbf: int, seq_sep_dim: int, use_local_frame: bool) -> int:
    return num_rbf + seq_sep_dim + (9 if use_local_frame else 0)


def edge_features(
    edge_index: np.ndarray,
    coords_bb: np.ndarray,
    resseq: np.ndarray,
    num_rbf: int = 32,
    rbf_dmin: float = 0.0,
    rbf_dmax: float = 32.0,
    seq_sep_dim: int = 8,
    use_local_frame: bool = True,
) -> np.ndarray:
    """Đặc trưng cạnh [E, D], toàn bộ là vô hướng bất biến."""
    src, dst = edge_index[0], edge_index[1]
    ca = coords_bb[:, 1, :]
    delta = ca[src] - ca[dst]
    dist = np.linalg.norm(delta, axis=1)

    blocks = [_rbf(dist, num_rbf, rbf_dmin, rbf_dmax)]
    blocks.append(_seq_sep_encoding(resseq[src] - resseq[dst], seq_sep_dim))

    if use_local_frame:
        frames = local_frames(coords_bb)
        unit = delta / (dist[:, None] + 1e-8)
        proj_dst = np.einsum("eab,eb->ea", frames[dst], unit)   # hướng tới nguồn, trong hệ của đích
        proj_src = np.einsum("eab,eb->ea", frames[src], -unit)  # hướng tới đích, trong hệ của nguồn
        axis_cos = np.einsum("eab,eab->ea", frames[dst], frames[src])
        blocks.extend([proj_dst, proj_src, axis_cos])

    return np.concatenate(blocks, axis=1).astype(np.float32)
