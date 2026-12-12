"""Cấu trúc bậc hai từ liên kết hydro backbone (DSSP), qua `pydssp`.

Vì sao có kênh này: `backbone_dihedral` (φ/ψ/ω) là kênh duy nhất trong 5 kênh thử ở
`runs/channel_test` có đóng góp (+0,0241 khi `geom_only` chạy riêng, p = 3,9e-04;
còn +0,0123 sau khi gộp với ESM-C). Giả thuyết cho việc nó giúp: φ/ψ/ω **mã hoá cấu
trúc bậc hai**, mà mô hình chưa có thông tin đó ở đâu khác — hệ quy chiếu cục bộ ở
cạnh chỉ mã hoá hướng **tương đối giữa hai residue**, không phải cấu hình **nội tại**
của một residue.

Kênh này kiểm giả thuyết đó bằng cách cung cấp cấu trúc bậc hai **tường minh**. Nếu
giả thuyết đúng thì nhãn trực tiếp phải giúp ít nhất bằng φ/ψ/ω, và có thể hơn.

GIỚI HẠN — `pydssp` chỉ cho 3 LỚP, không phải 8
-----------------------------------------------
DSSP gốc phân 8 lớp (H, B, E, G, I, T, S, '-'); `pydssp.assign` chỉ trả 3 lớp
(`'-'`, `'H'`, `'E'`). Ba lớp gộp mất các phân biệt quan trọng:

  H (xoắn α, liên kết i→i+4)  vs  G (xoắn 3₁₀, i→i+3)  vs  I (xoắn π, i→i+5)
  E (phiến β có cặp)          vs  B (cầu β đơn lẻ)

Nên kênh này **không** chỉ lấy 3 lớp. Nó lấy thêm trực tiếp từ **bản đồ liên kết
hydro** — chính đại lượng DSSP dùng để phân lớp — các đặc trưng phục hồi phần lớn
phân biệt mà 3 lớp làm mất:

  liên kết i→i+3 / i→i+4 / i→i+5   phân biệt G / H / I
  liên kết tầm xa |i−j| > 5        phân biệt E và B với xoắn
  tổng số liên kết cho / nhận      mức độ bị khoá trong mạng liên kết hydro

Muốn 8 lớp thật thì cần `mkdssp` (gói `dssp`), **chưa cài trên máy này** và cần
quyền sudo. `pydssp` cài bằng pip, không cần quyền gì.

Tính trên **toàn chuỗi** rồi mới lọc về residue bề mặt, giống `backbone_dihedral`:
cấu trúc bậc hai phụ thuộc liên kết hydro với cả residue chôn bên trong.
"""
from __future__ import annotations

import logging

import numpy as np

from .base import Channel, ChannelContext, register

logger = logging.getLogger("epicover.channels")

try:  # pragma: no cover - phụ thuộc tuỳ chọn
    import pydssp

    _HAS_PYDSSP = True
except Exception:  # pragma: no cover
    pydssp = None
    _HAS_PYDSSP = False

__all__ = ["SecondaryStructure"]

# ngưỡng tầm xa: liên kết hydro vượt 5 vị trí trình tự không thể là xoắn,
# nên nó là dấu hiệu của phiến β hoặc cầu β.
LONG_RANGE_SEP = 5


@register
class SecondaryStructure(Channel):
    name = "secondary_structure"
    dim = 10
    status = "implemented"
    doc = "cấu trúc bậc hai 3 lớp + đặc trưng liên kết hydro i+3/i+4/i+5 và tầm xa (cần pydssp)"

    def available(self, ctx: ChannelContext) -> bool:
        if not _HAS_PYDSSP:
            raise RuntimeError(
                "kênh secondary_structure cần `pydssp`: pip install pydssp. "
                "Bật kênh này mà thiếu thư viện sẽ trả về toàn 0 một cách âm thầm, "
                "nên ở đây báo lỗi thay vì im lặng."
            )
        return True

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        bb = np.asarray(ctx.struct.coords_bb, dtype=np.float64)  # [N, 4, 3] toàn chuỗi
        n_full = len(bb)
        out = np.zeros((n_full, self.dim), dtype=np.float64)
        if n_full < 4:
            return out[ctx.keep]

        # Residue thiếu nguyên tử backbone: đẩy ra xa để nó không tạo liên kết hydro
        # giả với ai, rồi xoá đặc trưng của nó ở cuối. Không bỏ nó khỏi mảng vì làm
        # vậy sẽ đổi chỉ số và phá tính liên tục của chuỗi.
        bad = ~np.isfinite(bb).all(axis=(1, 2))
        coords = bb.copy()
        if bad.any():
            coords[bad] = np.array([[1.0e4, 0.0, 0.0]] * 4)
            logger.debug("%s: %d residue thiếu backbone, loại khỏi DSSP",
                         ctx.antigen_name, int(bad.sum()))

        resseq = np.asarray(ctx.struct.resseq, dtype=np.int64)
        # proline không cho N-H, nên không thể là donor
        seq = ctx.struct.seq
        donor = np.array([c != "P" for c in seq], dtype=bool) if len(seq) == n_full else None

        try:
            c3 = pydssp.assign(coords, out_type="c3", residue_index=resseq,
                               donor_mask=donor)
            hb = np.asarray(pydssp.get_hbond_map(coords, residue_index=resseq,
                                                 donor_mask=donor), dtype=np.float64)
        except Exception as exc:  # pragma: no cover
            logger.warning("%s: DSSP thất bại (%s), kênh trả 0", ctx.antigen_name, exc)
            return out[ctx.keep]

        c3 = np.asarray(c3).astype(str)
        out[:, 0] = c3 == "-"
        out[:, 1] = c3 == "H"
        out[:, 2] = c3 == "E"

        # hb[i, j]: donor i (N-H) -> acceptor j (C=O)
        idx = np.arange(n_full)
        for k, off in enumerate((3, 4, 5)):
            j = idx + off
            ok = j < n_full
            out[idx[ok], 3 + k] = hb[idx[ok], j[ok]]

        sep = np.abs(idx[:, None] - idx[None, :])
        far = sep > LONG_RANGE_SEP
        hb_far = np.where(far, hb, 0.0)
        out[:, 6] = hb_far.max(axis=1)                      # cường độ liên kết tầm xa mạnh nhất
        out[:, 7] = np.minimum(hb_far.sum(axis=1), 4.0) / 4.0   # số liên kết tầm xa, chặn ở 4
        out[:, 8] = np.minimum(hb.sum(axis=1), 4.0) / 4.0       # tổng cho
        out[:, 9] = np.minimum(hb.sum(axis=0), 4.0) / 4.0       # tổng nhận

        if bad.any():
            out[bad] = 0.0
        return out[ctx.keep]
