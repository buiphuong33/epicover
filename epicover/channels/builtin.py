"""Các kênh tính được từ chính kháng nguyên (không cần dữ liệu ngoài).

Tất cả đều là đại lượng BẤT BIẾN với phép quay và phép dịch: không kênh nào
trả về toạ độ thô, nên nhánh `g` bất biến theo cấu tạo.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..data.structure import AA_INDEX, FORMAL_CHARGE, KD_HYDROPATHY
from .base import Channel, ChannelContext, register


def _neighbor_tree(ctx: ChannelContext) -> cKDTree:
    return cKDTree(ctx.coords)


@register
class ResidueOneHot(Channel):
    name = "residue_onehot"
    dim = 21
    status = "implemented"
    doc = "one-hot 20 loại residue + X"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        out = np.zeros((ctx.n_res, self.dim))
        for i, aa in enumerate(ctx.seq):
            out[i, AA_INDEX.get(aa, AA_INDEX["X"])] = 1.0
        return out


@register
class RSA(Channel):
    name = "rsa"
    dim = 2
    status = "implemented"
    doc = "độ lộ tương đối của chuỗi đơn: giá trị chặn [0,1.5] và căn bậc hai"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        rsa = np.clip(ctx.rsa_chain, 0.0, 1.5)
        return np.stack([rsa, np.sqrt(rsa)], axis=1)


@register
class BackboneDihedral(Channel):
    name = "backbone_dihedral"
    dim = 6
    status = "implemented"
    doc = "sin/cos của phi, psi, omega (tính trên trình tự đầy đủ, không phải trên tập bề mặt)"

    @staticmethod
    def _dihedral(p0, p1, p2, p3) -> np.ndarray:
        b0 = p0 - p1
        b1 = p2 - p1
        b2 = p3 - p2
        b1n = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
        v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
        w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
        x = (v * w).sum(-1)
        y = (np.cross(b1n, v) * w).sum(-1)
        return np.arctan2(y, x)

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        bb = ctx.struct.coords_bb  # [N, 4, 3] trên toàn chuỗi
        n_full = len(bb)
        n_atoms, ca_atoms, c_atoms = bb[:, 0], bb[:, 1], bb[:, 2]
        phi = np.zeros(n_full)
        psi = np.zeros(n_full)
        omega = np.zeros(n_full)
        if n_full >= 2:
            # phi: C(i-1), N(i), CA(i), C(i)
            phi[1:] = self._dihedral(c_atoms[:-1], n_atoms[1:], ca_atoms[1:], c_atoms[1:])
            # psi: N(i), CA(i), C(i), N(i+1)
            psi[:-1] = self._dihedral(n_atoms[:-1], ca_atoms[:-1], c_atoms[:-1], n_atoms[1:])
            # omega: CA(i), C(i), N(i+1), CA(i+1)
            omega[:-1] = self._dihedral(ca_atoms[:-1], c_atoms[:-1], n_atoms[1:], ca_atoms[1:])
        angles = np.stack([phi, psi, omega], axis=1)[ctx.keep]
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


@register
class SurfaceGeometry(Channel):
    name = "surface_geometry"
    dim = 10
    status = "implemented"
    doc = "mật độ láng giềng 3 bán kính, phân số trị riêng PCA cục bộ, độ lồi, độ sâu, hướng CB"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        coords = ctx.coords
        full = ctx.full_coords
        center = full.mean(axis=0)
        tree = cKDTree(full)
        radius = float(self.options.get("pca_radius", 12.0))

        out = np.zeros((ctx.n_res, self.dim))
        for r_i, radius_count in enumerate((8.0, 12.0, 16.0)):
            counts = np.array([len(tree.query_ball_point(p, radius_count)) for p in coords])
            out[:, r_i] = counts / radius_count**2 * 10.0

        depth_scale = float(np.linalg.norm(full - center, axis=1).max() + 1e-8)
        for i, p in enumerate(coords):
            idx = tree.query_ball_point(p, radius)
            neigh = full[idx]
            if len(neigh) >= 4:
                centered = neigh - neigh.mean(axis=0)
                eig = np.linalg.eigvalsh(centered.T @ centered / len(neigh))[::-1]
                frac = eig / (eig.sum() + 1e-8)
                out[i, 3:6] = frac
            # pháp tuyến hướng ra ngoài: từ tâm cục bộ ra residue, rồi hiệu chỉnh bằng tâm phân tử
            local_center = neigh.mean(axis=0) if len(neigh) else p
            normal = p - local_center
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                normal = p - center
                norm = np.linalg.norm(normal) + 1e-8
            normal = normal / norm
            if np.dot(normal, p - center) < 0:
                normal = -normal
            if len(neigh) >= 2:
                disp = neigh - p
                dist = np.linalg.norm(disp, axis=1) + 1e-8
                out[i, 6] = float(np.mean((disp / dist[:, None]) @ normal))  # độ lồi
            out[i, 7] = float(norm / 10.0)                                   # độ nhô cục bộ
            out[i, 8] = float(np.linalg.norm(p - center) / depth_scale)       # độ sâu tương đối
            cb_vec = ctx.coords_cb[i] - p
            cb_norm = np.linalg.norm(cb_vec)
            out[i, 9] = float(cb_vec @ normal / cb_norm) if cb_norm > 1e-6 else 0.0
        return out


@register
class HydrophobicPatch(Channel):
    name = "hydrophobic_patch"
    dim = 3
    status = "implemented"
    doc = "kỵ nước Kyte-Doolittle của residue và trung bình trong 10 A, 16 A (có trọng số độ lộ)"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        kd = np.array([KD_HYDROPATHY.get(aa, 0.0) for aa in ctx.seq]) / 4.5
        weight = np.clip(ctx.rsa_chain, 0.0, 1.0)
        tree = _neighbor_tree(ctx)
        out = np.zeros((ctx.n_res, self.dim))
        out[:, 0] = kd
        for col, radius in enumerate((10.0, 16.0), start=1):
            for i, p in enumerate(ctx.coords):
                idx = tree.query_ball_point(p, radius)
                if idx:
                    out[i, col] = float(np.average(kd[idx], weights=weight[idx] + 1e-3))
        return out


@register
class ElectrostaticsCoarse(Channel):
    name = "electrostatics_coarse"
    dim = 3
    status = "implemented_coarse"
    doc = "điện tích hình thức pH 7 và điện tích thuần trong 10 A, 16 A; KHÔNG phải Poisson-Boltzmann"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        charge = np.array([FORMAL_CHARGE.get(aa, 0.0) for aa in ctx.seq])
        tree = _neighbor_tree(ctx)
        out = np.zeros((ctx.n_res, self.dim))
        out[:, 0] = charge
        for col, radius in enumerate((10.0, 16.0), start=1):
            for i, p in enumerate(ctx.coords):
                idx = tree.query_ball_point(p, radius)
                out[i, col] = float(charge[idx].sum()) / 5.0
        return out


@register
class MultichainContext(Channel):
    name = "multichain_context"
    dim = 4
    status = "implemented"
    doc = "độ lộ trong phức hợp (đã loại kháng thể), mức bị chuỗi khác che, cờ có đối tác"

    def available(self, ctx: ChannelContext) -> bool:
        return True

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        has_partner = len(ctx.struct.context_chains) > 1
        rsa_ctx = np.clip(ctx.rsa_context, 0.0, 1.5)
        rsa_own = np.clip(ctx.rsa_chain, 0.0, 1.5)
        delta = rsa_own - rsa_ctx
        buried = (delta > 0.1).astype(float)
        return np.stack(
            [rsa_ctx, delta, buried, np.full(ctx.n_res, float(has_partner))], axis=1
        )


@register
class GlycanSequon(Channel):
    name = "glycan_sequon"
    dim = 4
    status = "implemented"
    doc = "sequon N-X-S/T (loại NPS/T) suy từ trình tự, cộng che chắn hình học quanh sequon"

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        full_seq = ctx.full_seq
        is_sequon_full = np.zeros(len(full_seq))
        for i in range(len(full_seq) - 2):
            if full_seq[i] == "N" and full_seq[i + 1] != "P" and full_seq[i + 2] in "ST":
                is_sequon_full[i] = 1.0
        is_sequon = is_sequon_full[ctx.keep]

        out = np.zeros((ctx.n_res, self.dim))
        out[:, 0] = is_sequon

        # khoảng cách theo trình tự tới sequon gần nhất, giảm theo exp
        seq_positions = np.flatnonzero(is_sequon_full)
        if seq_positions.size:
            kept_pos = np.asarray(ctx.keep)
            seq_gap = np.abs(kept_pos[:, None] - seq_positions[None, :]).min(axis=1)
            out[:, 1] = np.exp(-seq_gap / 10.0)

        # che chắn hình học: số sequon trong 15 A và khoảng cách không gian gần nhất
        sequon_coords = ctx.struct.coords_bb[:, 1, :][seq_positions] if seq_positions.size else np.zeros((0, 3))
        if len(sequon_coords):
            tree = cKDTree(sequon_coords)
            out[:, 2] = np.array([len(tree.query_ball_point(p, 15.0)) for p in ctx.coords]) / 5.0
            out[:, 3] = np.exp(-tree.query(ctx.coords, k=1)[0] / 10.0)
        return out
