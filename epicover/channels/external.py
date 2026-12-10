"""Các kênh cần dữ liệu ngoài. Thiếu dữ liệu thì trả 0 và nói rõ, không bịa.

Mạng của container viết code này chặn UniProt, EBI, RCSB và Hugging Face, nên
không kênh nào ở đây được kiểm trên dữ liệu thật. Phần tính toán đã viết đủ;
phần phải chạy trên máy phuong là bước sinh dữ liệu đầu vào (xem docstring).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import Channel, ChannelContext, register

logger = logging.getLogger("epicover.channels.external")
_WARNED: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def _read_a3m(path: Path) -> List[str]:
    """Đọc a3m/fasta, trả danh sách chuỗi đã bỏ cột chèn chữ thường của a3m."""
    sequences: List[str] = []
    current: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
            else:
                current.append("".join(c for c in line if not c.islower()))
    if current:
        sequences.append("".join(current))
    return sequences


@register
class ConservationMSA(Channel):
    """Entropy Shannon theo cột, tỉ lệ gap, và điểm bảo tồn tương đối.

    Dữ liệu cần: một tệp `{antigen_name}.a3m` trong `data.msa_dir`, sinh bằng
    `jackhmmer`/`hhblits` trên UniRef (chạy trên máy phuong; container này bị
    chặn UniProt và EBI). Đầu dòng đầu tiên của a3m phải là chính chuỗi truy vấn.
    """

    name = "conservation_msa"
    dim = 3
    status = "needs_external"
    doc = "entropy Shannon theo cột từ MSA; cần a3m trong data.msa_dir"

    def _path(self, ctx: ChannelContext) -> Optional[Path]:
        msa_dir = ctx.paths.get("msa_dir")
        if not msa_dir:
            return None
        for suffix in (".a3m", ".fasta", ".fa", ".sto"):
            path = Path(msa_dir) / f"{ctx.antigen_name}{suffix}"
            if path.exists():
                return path
        return None

    def available(self, ctx: ChannelContext) -> bool:
        path = self._path(ctx)
        if path is None:
            _warn_once(
                "msa", "kênh conservation_msa: không có MSA cho %s -> trả 0", ctx.antigen_name
            )
            return False
        return True

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        path = self._path(ctx)
        assert path is not None
        sequences = _read_a3m(path)
        if len(sequences) < 2:
            return np.zeros((ctx.n_res, self.dim))
        query = sequences[0]
        matrix = np.array([list(s[: len(query)].ljust(len(query), "-")) for s in sequences])

        alphabet = list("ACDEFGHIKLMNPQRSTVWY")
        n_col = matrix.shape[1]
        entropy = np.zeros(n_col)
        gap_frac = np.zeros(n_col)
        for col in range(n_col):
            column = matrix[:, col]
            gap_frac[col] = float(np.mean(column == "-"))
            counts = np.array([float(np.sum(column == aa)) for aa in alphabet])
            total = counts.sum()
            if total > 0:
                prob = counts / total
                prob = prob[prob > 0]
                entropy[col] = float(-(prob * np.log(prob)).sum())
        max_entropy = np.log(len(alphabet))

        # cột của query (không gap) tương ứng với vị trí trong trình tự truy vấn
        query_cols = np.flatnonzero(np.array(list(query)) != "-")
        out = np.zeros((ctx.n_res, self.dim))
        seq_index = ctx.struct.seq_index[ctx.keep]
        for i, pos in enumerate(seq_index):
            if pos < 0 or pos >= len(query_cols):
                continue
            col = query_cols[pos]
            out[i, 0] = entropy[col] / max_entropy
            out[i, 1] = gap_frac[col]
            out[i, 2] = 1.0 - entropy[col] / max_entropy
        return out


@register
class EnsembleFlexibility(Channel):
    """KHUNG CHƯA CÀI ĐẦY. Độ linh động từ tập cấu hình.

    Dữ liệu cần: `{antigen_name}.npz` trong `data.ensemble_dir` với khoá
    `coords` dạng [M, n_res, 3] (M mẫu AlphaFold có lấy mẫu, hoặc khung MD),
    tuỳ chọn `plddt` dạng [n_res]. Phần tính RMSF đã viết; phần sinh tập cấu
    hình phải chạy ngoài.
    """

    name = "ensemble_flexibility"
    dim = 3
    status = "needs_external"
    doc = "RMSF và pLDDT từ tập cấu hình; cần npz trong data.ensemble_dir"

    def _path(self, ctx: ChannelContext) -> Optional[Path]:
        root = ctx.paths.get("ensemble_dir")
        if not root:
            return None
        path = Path(root) / f"{ctx.antigen_name}.npz"
        return path if path.exists() else None

    def available(self, ctx: ChannelContext) -> bool:
        if self._path(ctx) is None:
            _warn_once(
                "ensemble",
                "kênh ensemble_flexibility: không có tập cấu hình cho %s -> trả 0",
                ctx.antigen_name,
            )
            return False
        return True

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        path = self._path(ctx)
        assert path is not None
        data = np.load(path)
        coords = np.asarray(data["coords"], dtype=np.float64)  # [M, N, 3]
        out = np.zeros((ctx.n_res, self.dim))
        if coords.ndim != 3 or coords.shape[1] < ctx.struct.n_res:
            _warn_once("ensemble_shape", "tập cấu hình %s sai chiều -> trả 0", ctx.antigen_name)
            return out
        # RMSF sau khi căn từng khung về khung đầu bằng Kabsch
        ref = coords[0]
        aligned = [ref]
        for frame in coords[1:]:
            ref_c = ref - ref.mean(0)
            frame_c = frame - frame.mean(0)
            u, _, vt = np.linalg.svd(frame_c.T @ ref_c)
            d = np.sign(np.linalg.det(u @ vt))
            rot = u @ np.diag([1.0, 1.0, d]) @ vt
            aligned.append(frame_c @ rot + ref.mean(0))
        stack = np.stack(aligned)
        rmsf = np.sqrt(((stack - stack.mean(0)) ** 2).sum(-1).mean(0))
        out[:, 0] = rmsf[ctx.keep] / 5.0
        if "plddt" in data:
            out[:, 1] = np.asarray(data["plddt"])[ctx.keep] / 100.0
        out[:, 2] = (rmsf[ctx.keep] > rmsf.mean()).astype(float)
        return out


@register
class SurfaceElectrostaticsPB(Channel):
    """KHUNG CHƯA CÀI ĐẦY. Điện thế bề mặt theo Poisson-Boltzmann.

    Dữ liệu cần: `{antigen_name}.npz` trong `data.apbs_dir`, khoá `potential`
    dạng [n_res] (điện thế trung bình trên bề mặt tiếp cận của từng residue),
    sinh bằng `pdb2pqr` + `apbs` trên máy phuong. Kênh thô dùng được ngay là
    `electrostatics_coarse`.
    """

    name = "surface_electrostatics_pb"
    dim = 1
    status = "skeleton"
    doc = "điện thế Poisson-Boltzmann; cần npz do pdb2pqr+apbs sinh (chưa cài)"

    def available(self, ctx: ChannelContext) -> bool:
        root = ctx.paths.get("apbs_dir")
        path = Path(root) / f"{ctx.antigen_name}.npz" if root else None
        if path is None or not path.exists():
            _warn_once("apbs", "kênh surface_electrostatics_pb: chưa có dữ liệu APBS -> trả 0")
            return False
        return True

    def compute(self, ctx: ChannelContext) -> np.ndarray:
        root = ctx.paths["apbs_dir"]
        data = np.load(Path(root) / f"{ctx.antigen_name}.npz")
        potential = np.asarray(data["potential"], dtype=np.float64)
        return (potential[ctx.keep] / 10.0).reshape(-1, 1)
