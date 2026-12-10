"""Giao diện kênh đặc trưng.

Mỗi kênh là một nguồn THÔNG TIN, không phải một cách xử lý. Nhánh hình học `g`
chỉ nhìn thấy những kênh được bật trong `channels.enabled`.

Thêm một kênh mới:

    from epicover.channels.base import Channel, register

    @register
    class MyChannel(Channel):
        name = "my_channel"
        dim = 4
        status = "implemented"
        def compute(self, ctx):
            return np.zeros((ctx.n_res, self.dim))

`status` nói thật về mức hoàn thiện:
  implemented        - tính đầy đủ từ dữ liệu có sẵn
  implemented_coarse - tính được nhưng là xấp xỉ thô, xem docstring
  needs_external     - mã có nhưng cần dữ liệu ngoài (MSA, ensemble); thiếu thì trả 0
  skeleton           - chỉ có khung, luôn trả 0
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..data.structure import StructureData

logger = logging.getLogger("epicover.channels")

VALID_STATUS = ("implemented", "implemented_coarse", "needs_external", "skeleton")


@dataclass
class ChannelContext:
    """Mọi thứ một kênh được phép đọc, giới hạn ở các residue đang xét."""

    antigen_name: str
    struct: StructureData
    keep: np.ndarray                 # [n] chỉ số residue giữ lại (bề mặt) trong StructureData
    coords: np.ndarray               # [n, 3] C-alpha
    coords_cb: np.ndarray            # [n, 3]
    coords_bb: np.ndarray            # [n, 4, 3]
    seq: str                         # [n] trình tự của các residue giữ lại
    full_seq: str                    # trình tự đầy đủ của cấu trúc (trước khi lọc bề mặt)
    full_coords: np.ndarray          # [N, 3] C-alpha của toàn chuỗi, cho tính độ sâu
    rsa_chain: np.ndarray            # [n]
    rsa_context: np.ndarray          # [n]
    resseq: np.ndarray               # [n]
    options: Dict[str, Any] = field(default_factory=dict)
    paths: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_res(self) -> int:
        return len(self.coords)


class Channel:
    """Lớp nền của một kênh đặc trưng theo từng residue."""

    name: str = "base"
    dim: int = 0
    status: str = "skeleton"
    #: mô tả ngắn, in ra trong báo cáo cấu hình
    doc: str = ""

    def __init__(self, **options: Any) -> None:
        self.options = options

    def available(self, ctx: ChannelContext) -> bool:
        """Kênh có dữ liệu để tính trên kháng nguyên này hay không."""
        return self.status in ("implemented", "implemented_coarse")

    def compute(self, ctx: ChannelContext) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, ctx: ChannelContext) -> np.ndarray:
        if not self.available(ctx):
            return np.zeros((ctx.n_res, self.dim), dtype=np.float32)
        out = np.asarray(self.compute(ctx), dtype=np.float32)
        if out.shape != (ctx.n_res, self.dim):
            raise ValueError(
                f"kênh {self.name} trả về {out.shape}, cần {(ctx.n_res, self.dim)}"
            )
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


REGISTRY: Dict[str, type[Channel]] = {}


def register(cls: type[Channel]) -> type[Channel]:
    if cls.status not in VALID_STATUS:
        raise ValueError(f"{cls.name}: status không hợp lệ {cls.status!r}")
    if cls.name in REGISTRY:
        raise ValueError(f"kênh trùng tên: {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


def get_channel(name: str, **options: Any) -> Channel:
    if name not in REGISTRY:
        raise KeyError(f"không có kênh {name!r}; đang có: {sorted(REGISTRY)}")
    return REGISTRY[name](**options)


def build_channels(names: Sequence[str], options: Dict[str, Dict[str, Any]] | None = None) -> List[Channel]:
    options = options or {}
    return [get_channel(name, **options.get(name, {})) for name in names]


def channel_features(
    channels: Sequence[Channel], ctx: ChannelContext
) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    """Nối các kênh thành một ma trận [n, D] và trả về bản đồ cột.

    Bản đồ cột dùng cho ablation theo kênh: (tên, cột đầu, cột cuối).
    """
    blocks: List[np.ndarray] = []
    spec: List[Tuple[str, int, int]] = []
    cursor = 0
    for channel in channels:
        block = channel(ctx)
        blocks.append(block)
        spec.append((channel.name, cursor, cursor + channel.dim))
        cursor += channel.dim
    if not blocks:
        return np.zeros((ctx.n_res, 0), dtype=np.float32), spec
    return np.concatenate(blocks, axis=1).astype(np.float32), spec


def channel_dim(names: Sequence[str]) -> int:
    return sum(REGISTRY[name].dim for name in names)


def describe_channels(names: Sequence[str]) -> str:
    rows = [f"{REGISTRY[n].name:<22} dim={REGISTRY[n].dim:<3} {REGISTRY[n].status:<18} {REGISTRY[n].doc}" for n in names]
    return "\n".join(rows)
