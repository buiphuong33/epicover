#!/usr/bin/env python3
"""Tiền tính embedding mô hình ngôn ngữ cho mọi kháng nguyên trong epitopes.csv.

Định dạng mà loader CHỜ (đừng đổi):
    {emb_dir}/{antigen_name}.npy   dạng [L_trình_tự_công_bố, D], float32

Chỉ số theo TRÌNH TỰ trong `epitopes.csv`, KHÔNG theo cấu trúc. `load_embedding`
tán xạ về các residue của cấu trúc qua `struct.seq_index`, nên nếu ghi theo chỉ
số cấu trúc thì nhãn và embedding lệch nhau mà không báo lỗi.

CHƯA CHẠY THỬ: container viết script này không tải được trọng số (Hugging Face và
API Forge bị chặn, không có GPU). Phần gọi mô hình bên dưới viết theo API đã công
bố, phuong chạy lần đầu trên máy GPU và sửa nếu tên hàm lệch.

    # ESM-C 6B (EvolutionaryScale) — pip install esm
    python scripts/precompute_embeddings.py --config configs/base.yaml --backend esmc

    # ESM2-650M (fair-esm), nhẹ hơn nhiều, để chạy thử đường ống trước
    python scripts/precompute_embeddings.py --config configs/base.yaml \
        --backend esm2 --emb-dir data/embeddings_esm2 --set data.embedding_dim=1280
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.config import load_config                 # noqa: E402
from epicover.data.robep_io import load_robep_index      # noqa: E402
from epicover.utils.logging import setup_logging         # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="a.b=val")
    parser.add_argument("--backend", choices=("esmc", "esm2"), default="esmc")
    parser.add_argument("--model", default=None, help="tên trọng số; mặc định tuỳ backend")
    parser.add_argument("--emb-dir", default=None, help="ghi đè data.emb_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-length", type=int, default=2800, help="trình tự dài hơn sẽ chia đoạn có gối")
    parser.add_argument("--overlap", type=int, default=256, help="độ gối khi chia đoạn")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="chỉ làm N kháng nguyên đầu (để thử)")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in việc phải làm, không nạp mô hình")
    return parser.parse_args()


# --------------------------------------------------------------------------- backends
class Esm2Backend:
    """fair-esm ESM2. Dùng để chạy thử đường ống: 650M chạy được trên GPU nhỏ."""

    def __init__(self, model_name: str | None, device: str) -> None:
        import torch
        import esm

        self.torch = torch
        name = model_name or "esm2_t33_650M_UR50D"
        self.model, alphabet = getattr(esm.pretrained, name)()
        self.n_layers = self.model.num_layers
        self.batch_converter = alphabet.get_batch_converter()
        self.model = self.model.to(device).eval()
        self.device = device

    @property
    def dim(self) -> int:
        return int(self.model.embed_dim)

    def encode(self, seq: str) -> np.ndarray:
        _, _, tokens = self.batch_converter([("x", seq)])
        tokens = tokens.to(self.device)
        with self.torch.no_grad():
            out = self.model(tokens, repr_layers=[self.n_layers])
        rep = out["representations"][self.n_layers][0]
        return rep[1 : len(seq) + 1].float().cpu().numpy()  # bỏ BOS/EOS


class EsmcBackend:
    """ESM-C (EvolutionaryScale, `pip install esm`). Trọng số 6B cần GPU lớn.

    API theo tài liệu đã công bố của gói `esm`:
        ESMC.from_pretrained(name)  ->  .encode(ESMProtein(sequence=...))
                                    ->  .logits(..., LogitsConfig(return_embeddings=True))
    Nếu tên hàm trong bản phuong cài khác, sửa đúng ba dòng trong `encode`.
    """

    def __init__(self, model_name: str | None, device: str) -> None:
        import torch
        from esm.models.esmc import ESMC

        self.torch = torch
        self.name = model_name or "esmc_600m"   # đổi sang trọng số 6B khi có
        self.model = ESMC.from_pretrained(self.name).to(device).eval()
        self.device = device

    @property
    def dim(self) -> int:
        return int(self.model.embed.embedding_dim)

    def encode(self, seq: str) -> np.ndarray:
        from esm.sdk.api import ESMProtein, LogitsConfig

        protein = ESMProtein(sequence=seq)
        with self.torch.no_grad():
            encoded = self.model.encode(protein)
            out = self.model.logits(encoded, LogitsConfig(sequence=True, return_embeddings=True))
        emb = out.embeddings
        if emb.ndim == 3:
            emb = emb[0]
        emb = emb.float().cpu().numpy()
        if emb.shape[0] == len(seq) + 2:        # có BOS/EOS
            emb = emb[1:-1]
        if emb.shape[0] != len(seq):
            raise RuntimeError(
                f"embedding dài {emb.shape[0]} nhưng trình tự dài {len(seq)}; "
                "sửa phần cắt BOS/EOS trong EsmcBackend.encode"
            )
        return emb


def build_backend(args: argparse.Namespace):
    if args.backend == "esm2":
        return Esm2Backend(args.model, args.device)
    return EsmcBackend(args.model, args.device)


def encode_long(backend, seq: str, max_length: int, overlap: int) -> np.ndarray:
    """Trình tự dài hơn `max_length`: chia đoạn có gối, trung bình phần gối.

    Phần gối được trung bình thay vì cắt cứng, vì residue ở sát mép cửa sổ có
    bối cảnh thiếu một bên.
    """
    if len(seq) <= max_length:
        return backend.encode(seq)
    step = max(max_length - overlap, 1)
    total = None
    count = None
    for start in range(0, len(seq), step):
        chunk = seq[start : start + max_length]
        if not chunk:
            break
        emb = backend.encode(chunk)
        if total is None:
            total = np.zeros((len(seq), emb.shape[1]), dtype=np.float64)
            count = np.zeros((len(seq), 1), dtype=np.float64)
        total[start : start + len(chunk)] += emb
        count[start : start + len(chunk)] += 1.0
        if start + max_length >= len(seq):
            break
    return (total / np.maximum(count, 1.0)).astype(np.float32)


def main() -> int:
    args = parse_args()
    logger = setup_logging()
    cfg = load_config(args.config, args.overrides)
    emb_dir = Path(args.emb_dir or cfg["data"]["emb_dir"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    index = load_robep_index(cfg["data"]["robep_dir"])
    names = sorted(index.records)
    if args.limit:
        names = names[: args.limit]

    todo = [n for n in names if args.overwrite or not (emb_dir / f"{n}.npy").exists()]
    lengths = [len(index.records[n].sequence) for n in names]
    logger.info(
        "%d kháng nguyên, %d cần tính; chiều dài trình tự: trung vị %d, dài nhất %d",
        len(names), len(todo), int(np.median(lengths)), int(np.max(lengths)),
    )
    if args.dry_run:
        logger.info("dry-run: không nạp mô hình. Sẽ ghi vào %s", emb_dir)
        return 0
    if not todo:
        logger.info("không có gì phải làm (dùng --overwrite để tính lại)")
        return 0

    backend = build_backend(args)
    expected = int(cfg["data"].get("embedding_dim", 0) or 0)
    if expected and backend.dim != expected:
        logger.warning(
            "mô hình cho %d chiều nhưng data.embedding_dim=%d. Sửa config, "
            "nếu không loader sẽ báo lỗi khi nạp.", backend.dim, expected,
        )

    for i, name in enumerate(todo, 1):
        seq = index.records[name].sequence
        emb = encode_long(backend, seq, args.max_length, args.overlap)
        if emb.shape[0] != len(seq):
            raise RuntimeError(f"{name}: embedding {emb.shape} không khớp trình tự dài {len(seq)}")
        np.save(emb_dir / f"{name}.npy", emb.astype(np.float32))
        if i % 25 == 0 or i == len(todo):
            logger.info("%d/%d  %s  [%d, %d]", i, len(todo), name, emb.shape[0], emb.shape[1])

    logger.info("xong. %d tệp trong %s", len(todo), emb_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
