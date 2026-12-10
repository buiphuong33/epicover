#!/usr/bin/env python3
"""Chạy cả ba ô từ đầu đến cuối trên dữ liệu TỔNG HỢP, không cần PDB hay GPU.

Mục đích duy nhất: chứng minh đường ống không lỗi. Mọi con số in ra đây đo trên
nhãn giả, KHÔNG phải hiệu năng của mô hình. Đừng đưa vào bài.

    python scripts/smoke_test.py            # ~1 phút trên CPU
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.config import load_config                                      # noqa: E402
from epicover.data.synthetic import synthetic_index, write_synthetic_embeddings  # noqa: E402
from epicover.train.loop import pick_device                                   # noqa: E402
from epicover.train.runner import format_table, run_decomposition             # noqa: E402
from epicover.utils.logging import setup_logging                              # noqa: E402
from epicover.utils.seed import set_seed                                     # noqa: E402

EMB_DIM = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--antigens", type=int, default=12)
    parser.add_argument("--residues", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--keep", default=None, help="giữ dữ liệu tạm ở thư mục này")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging()
    set_seed(0)

    with TemporaryDirectory() as tmp:
        root = Path(args.keep or tmp)
        root.mkdir(parents=True, exist_ok=True)
        index, structures = synthetic_index(n_antigens=args.antigens, n_res=args.residues, seed=1)
        write_synthetic_embeddings(str(root / "emb"), index, dim=EMB_DIM, seed=2, signal=1.5)

        cfg = load_config(
            None,
            [
                f'data.emb_dir="{root / "emb"}"',
                f'data.cache_dir="{root / "cache"}"',
                f"data.embedding_dim={EMB_DIM}",
                "data.max_residues=0",
                f"train.max_epochs={args.epochs}",
                "train.batch_antigens=2",
                "train.patience=0",
                "train.val_frac=0.25",
                "graph.k=8",
                f"eval.n_splits={args.folds}",
                "eval.bootstrap=50",
                'channels.enabled=["residue_onehot","rsa","surface_geometry"]',
            ],
        )
        device = pick_device("cpu")
        logger.info(
            "dữ liệu tổng hợp: %d kháng nguyên x %d residue, %d fold, %d epoch",
            args.antigens, args.residues, args.folds, args.epochs,
        )

        output = run_decomposition(cfg, index, device=device, structures=structures)
        print()
        print(format_table(output["summary"]))
        print()
        print("=" * 70)
        print("CÁC SỐ TRÊN ĐO TRÊN NHÃN GIẢ. Không phải hiệu năng. Không đưa vào bài.")
        print("Ý nghĩa duy nhất: ba ô dựng được, huấn luyện được, đo được.")
        print("=" * 70)

        for cell in ("seq_only", "geom_only", "residual"):
            runs = output["per_fold"][cell]
            assert runs, f"ô {cell} không chạy fold nào"
            for run in runs:
                assert run["n_residues"] > 0, f"{cell}: không có residue nào có nhãn"
        print("\nđường ống OK: 3 ô x %d fold, có dự đoán ở mọi fold." % args.folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
