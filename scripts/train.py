#!/usr/bin/env python3
"""Huấn luyện MỘT ô trên MỘT fold. Để chạy cả bảng, dùng run_decomposition.py.

    python scripts/train.py --config configs/seq_only.yaml
    python scripts/train.py --config configs/geom_only.yaml
    python scripts/train.py --config configs/residual.yaml \
        --set model.f_seq_checkpoint='"runs/seq_only/checkpoint.pt"'

Lưu ý về ô `residual`: chạy một mình thì phải trỏ `model.f_seq_checkpoint` tới
checkpoint của ô `seq_only`. Nếu muốn ngân sách huấn luyện bằng nhau giữa ba ô
đúng theo thiết kế thì ĐỪNG dùng script này, dùng run_decomposition.py: nó dùng
lại đúng mô hình `seq_only` của cùng fold.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.config import dump_config, load_config                        # noqa: E402
from epicover.data.robep_io import load_robep_index                         # noqa: E402
from epicover.eval.metrics import compute_metrics                           # noqa: E402
from epicover.train.loop import (                                           # noqa: E402
    make_loader, pick_device, predict, save_checkpoint, train_model,
)
from epicover.train.runner import fold_list, split_train_val                # noqa: E402
from epicover.utils.logging import setup_logging                            # noqa: E402
from epicover.utils.seed import set_seed                                    # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="a.b=val")
    parser.add_argument("--fold", type=int, default=0, help="chỉ số fold theo eval.split_mode")
    parser.add_argument("--out-dir", default=None, help="ghi đè out_dir/run_name")
    return parser.parse_args()


def load_f_seq_state(path: str) -> dict:
    """Lấy trọng số f_seq từ checkpoint của ô seq_only."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if "state_dict" in blob else blob
    prefix = "f_seq."
    out = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not out:
        raise ValueError(f"{path}: không có tham số nào bắt đầu bằng 'f_seq.'")
    return out


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = Path(args.out_dir or Path(cfg["out_dir"]) / cfg["run_name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / "train.log")
    set_seed(int(cfg["seed"]))
    dump_config(cfg, out_dir / "config.yaml")

    device = pick_device(cfg["device"])
    logger.info("thiết bị %s, ô %s", device, cfg["model"]["arch"])

    index = load_robep_index(cfg["data"]["robep_dir"])
    folds = fold_list(cfg, index)
    if not 0 <= args.fold < len(folds):
        raise SystemExit(f"--fold phải trong [0, {len(folds)}), nhận {args.fold}")
    fold_name, train_names, test_names = folds[args.fold]
    train_sub, val_sub = split_train_val(
        train_names, index, float(cfg["train"]["val_frac"]), int(cfg["seed"])
    )
    logger.info(
        "%s: %d train / %d val / %d test kháng nguyên",
        fold_name, len(train_sub), len(val_sub), len(test_names),
    )

    f_seq_state = None
    if cfg["model"]["arch"] == "residual":
        ckpt = cfg["model"].get("f_seq_checkpoint")
        if not ckpt:
            raise SystemExit(
                "ô residual cần model.f_seq_checkpoint. Huấn luyện ô seq_only trước, "
                "hoặc dùng scripts/run_decomposition.py."
            )
        f_seq_state = load_f_seq_state(ckpt)
        logger.info("nạp f_seq từ %s rồi đóng băng", ckpt)

    result = train_model(
        cfg, train_sub, val_sub, index, device, f_seq_state=f_seq_state, tag=f"{fold_name}/{cfg['model']['arch']}"
    )
    save_checkpoint(out_dir / "checkpoint.pt", cfg, result)

    test_loader = make_loader(test_names, index, cfg, shuffle=False)
    y, p, groups = predict(result["model"], test_loader, device)
    metrics = compute_metrics(y, p, result["threshold"])

    report = {
        "fold": fold_name,
        "cell": cfg["model"]["arch"],
        "val_ap": result["val_ap"],
        "best_epoch": result["best_epoch"],
        "threshold": result["threshold"],
        "test": metrics,
        "n_test_residues": int(len(y)),
        "n_test_antigens": int(len(set(groups.tolist()))) if len(groups) else 0,
        "positive_rate": float(y.mean()) if len(y) else None,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print()
    print(f"{fold_name} / {cfg['model']['arch']}")
    for name in ("ap", "auprc", "mcc", "f1", "auroc", "precision", "recall"):
        print(f"  {name:<10} {metrics[name]:.4f}")
    print(f"  tỉ lệ dương {report['positive_rate']:.4f} trên {report['n_test_residues']} residue")
    logger.info("kết quả: %s", out_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
