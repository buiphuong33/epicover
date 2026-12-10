#!/usr/bin/env python3
"""Bảng phân rã: ba ô x N fold, cùng một ngân sách huấn luyện. Script chính.

    python scripts/run_decomposition.py --config configs/base.yaml
    python scripts/run_decomposition.py --config configs/base.yaml --cells geom_only
    python scripts/run_decomposition.py --config configs/base.yaml --set eval.n_splits=5

Thứ tự ô là bắt buộc: `seq_only` phải chạy trước `residual` trong cùng fold, vì
`residual` dùng lại ĐÚNG mô hình `seq_only` của fold đó làm `f_seq` đóng băng.
Nhờ vậy `g` nhận cùng số epoch, cùng dữ liệu, cùng tập val như hai ô kia — ngân
sách bằng nhau là thật, không phải quy ước.

CẤU HÌNH TỪNG Ô: script này lấy `configs/base.yaml` rồi tự đặt `model.arch` cho
mỗi ô, và với `geom_only` tự tắt embedding trong `g`. Ba tệp
`configs/{seq_only,geom_only,residual}.yaml` dùng khi chạy một ô bằng
scripts/train.py; kênh và siêu tham số ở đây lấy từ `--config`, nên muốn đổi tập
kênh thì sửa `channels.enabled` của tệp truyền vào, hoặc `--set`.

Nếu chưa có embedding, chạy ô chỉ hình học một mình được ngay:
    python scripts/run_decomposition.py --config configs/geom_only.yaml --cells geom_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.channels import describe_channels                             # noqa: E402
from epicover.config import dump_config, load_config                        # noqa: E402
from epicover.data.robep_io import load_robep_index                         # noqa: E402
from epicover.train.loop import pick_device                                 # noqa: E402
from epicover.train.runner import CELLS, format_table, run_decomposition    # noqa: E402
from epicover.utils.logging import setup_logging                            # noqa: E402
from epicover.utils.seed import set_seed                                    # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="a.b=val")
    parser.add_argument(
        "--cells", nargs="*", default=list(CELLS), choices=list(CELLS),
        help="ô cần chạy; giữ nguyên thứ tự seq_only -> geom_only -> residual",
    )
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k not in ("y", "p", "groups", "config")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = Path(args.out_dir or Path(cfg["out_dir"]) / f"{cfg['run_name']}_decomposition")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / "run.log")
    set_seed(int(cfg["seed"]))
    dump_config(cfg, out_dir / "config.yaml")

    cells = list(args.cells)
    if "residual" in cells and "seq_only" in cells and cells.index("seq_only") > cells.index("residual"):
        raise SystemExit("seq_only phải đứng trước residual")

    device = pick_device(cfg["device"])
    index = load_robep_index(cfg["data"]["robep_dir"])
    logger.info("thiết bị %s; %d kháng nguyên; ô: %s", device, len(index.records), ", ".join(cells))
    logger.info(
        "split_mode=%s%s",
        cfg["eval"]["split_mode"],
        "  (CHÚ Ý: chế độ official chỉ phủ 718/756 kháng nguyên, bỏ 38 cái)"
        if cfg["eval"]["split_mode"] == "official" else "",
    )
    logger.info("kênh đi vào g:\n%s", describe_channels(cfg["channels"]["enabled"]))

    output = run_decomposition(cfg, index, cells=cells, device=device, out_dir=out_dir)
    summary = output["summary"]

    table = format_table(summary)
    print()
    print(table)
    with open(out_dir / "table.md", "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(_jsonable(summary), handle, ensure_ascii=False, indent=2)

    print()
    print("CÁCH ĐỌC:")
    print("  geom_only ~ tỉ lệ dương                 -> cấu trúc không mang tín hiệu dùng được.")
    print("  geom_only cao, residual ~ seq_only      -> cấu trúc có tín hiệu thật nhưng TRÙNG LẶP")
    print("                                             với những gì mô hình ngôn ngữ đã biết.")
    print("  residual > seq_only, Wilcoxon p nhỏ     -> cấu trúc có thông tin BỔ SUNG.")
    logger.info("kết quả: %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
