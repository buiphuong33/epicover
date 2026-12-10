#!/usr/bin/env python3
"""Dựng cache cấu trúc và KIỂM TRA phép căn nhãn.

Đây là việc đầu tiên phải làm trên máy GPU, trước cả tests và huấn luyện. Nếu
phép căn trình tự lệch thì mọi con số sau đó vô nghĩa, và kiểu lỗi đó không báo
lỗi: nó chỉ làm nhãn dịch đi vài residue.

Hai đường kiểm độc lập:
  1. Tỉ lệ đồng nhất của phép căn BLOSUM62 (`align_labels`), và số residue nhận
     `label = -1` vì không căn được.
  2. Đối chiếu residue dương sau khi căn với `epitope_resseq` đọc từ
     `antigen_metadata.csv` — hai đường này không dùng chung một dòng mã nào,
     nên lệch nhau là có lỗi thật.

    python scripts/precompute_structures.py --config configs/base.yaml --limit 10
    python scripts/precompute_structures.py --config configs/base.yaml   # toàn bộ
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.config import load_config                                      # noqa: E402
from epicover.data.robep_io import load_robep_index                          # noqa: E402
from epicover.data.structure import align_labels, get_or_build               # noqa: E402
from epicover.utils.logging import setup_logging                             # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="a.b=val")
    parser.add_argument("--limit", type=int, default=0, help="chỉ làm N kháng nguyên đầu")
    parser.add_argument("--rebuild", action="store_true", help="bỏ qua cache")
    parser.add_argument("--report", default="runs/structure_report.json")
    return parser.parse_args()


def check_one(record, struct) -> dict:
    """Báo cáo một kháng nguyên: đồng nhất phép căn + đối chiếu với metadata."""
    _, _, identity = align_labels(struct.seq, record.sequence, record.label)
    label = struct.label
    unmapped = int((label < 0).sum())

    # đường kiểm độc lập: resseq dương theo phép căn vs. resseq dương theo metadata
    aligned_pos = {int(r) for r in struct.resseq[label > 0]}
    meta_pos = {int(r) for r in record.epitope_resseq}
    in_struct = set(int(r) for r in struct.resseq)
    meta_in_struct = meta_pos & in_struct      # metadata có thể nêu residue không có trong chuỗi này

    inter = aligned_pos & meta_in_struct
    union = aligned_pos | meta_in_struct
    return {
        "antigen": record.antigen_name,
        "n_res_struct": int(struct.n_res),
        "n_res_seq": len(record.sequence),
        "identity": round(float(identity), 4),
        "unmapped": unmapped,
        "unmapped_frac": round(unmapped / max(struct.n_res, 1), 4),
        "n_pos_aligned": len(aligned_pos),
        "n_pos_metadata": len(meta_pos),
        "n_pos_metadata_in_chain": len(meta_in_struct),
        "jaccard_vs_metadata": round(len(inter) / len(union), 4) if union else None,
        "only_aligned": sorted(aligned_pos - meta_in_struct)[:20],
        "only_metadata": sorted(meta_in_struct - aligned_pos)[:20],
    }


def main() -> int:
    args = parse_args()
    logger = setup_logging()
    cfg = load_config(args.config, args.overrides)

    index = load_robep_index(cfg["data"]["robep_dir"])
    names = sorted(index.records)
    if args.limit:
        names = names[: args.limit]
    logger.info("%d kháng nguyên; pdb_dir=%s", len(names), cfg["data"]["pdb_dir"])

    rows = []
    failures = []
    for i, name in enumerate(names, 1):
        record = index.records[name]
        try:
            struct = get_or_build(
                record,
                cfg["data"]["pdb_dir"],
                cfg["data"]["cache_dir"],
                exclude_antibody_chains=bool(cfg["data"]["exclude_antibody_chains"]),
                rebuild=args.rebuild,
            )
        except Exception as exc:  # noqa: BLE001 — muốn thấy HẾT các kiểu lỗi, không dừng ở cái đầu
            failures.append({"antigen": name, "error": f"{type(exc).__name__}: {exc}"})
            logger.warning("%s: %s", name, exc)
            continue
        rows.append(check_one(record, struct))
        if i % 50 == 0:
            logger.info("%d/%d", i, len(names))

    if not rows:
        logger.error("không dựng được cấu trúc nào. %d lỗi.", len(failures))
        _write(args.report, rows, failures)
        return 1

    ident = np.array([r["identity"] for r in rows])
    unmapped = np.array([r["unmapped_frac"] for r in rows])
    jac = np.array([r["jaccard_vs_metadata"] for r in rows if r["jaccard_vs_metadata"] is not None])

    print()
    print(f"dựng được {len(rows)}/{len(names)} kháng nguyên, {len(failures)} lỗi")
    print()
    print("phép căn trình tự (BLOSUM62), tỉ lệ đồng nhất:")
    print(f"  trung vị {np.median(ident):.4f}   tối thiểu {ident.min():.4f}   "
          f"dưới 0,80: {int((ident < 0.80).sum())} kháng nguyên")
    print("residue không căn được (label = -1), theo tỉ lệ:")
    print(f"  trung vị {np.median(unmapped):.4f}   lớn nhất {unmapped.max():.4f}   "
          f"trên 10%: {int((unmapped > 0.10).sum())} kháng nguyên")
    if jac.size:
        print("đối chiếu nhãn đã căn vs. epitope_resseq trong metadata (Jaccard):")
        print(f"  trung vị {np.median(jac):.4f}   tối thiểu {jac.min():.4f}   "
              f"dưới 0,90: {int((jac < 0.90).sum())} kháng nguyên")
    print()
    print("ĐỌC KẾT QUẢ: Jaccard trung vị gần 1 thì phép căn đúng. Nếu nó thấp mà")
    print("tỉ lệ đồng nhất lại cao, nhãn bị DỊCH -- sửa align_labels trước mọi")
    print("việc khác, vì mọi con số đo sau đó sẽ sai mà không báo lỗi.")

    worst = sorted(rows, key=lambda r: (r["jaccard_vs_metadata"] is None, r["jaccard_vs_metadata"] or 0))[:10]
    print()
    print("10 kháng nguyên tệ nhất theo Jaccard:")
    for r in worst:
        print(f"  {r['antigen']:<10} jaccard={r['jaccard_vs_metadata']} identity={r['identity']} "
              f"unmapped={r['unmapped_frac']} pos_aligned={r['n_pos_aligned']} pos_meta={r['n_pos_metadata_in_chain']}")

    _write(args.report, rows, failures)
    logger.info("báo cáo đầy đủ: %s", args.report)
    return 0


def _write(path: str, rows: list, failures: list) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"rows": rows, "failures": failures}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
