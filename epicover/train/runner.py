"""Chạy bảng phân rã: ba ô, cùng một ngân sách huấn luyện, qua nhiều split.

Ba ô:
  seq_only  - chỉ embedding trình tự, không hình học.
  geom_only - BỎ HẲN embedding; chỉ RSA, one-hot loại residue, hình học.
  residual  - logit = f_seq(đóng băng) + g. f_seq dùng lại ĐÚNG mô hình của ô
              seq_only trong cùng fold, nên ngân sách của nhánh học được (g)
              bằng ngân sách của hai ô kia: cùng số epoch, cùng dữ liệu.

Cách đọc kết quả (viết ra đây để khỏi đọc lệch về sau):
  geom_only xấp xỉ tỉ lệ dương  -> hình học không mang tín hiệu dùng được.
  geom_only cao nhưng residual ~ seq_only -> hình học có tín hiệu thật nhưng
      TRÙNG LẶP với những gì mô hình ngôn ngữ đã biết.
  residual > seq_only có ý nghĩa qua các fold -> hình học có thông tin BỔ SUNG.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import Config, apply_overrides
from ..data.robep_io import RobepIndex, cluster_kfold
from ..eval.metrics import (
    METRIC_NAMES,
    aggregate_folds,
    bootstrap_ci,
    compute_metrics,
    per_antigen_metrics,
)
from .loop import make_loader, pick_device, predict, save_checkpoint, train_model

logger = logging.getLogger("epicover.runner")

CELLS = ("seq_only", "geom_only", "residual")


def split_train_val(
    names: Sequence[str], index: RobepIndex, val_frac: float, seed: int
) -> Tuple[List[str], List[str]]:
    """Tách val theo CỤM, để val không chứa họ hàng của train."""
    if val_frac <= 0:
        return list(names), list(names)
    n_splits = max(int(round(1.0 / val_frac)), 2)
    folds = cluster_kfold(names, index.member_to_cluster, n_splits=n_splits, seed=seed)
    train, val = folds[0]
    return train, val


def fold_list(cfg: Dict[str, Any], index: RobepIndex) -> List[Tuple[str, List[str], List[str]]]:
    """Danh sách (tên fold, train, test) theo `eval.split_mode`."""
    mode = cfg["eval"]["split_mode"]
    if mode == "official":
        return [("official", index.names("train"), index.names("test"))]
    if mode == "cluster_kfold":
        pool = sorted(set(index.names("train")) | set(index.names("test")))
        folds = cluster_kfold(
            pool, index.member_to_cluster, n_splits=int(cfg["eval"]["n_splits"]), seed=int(cfg["seed"])
        )
        return [(f"fold{i}", tr, te) for i, (tr, te) in enumerate(folds)]
    raise ValueError(f"eval.split_mode phải là cluster_kfold hoặc official, nhận {mode!r}")


def _cell_config(cfg: Dict[str, Any], cell: str) -> Config:
    """Cấu hình của một ô. geom_only bỏ embedding, seq_only bỏ kênh hình học."""
    overrides = [f"model.arch=\"{cell}\""]
    out = Config(apply_overrides(dict(cfg), overrides))
    if cell == "geom_only":
        # bắt buộc: g không được thấy embedding ở ô này
        out["model"]["g"] = dict(out["model"]["g"])
        out["model"]["g"]["use_sequence_embedding"] = False
        out["model"]["g"]["zero_init_output"] = False
    return out


def run_cell(
    cfg: Dict[str, Any],
    cell: str,
    index: RobepIndex,
    train_names: Sequence[str],
    test_names: Sequence[str],
    device: torch.device,
    f_seq_state: Optional[Dict[str, torch.Tensor]] = None,
    structures: Optional[Dict[str, Any]] = None,
    tag: str = "",
) -> Dict[str, Any]:
    """Huấn luyện một ô và đo trên tập test của fold."""
    cell_cfg = _cell_config(cfg, cell)
    train_sub, val_sub = split_train_val(
        train_names, index, float(cell_cfg["train"]["val_frac"]), int(cell_cfg["seed"])
    )
    result = train_model(
        cell_cfg, train_sub, val_sub, index, device,
        f_seq_state=f_seq_state, structures=structures, tag=f"{tag}/{cell}",
    )
    test_loader = make_loader(test_names, index, cell_cfg, shuffle=False, structures=structures)
    y, p, groups = predict(result["model"], test_loader, device)
    metrics = compute_metrics(y, p, result["threshold"])
    return {
        "cell": cell,
        "metrics": metrics,
        "threshold": result["threshold"],
        "val_ap": result["val_ap"],
        "best_epoch": result["best_epoch"],
        "n_residues": int(len(y)),
        "n_antigens": int(len(set(groups.tolist()))) if len(groups) else 0,
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "y": y,
        "p": p,
        "groups": groups,
        "result": result,
        "config": cell_cfg,
    }


def run_decomposition(
    cfg: Dict[str, Any],
    index: RobepIndex,
    cells: Sequence[str] = CELLS,
    device: Optional[torch.device] = None,
    out_dir: Optional[str | Path] = None,
    structures: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Chạy các ô trên mọi fold, trả kết quả thô + đã gộp."""
    device = device or pick_device(cfg["device"])
    folds = fold_list(cfg, index)
    out_dir = Path(out_dir) if out_dir else None

    per_fold: Dict[str, List[Dict[str, Any]]] = {cell: [] for cell in cells}
    pooled: Dict[str, Dict[str, np.ndarray]] = {}

    for fold_name, train_names, test_names in folds:
        logger.info(
            "%s: %d kháng nguyên train, %d test", fold_name, len(train_names), len(test_names)
        )
        f_seq_state: Optional[Dict[str, torch.Tensor]] = None
        for cell in cells:
            if cell == "residual" and f_seq_state is None:
                if "seq_only" in cells:
                    raise RuntimeError("ô residual cần ô seq_only chạy trước trong cùng fold")
                raise RuntimeError(
                    "ô residual cần trọng số f_seq: thêm 'seq_only' vào danh sách ô "
                    "hoặc truyền model.f_seq_checkpoint"
                )
            run = run_cell(
                cfg, cell, index, train_names, test_names, device,
                f_seq_state=f_seq_state if cell == "residual" else None,
                structures=structures, tag=fold_name,
            )
            per_fold[cell].append({k: v for k, v in run.items() if k != "result"})
            if cell == "seq_only":
                model = run["result"]["model"]
                f_seq_state = {
                    k: v.detach().cpu().clone() for k, v in model.f_seq.state_dict().items()
                }
            if out_dir is not None:
                save_checkpoint(
                    out_dir / "checkpoints" / f"{fold_name}_{cell}.pt", run["config"], run["result"]
                )
            logger.info(
                "%s/%s  AP %.4f  AUPRC %.4f  MCC %.4f  F1 %.4f",
                fold_name, cell, run["metrics"]["ap"], run["metrics"]["auprc"],
                run["metrics"]["mcc"], run["metrics"]["f1"],
            )

    summary: Dict[str, Any] = {"folds": [f[0] for f in folds], "cells": {}}
    for cell in cells:
        runs = per_fold[cell]
        y = np.concatenate([r["y"] for r in runs]) if runs else np.zeros(0)
        p = np.concatenate([r["p"] for r in runs]) if runs else np.zeros(0)
        groups = np.concatenate([r["groups"] for r in runs]) if runs else np.zeros(0, dtype=object)
        threshold = float(np.mean([r["threshold"] for r in runs])) if runs else 0.5
        pooled[cell] = {"y": y, "p": p, "groups": groups}
        summary["cells"][cell] = {
            "per_fold": [
                {"fold": folds[i][0], **{k: r["metrics"][k] for k in METRIC_NAMES},
                 "threshold": r["threshold"], "positive_rate": r["positive_rate"],
                 "n_residues": r["n_residues"], "n_antigens": r["n_antigens"]}
                for i, r in enumerate(runs)
            ],
            "across_folds": aggregate_folds([r["metrics"] for r in runs]),
            "pooled": compute_metrics(y, p, threshold),
            "pooled_ci": bootstrap_ci(
                y, p, groups, threshold,
                n_boot=int(cfg["eval"]["bootstrap"]),
                ci=float(cfg["eval"]["ci"]),
                unit=str(cfg["eval"]["bootstrap_unit"]),
                seed=int(cfg["seed"]),
            ),
            "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        }
    summary["paired_deltas"] = paired_deltas(pooled)
    return {"summary": summary, "pooled": pooled, "per_fold": per_fold}


def paired_deltas(pooled: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """So sánh theo cặp residual - seq_only trên cùng tập residue.

    Chỉ so khi hai ô cho ra cùng số residue theo cùng thứ tự (đúng khi dùng
    cùng fold và cùng cấu hình dữ liệu).
    """
    if "residual" not in pooled or "seq_only" not in pooled:
        return {}
    a, b = pooled["residual"], pooled["seq_only"]
    if len(a["y"]) != len(b["y"]) or not np.array_equal(a["y"], b["y"]):
        return {"note": "hai ô không trùng tập residue, bỏ phép so theo cặp"}
    from ..eval.metrics import compute_metrics as cm

    groups = a["groups"]
    unique = np.unique(groups)
    deltas = []
    for g in unique:
        mask = groups == g
        if a["y"][mask].sum() in (0, mask.sum()):
            continue
        deltas.append(cm(a["y"][mask], a["p"][mask])["ap"] - cm(b["y"][mask], b["p"][mask])["ap"])
    deltas_arr = np.asarray(deltas)
    if deltas_arr.size < 3:
        return {"n": int(deltas_arr.size)}

    # Wilcoxon BỎ ca hoà, nên p của nó nói về tập con KHÔNG hoà. Báo tỉ lệ thắng
    # trên cùng tập con đó, nếu không thì `wins/n_antigens` và `p` lẫn mẫu số:
    # ví dụ 319/718 = 44,4% (dưới một nửa) đi kèm p = 0,0025 trông như tự mâu thuẫn,
    # mà thật ra tỉ lệ đúng là 319/580 = 55,0%.
    eps = 1e-12
    tie = np.abs(deltas_arr) <= eps
    nontied = deltas_arr[~tie]
    out: Dict[str, Any] = {
        "metric": "ap",
        "n_antigens": int(deltas_arr.size),
        "ties": int(tie.sum()),
        "n_nontied": int(nontied.size),
        "mean_delta": float(deltas_arr.mean()),
        "median_delta": float(np.median(deltas_arr)),
        "wins": int((deltas_arr > eps).sum()),
        "losses": int((deltas_arr < -eps).sum()),
    }
    if nontied.size == 0:
        out.update(
            win_rate_nontied=float("nan"), mean_delta_nontied=float("nan"),
            median_delta_nontied=float("nan"),
            wilcoxon_stat=float("nan"), wilcoxon_p=float("nan"),
        )
        return out
    from scipy.stats import wilcoxon

    stat, pvalue = wilcoxon(nontied)
    out.update(
        win_rate_nontied=float((nontied > 0).mean()),
        mean_delta_nontied=float(nontied.mean()),
        median_delta_nontied=float(np.median(nontied)),
        wilcoxon_stat=float(stat),
        wilcoxon_p=float(pvalue),
    )
    return out


def format_table(summary: Dict[str, Any]) -> str:
    """Bảng markdown: trung bình ± độ lệch qua các fold, cộng khoảng tin cậy gộp."""
    # AUPRC bỏ khỏi bảng: nó lệch AP khoảng 0,0003 nên hai cột nói cùng một điều.
    # Vẫn tính và lưu trong summary.json, chỉ không in.
    lines = [
        "| ô | AP | MCC | F1 | AUROC |",
        "|---|---|---|---|---|",
    ]
    for cell, data in summary["cells"].items():
        row = [cell]
        for name in ("ap", "mcc", "f1", "auroc"):
            agg = data["across_folds"][name]
            row.append(f"{agg['mean']:.4f} ± {agg['std']:.4f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("Gộp toàn bộ residue của mọi fold, khoảng tin cậy bootstrap theo kháng nguyên:")
    lines.append("")
    lines.append("| ô | AP [CI] | MCC [CI] | tỉ lệ dương |")
    lines.append("|---|---|---|---|")
    for cell, data in summary["cells"].items():
        ap_ci = data["pooled_ci"]["ap"]
        mcc_ci = data["pooled_ci"]["mcc"]
        lines.append(
            f"| {cell} | {data['pooled']['ap']:.4f} [{ap_ci[0]:.4f}, {ap_ci[1]:.4f}] "
            f"| {data['pooled']['mcc']:.4f} [{mcc_ci[0]:.4f}, {mcc_ci[1]:.4f}] "
            f"| {data['positive_rate']:.4f} |"
        )
    delta = summary.get("paired_deltas") or {}
    if "mean_delta" in delta:
        nz = int(delta.get("n_nontied", 0))
        wr = delta.get("win_rate_nontied", float("nan"))
        lines += [
            "",
            "residual - seq_only theo từng kháng nguyên (AP):",
            f"  {delta['n_antigens']} kháng nguyên hợp lệ, {delta['ties']} ca hoà, "
            f"{nz} ca không hoà",
            f"  thắng {delta['wins']}, thua {delta['losses']}",
            f"  Wilcoxon BỎ ca hoà, nên p dưới đây nói về {nz} ca không hoà:",
            f"    tỉ lệ thắng trên phần không hoà {100 * wr:.1f}%, "
            f"trung bình {delta.get('mean_delta_nontied', float('nan')):+.5f}, "
            f"trung vị {delta.get('median_delta_nontied', float('nan')):+.5f}, "
            f"p = {delta['wilcoxon_p']:.2e}",
            f"  (trên toàn bộ {delta['n_antigens']}: trung bình {delta['mean_delta']:+.5f}, "
            f"trung vị {delta['median_delta']:+.5f})",
        ]
    return "\n".join(lines)
