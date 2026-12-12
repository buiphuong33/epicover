"""Metric và khoảng tin cậy bootstrap.

Bootstrap lấy lại mẫu theo KHÁNG NGUYÊN, không theo residue: các residue trong
cùng một kháng nguyên không độc lập, lấy mẫu theo residue sẽ cho khoảng tin cậy
hẹp một cách giả tạo.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)

METRIC_NAMES = ("ap", "auprc", "mcc", "f1", "auroc", "precision", "recall")


def best_threshold(y: np.ndarray, p: np.ndarray, objective: str = "mcc") -> float:
    """Ngưỡng tốt nhất trên tập đưa vào (phải là tập VAL, không phải test)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    candidates = np.unique(np.quantile(p, np.linspace(0.01, 0.999, 200)))
    best, best_score = 0.5, -np.inf
    for thr in candidates:
        pred = (p >= thr).astype(int)
        if objective == "mcc":
            score = matthews_corrcoef(y, pred) if pred.sum() else -1.0
        else:
            tp = float((pred & (y == 1)).sum())
            score = 2 * tp / (pred.sum() + y.sum()) if (pred.sum() + y.sum()) else 0.0
        if score > best_score:
            best, best_score = float(thr), float(score)
    return best


def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    out = {name: float("nan") for name in METRIC_NAMES}
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return out

    out["ap"] = float(average_precision_score(y, p))
    precision, recall, _ = precision_recall_curve(y, p)
    order = np.argsort(recall)
    out["auprc"] = float(auc(recall[order], precision[order]))
    out["auroc"] = float(roc_auc_score(y, p))

    pred = (p >= threshold).astype(int)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    out["precision"] = tp / (tp + fp) if tp + fp else 0.0
    out["recall"] = tp / (tp + fn) if tp + fn else 0.0
    out["f1"] = (
        2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"])
        if out["precision"] + out["recall"] > 0
        else 0.0
    )
    out["mcc"] = float(matthews_corrcoef(y, pred)) if pred.sum() else 0.0
    return out


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    groups: Sequence[str],
    threshold: float = 0.5,
    n_boot: int = 1000,
    ci: float = 0.95,
    unit: str = "antigen",
    seed: int = 0,
) -> Dict[str, Tuple[float, float]]:
    """Khoảng tin cậy percentile; `unit='antigen'` lấy lại mẫu theo nhóm."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    groups_arr = np.asarray(groups)
    rng = np.random.default_rng(seed)

    if unit == "antigen":
        unique = np.unique(groups_arr)
        index_by_group = {g: np.flatnonzero(groups_arr == g) for g in unique}
    samples: Dict[str, List[float]] = {name: [] for name in METRIC_NAMES}
    for _ in range(int(n_boot)):
        if unit == "antigen":
            picked = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([index_by_group[g] for g in picked])
        else:
            idx = rng.integers(0, len(y), size=len(y))
        metrics = compute_metrics(y[idx], p[idx], threshold)
        for name, value in metrics.items():
            if not np.isnan(value):
                samples[name].append(value)

    alpha = (1.0 - ci) / 2.0
    out: Dict[str, Tuple[float, float]] = {}
    for name, values in samples.items():
        if len(values) < 10:
            out[name] = (float("nan"), float("nan"))
        else:
            arr = np.asarray(values)
            out[name] = (float(np.quantile(arr, alpha)), float(np.quantile(arr, 1 - alpha)))
    return out


def aggregate_folds(fold_metrics: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Trung bình và độ lệch chuẩn (mẫu) qua các fold."""
    out: Dict[str, Dict[str, float]] = {}
    for name in METRIC_NAMES:
        values = np.array([m.get(name, np.nan) for m in fold_metrics], dtype=np.float64)
        values = values[~np.isnan(values)]
        if values.size == 0:
            out[name] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        else:
            out[name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
    return out


def per_antigen_metrics(
    y: np.ndarray, p: np.ndarray, groups: Sequence[str], threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    """Metric riêng từng kháng nguyên, để xem phân bố thay vì chỉ một con số gộp."""
    groups_arr = np.asarray(groups)
    out: Dict[str, Dict[str, float]] = {}
    for name in np.unique(groups_arr):
        mask = groups_arr == name
        out[str(name)] = compute_metrics(np.asarray(y)[mask], np.asarray(p)[mask], threshold)
    return out

def per_antigen_precision_at_k(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    k: int = 0,
) -> Dict[str, float]:
    """precision@k TRONG từng kháng nguyên, tổng hợp với trọng số BẰNG NHAU mỗi kháng nguyên.

    Vì sao cần, thay vì AP gộp: 97,84% các cặp (dương, âm) của AUROC gộp là cặp giữa
    HAI kháng nguyên khác nhau (report.md §17.1), nên chỉ số gộp chủ yếu đo việc đoán
    đúng *kháng nguyên nào nhiều epitope*, không đo việc chỉ ra epitope ở ĐÂU. Đo được
    hệ quả ở §19.2: precision@k trung vị từng kháng nguyên = 0,0000 và 25/48 kháng
    nguyên trượt sạch, trong khi AP gộp trông vẫn ổn.

    Args:
        y: [n] nhãn 0/1.
        p: [n] điểm.
        groups: [n] tên kháng nguyên.
        k: số residue lấy ở đầu mỗi kháng nguyên. k = 0 nghĩa là dùng ĐÚNG số residue
            dương thật của chính kháng nguyên đó (khi đó precision = recall).

    Returns:
        dict với `median`, `mean`, `n_antigens`, `n_missed` (số kháng nguyên có
        precision = 0). Kháng nguyên chỉ có một lớp bị bỏ qua, như mọi nơi khác.
    """
    vals = []
    for name in np.unique(groups):
        m = groups == name
        yy, pp = y[m], p[m]
        n_pos = int(yy.sum())
        if n_pos == 0 or n_pos == len(yy):
            continue
        take = n_pos if k <= 0 else min(int(k), len(yy))
        order = np.argsort(-pp)
        vals.append(float(yy[order][:take].mean()))
    if not vals:
        return {"median": float("nan"), "mean": float("nan"), "n_antigens": 0, "n_missed": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "n_antigens": int(len(arr)),
        "n_missed": int((arr == 0.0).sum()),
    }
