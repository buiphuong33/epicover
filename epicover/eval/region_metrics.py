"""Thước đo ở MỨC VÙNG, không phải mức residue.

Vì sao cần: AP mức residue không đo được thứ ta muốn. Một mô hình gán điểm cao cho
đúng các residue epitope nhưng rải chúng thành mười mảnh vụn khắp bề mặt sẽ có AP
tốt, trong khi nó không chỉ ra được **một dấu chân kháng thể** nào. Ngược lại, một
mô hình khoanh đúng một vùng nhưng lệch vài residue ở biên sẽ bị AP trừng phạt nặng
hơn mức đáng.

Nên vùng cần thước đo kiểu **phát hiện vật thể**: ghép vùng dự đoán với epitope thật,
rồi tính precision/recall theo số vùng ghép được, cộng một AP có xếp hạng.

Ghép bằng Hungarian trên chi phí `1 − IoU` (`scipy.optimize.linear_sum_assignment`),
tức ghép một-một tối ưu toàn cục. Không dùng ghép tham lam vì nó phụ thuộc thứ tự.

Giao thức thống kê giữ nguyên như phần mức residue: bootstrap theo **kháng nguyên**,
và khi so hai phương pháp thì dùng phép kiểm **theo cặp từng kháng nguyên**, có báo
`n` hợp lệ, số ca hoà, và tỉ lệ thắng trên phần KHÔNG hoà.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = [
    "iou_matrix",
    "match_regions",
    "region_detection_metrics",
    "region_average_precision",
    "aggregate_region_metrics",
    "paired_region_test",
    "IOU_THRESHOLDS",
]

IOU_THRESHOLDS = (0.25, 0.50)


def _as_bool_matrix(regions: Sequence[np.ndarray], n_res: int) -> np.ndarray:
    """Danh sách vùng -> [K, n_res] bool. Nhận cả mặt nạ bool và danh sách chỉ số."""
    out = np.zeros((len(regions), n_res), dtype=bool)
    for k, r in enumerate(regions):
        r = np.asarray(r)
        if r.dtype == bool:
            if len(r) != n_res:
                raise ValueError(f"vùng {k}: mặt nạ dài {len(r)}, cần {n_res}")
            out[k] = r
        else:
            out[k, r.astype(int)] = True
    return out


def iou_matrix(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """[K_pred, K_true] IoU giữa mọi cặp vùng. Vào là hai ma trận bool [K, n]."""
    if len(pred) == 0 or len(true) == 0:
        return np.zeros((len(pred), len(true)))
    p = pred.astype(np.float64)
    t = true.astype(np.float64)
    inter = p @ t.T
    union = p.sum(1)[:, None] + t.sum(1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_regions(
    pred_regions: Sequence[np.ndarray],
    true_regions: Sequence[np.ndarray],
    n_res: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ghép một-một tối ưu bằng Hungarian trên chi phí `1 − IoU`.

    Returns:
        (chỉ số vùng dự đoán, chỉ số epitope thật, IoU của từng cặp đã ghép).
        Cặp có IoU = 0 bị loại khỏi kết quả: Hungarian buộc phải ghép đủ số cặp
        nên nó sẽ ghép cả những cặp không giao nhau, mà đó không phải "ghép".
    """
    p = _as_bool_matrix(pred_regions, n_res)
    t = _as_bool_matrix(true_regions, n_res)
    iou = iou_matrix(p, t)
    if iou.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ri, ci = linear_sum_assignment(1.0 - iou)
    keep = iou[ri, ci] > 0.0
    return ri[keep], ci[keep], iou[ri, ci][keep]


def region_detection_metrics(
    pred_regions: Sequence[np.ndarray],
    true_regions: Sequence[np.ndarray],
    n_res: int,
    thresholds: Sequence[float] = IOU_THRESHOLDS,
) -> Dict[str, float]:
    """precision/recall/F1 mức vùng ở từng ngưỡng IoU, cộng IoU trung bình đã ghép."""
    n_pred, n_true = len(pred_regions), len(true_regions)
    _, _, ious = match_regions(pred_regions, true_regions, n_res)
    out: Dict[str, float] = {
        "n_pred": float(n_pred),
        "n_true": float(n_true),
        "mean_iou_matched": float(ious.mean()) if len(ious) else float("nan"),
        "max_iou": float(ious.max()) if len(ious) else 0.0,
    }
    for thr in thresholds:
        tp = int((ious >= thr).sum())
        prec = tp / n_pred if n_pred else float("nan")
        rec = tp / n_true if n_true else float("nan")
        if np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0:
            f1 = 0.0 if not (np.isnan(prec) or np.isnan(rec)) else float("nan")
        else:
            f1 = 2 * prec * rec / (prec + rec)
        tag = f"{int(round(thr * 100)):02d}"
        out[f"tp@{tag}"] = float(tp)
        out[f"precision@{tag}"] = float(prec)
        out[f"recall@{tag}"] = float(rec)
        out[f"f1@{tag}"] = float(f1)
    return out


def region_average_precision(
    per_antigen: Sequence[Dict[str, object]],
    iou_threshold: float = 0.25,
) -> float:
    """AP kiểu phát hiện vật thể, gộp mọi kháng nguyên.

    Mỗi phần tử của `per_antigen` cần có:
      `pred`   danh sách vùng dự đoán, ĐÃ xếp theo điểm giảm dần hoặc kèm `scores`
      `scores` [K_pred] điểm tin cậy (tuỳ chọn; thiếu thì dùng thứ tự đã cho)
      `true`   danh sách epitope thật
      `n_res`  số residue bề mặt

    Mỗi epitope thật được ghép **nhiều nhất một lần**, cho vùng điểm cao nhất đạt
    ngưỡng IoU — giống giao thức COCO. Vùng trùng với một epitope đã bị ghép tính là
    dương tính giả.

    ĐỌC KỸ giới hạn của AP ở đây: AP là tổng `ΔRecall × Precision`, nên dương tính
    giả xuất hiện **sau** khi đã đạt recall = 1 **không** làm giảm AP. Vì vậy
    `region_average_precision` chỉ trừng phạt vùng trùng lặp khi chúng xếp **trên**
    cặp đúng. Muốn đo số lượng vùng dư thì phải đọc `precision@IoU` trong
    `region_detection_metrics` (= tp/n_pred), cộng `n_pred` — đó mới là chỗ bộ trích
    sinh ~29 quả cầu cho mỗi residue bị phạt. Luôn báo hai metric cùng nhau.
    """
    rows: List[Tuple[float, int]] = []
    n_true_total = 0
    for item in per_antigen:
        preds = list(item["pred"])  # type: ignore[arg-type]
        trues = list(item["true"])  # type: ignore[arg-type]
        n_res = int(item["n_res"])  # type: ignore[arg-type]
        n_true_total += len(trues)
        if not preds:
            continue
        scores = item.get("scores")  # type: ignore[union-attr]
        if scores is None:
            order = np.arange(len(preds))
            sc = -np.arange(len(preds), dtype=float)
        else:
            sc = np.asarray(scores, dtype=float)
            order = np.argsort(-sc, kind="stable")
        if not trues:
            rows.extend((float(sc[k]), 0) for k in order)
            continue
        p = _as_bool_matrix([preds[k] for k in order], n_res)
        t = _as_bool_matrix(trues, n_res)
        iou = iou_matrix(p, t)
        taken = np.zeros(len(trues), dtype=bool)
        for rank, k in enumerate(order):
            row = iou[rank].copy()
            row[taken] = -1.0
            best = int(np.argmax(row)) if len(row) else -1
            if best >= 0 and row[best] >= iou_threshold:
                taken[best] = True
                rows.append((float(sc[k]), 1))
            else:
                rows.append((float(sc[k]), 0))

    if n_true_total == 0:
        return float("nan")  # không có gì để tìm, AP không định nghĩa
    if not rows:
        return 0.0  # có epitope thật mà không dự đoán vùng nào -> recall 0
    rows.sort(key=lambda r: -r[0])
    hit = np.array([h for _, h in rows], dtype=float)
    tp = np.cumsum(hit)
    precision = tp / np.arange(1, len(hit) + 1)
    recall = tp / n_true_total
    # AP = tổng (ΔRecall × Precision), đúng như sklearn average_precision_score
    dr = np.diff(np.concatenate([[0.0], recall]))
    return float((dr * precision).sum())


def aggregate_region_metrics(
    per_antigen: Sequence[Dict[str, float]],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Gộp metric từng kháng nguyên: mean ± std, cộng CI bootstrap theo KHÁNG NGUYÊN.

    Lấy lại mẫu theo kháng nguyên, không theo vùng: hai vùng của cùng một kháng
    nguyên không độc lập.
    """
    if not per_antigen:
        return {}
    keys = sorted({k for row in per_antigen for k in row})
    rng = np.random.default_rng(seed)
    n = len(per_antigen)
    out: Dict[str, Dict[str, float]] = {}
    idx_boot = [rng.integers(0, n, size=n) for _ in range(int(n_boot))]
    alpha = (1.0 - ci) / 2.0
    for key in keys:
        vals = np.array([row.get(key, np.nan) for row in per_antigen], dtype=float)
        ok = vals[~np.isnan(vals)]
        if ok.size == 0:
            out[key] = {"mean": float("nan"), "std": float("nan"), "n": 0,
                        "ci_low": float("nan"), "ci_high": float("nan")}
            continue
        boots = []
        for idx in idx_boot:
            s = vals[idx]
            s = s[~np.isnan(s)]
            if s.size:
                boots.append(s.mean())
        out[key] = {
            "mean": float(ok.mean()),
            "std": float(ok.std(ddof=1)) if ok.size > 1 else 0.0,
            "n": int(ok.size),
            "ci_low": float(np.quantile(boots, alpha)) if len(boots) >= 10 else float("nan"),
            "ci_high": float(np.quantile(boots, 1 - alpha)) if len(boots) >= 10 else float("nan"),
        }
    return out


def paired_region_test(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """So hai phương pháp THEO CẶP từng kháng nguyên trên một metric mức vùng.

    Báo `n` hợp lệ, số ca hoà, và tỉ lệ thắng tính trên phần KHÔNG hoà — ba con số
    này phải đi cùng nhau, vì Wilcoxon bỏ ca hoà nên `p` của nó nói về tập con
    không hoà, không phải về toàn bộ `n`.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"hai dãy phải cùng độ dài, nhận {len(a)} và {len(b)}")
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    tie = np.abs(d) <= eps
    nz = d[~tie]
    out: Dict[str, float] = {
        "n_total": float(len(a)),
        "n_valid": float(len(d)),
        "n_dropped_nan": float(int((~ok).sum())),
        "ties": float(int(tie.sum())),
        "n_nontied": float(len(nz)),
        "wins": float(int((d > eps).sum())),
        "losses": float(int((d < -eps).sum())),
        "mean_all": float(d.mean()) if len(d) else float("nan"),
        "median_all": float(np.median(d)) if len(d) else float("nan"),
    }
    if len(nz) == 0:
        out.update(win_rate_nontied=float("nan"), mean_nontied=float("nan"),
                   median_nontied=float("nan"), wilcoxon_p=float("nan"),
                   ci_low=float("nan"), ci_high=float("nan"))
        return out
    out["win_rate_nontied"] = float((nz > 0).mean())
    out["mean_nontied"] = float(nz.mean())
    out["median_nontied"] = float(np.median(nz))
    try:
        from scipy.stats import wilcoxon

        out["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) > 5 else float("nan")
    except Exception:  # pragma: no cover
        out["wilcoxon_p"] = float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(nz, len(nz), replace=True).mean() for _ in range(int(n_boot))])
    out["ci_low"] = float(np.quantile(boots, 0.025))
    out["ci_high"] = float(np.quantile(boots, 0.975))
    return out
