#!/usr/bin/env python3
"""Baseline sklearn theo TỪNG RESIDUE, cùng tập residue và cùng 5 fold với geom_only.

Trả lời: trong con số của ô `geom_only`, bao nhiêu phần là thứ đoán được một cách
tầm thường từ RSA và loại residue, và bao nhiêu phần là đóng góp BIÊN của 10 chiều
hình học bề mặt.

    python scripts/baselines_sklearn.py --config configs/geom_only.yaml

Giao thức khớp đúng ô `geom_only`, không phải khớp gần đúng:
  - fold lấy từ `fold_list`, val lấy từ `split_train_val`, cùng seed -> CÙNG fold;
  - chỉ residue có nhãn (`label_mask`), đúng như `loop.predict`;
  - ngưỡng chọn trên VAL bằng `best_threshold`, áp lên TEST, đúng như `run_cell`;
  - metric bằng chính `compute_metrics`.

Hai họ mô hình, vì một mình logistic hồi quy thì baseline yếu giả tạo:
  logreg  - tuyến tính, sàn "đoán tầm thường"
  histgb  - cây tăng cường, sàn "đoán tốt nhất có thể mà KHÔNG cần đồ thị"

Bốn tập đặc trưng, cắt theo bản đồ cột của `channel_features`:
  rsa            2  chiều
  onehot        21  chiều
  rsa+onehot    23  chiều   <- mốc để trừ
  tất cả        33  chiều   <- thêm 10 chiều surface_geometry

Hai phép trừ khác nhau, đừng lẫn:
  (histgb 33) - (histgb 23)   = đóng góp biên của kênh hình học, CÙNG họ mô hình
  (geom_only) - (histgb 33)   = đóng góp của đồ thị và truyền thông điệp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import HistGradientBoostingClassifier                  # noqa: E402
from sklearn.linear_model import LogisticRegression                          # noqa: E402
from sklearn.preprocessing import StandardScaler                             # noqa: E402

from epicover.channels import build_channels                                 # noqa: E402
from epicover.config import load_config                                      # noqa: E402
from epicover.data.dataset import EpitopeDataset                             # noqa: E402
from epicover.data.robep_io import load_robep_index                          # noqa: E402
from epicover.eval.metrics import (                                          # noqa: E402
    aggregate_folds,
    best_threshold,
    bootstrap_ci,
    compute_metrics,
    per_antigen_metrics,
)
from epicover.train.runner import fold_list, split_train_val                 # noqa: E402
from epicover.utils.logging import setup_logging                             # noqa: E402
from epicover.utils.seed import set_seed                                     # noqa: E402

FEATURE_SETS = {
    "rsa": ["rsa"],
    "onehot": ["residue_onehot"],
    "rsa+onehot": ["residue_onehot", "rsa"],
    "all33": ["residue_onehot", "rsa", "surface_geometry"],
}


def column_spec(cfg) -> dict:
    """Bản đồ {tên kênh: (cột đầu, cột cuối)} theo đúng thứ tự channels.enabled."""
    spec, cursor = {}, 0
    for channel in build_channels(cfg["channels"]["enabled"], cfg["channels"].get("options", {})):
        spec[channel.name] = (cursor, cursor + channel.dim)
        cursor += channel.dim
    return spec


def columns_for(names, spec) -> np.ndarray:
    idx = []
    for name in names:
        lo, hi = spec[name]
        idx.extend(range(lo, hi))
    return np.asarray(sorted(idx), dtype=int)


def extract_all(names, index, cfg) -> dict:
    """Gom đặc trưng MỘT LẦN cho mọi kháng nguyên, giữ theo tên.

    Gom một lần rồi lát theo fold, chứ không gom lại ở từng fold: cùng một
    kháng nguyên xuất hiện ở 4/5 fold, gom lại là làm đúng việc đó 5 lần.
    """
    dataset = EpitopeDataset(names, index, cfg, need_embedding=False)
    store: dict = {}
    for i in range(len(dataset)):
        sample = dataset[i]
        mask = sample.label_mask.numpy().astype(bool)
        if not mask.any():
            continue
        store[sample.name] = (sample.node_feat.numpy()[mask], sample.y.numpy()[mask])
        if (i + 1) % 100 == 0:
            print(f"  gom {i + 1}/{len(dataset)}", flush=True)
    if not store:
        raise RuntimeError("không gom được residue nào có nhãn")
    return store


def slice_names(names, store) -> tuple:
    """Lát (X, y, nhóm) cho một danh sách kháng nguyên từ kho đã gom."""
    xs, ys, groups = [], [], []
    for name in names:
        if name not in store:
            continue
        x, y = store[name]
        xs.append(x)
        ys.append(y)
        groups.extend([name] * len(y))
    if not xs:
        raise RuntimeError("danh sách không có kháng nguyên nào trong kho")
    return np.concatenate(xs), np.concatenate(ys), np.asarray(groups)


def fit_predict(kind, X_tr, y_tr, X_va, X_te, seed):
    """Huấn luyện một baseline, trả xác suất trên val và test."""
    if kind == "logreg":
        scaler = StandardScaler().fit(X_tr)
        model = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        )
        model.fit(scaler.transform(X_tr), y_tr)
        return (
            model.predict_proba(scaler.transform(X_va))[:, 1],
            model.predict_proba(scaler.transform(X_te))[:, 1],
        )
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    )
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/geom_only.yaml")
    parser.add_argument("--models", nargs="*", default=["logreg", "histgb"])
    parser.add_argument("--out-dir", default="runs/baselines_sklearn")
    args = parser.parse_args()

    cfg = load_config(args.config, [])
    setup_logging()
    set_seed(int(cfg["seed"]))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = load_robep_index(cfg["data"]["robep_dir"])
    folds = fold_list(cfg, index)
    spec = column_spec(cfg)
    print("bản đồ cột:", {k: list(v) for k, v in spec.items()}, flush=True)

    pool = sorted({n for _, tr, te in folds for n in list(tr) + list(te)})
    print(f"gom đặc trưng một lần cho {len(pool)} kháng nguyên...", flush=True)
    store = extract_all(pool, index, cfg)
    print(f"gom xong: {len(store)} kháng nguyên có nhãn", flush=True)

    # (model, feature_set) -> danh sách metric từng fold; và y/p gộp để bootstrap
    per_fold: dict = {}
    pooled: dict = {}

    for fold_name, train_names, test_names in folds:
        train_sub, val_sub = split_train_val(
            train_names, index, float(cfg["train"]["val_frac"]), int(cfg["seed"])
        )
        X_tr, y_tr, _ = slice_names(train_sub, store)
        X_va, y_va, _ = slice_names(val_sub, store)
        X_te, y_te, g_te = slice_names(test_names, store)
        print(
            f"{fold_name}: train {X_tr.shape} val {X_va.shape} test {X_te.shape} "
            f"tỉ lệ dương test {y_te.mean():.4f}",
            flush=True,
        )

        for kind in args.models:
            for fs_name, fs_channels in FEATURE_SETS.items():
                cols = columns_for(fs_channels, spec)
                p_va, p_te = fit_predict(
                    kind, X_tr[:, cols], y_tr, X_va[:, cols], X_te[:, cols], int(cfg["seed"])
                )
                thr = best_threshold(y_va, p_va, objective="mcc")
                metrics = compute_metrics(y_te, p_te, thr)
                key = f"{kind}/{fs_name}"
                per_fold.setdefault(key, []).append({**metrics, "fold": fold_name})
                acc = pooled.setdefault(key, {"y": [], "p": [], "g": [], "thr": []})
                acc["y"].append(y_te)
                acc["p"].append(p_te)
                acc["g"].append(g_te)
                acc["thr"].append(thr)
                print(
                    f"  {key:22} AP {metrics['ap']:.4f}  MCC {metrics['mcc']:.4f}  "
                    f"AUROC {metrics['auroc']:.4f}  thr {thr:.3f}",
                    flush=True,
                )

    # ---------------------------------------------------------------- tổng hợp
    summary: dict = {"per_fold": per_fold, "across_folds": {}, "pooled": {}}
    for key, rows in per_fold.items():
        summary["across_folds"][key] = aggregate_folds(rows)

    for key, store in pooled.items():
        y = np.concatenate(store["y"])
        p = np.concatenate(store["p"])
        g = np.concatenate(store["g"])
        thr = float(np.mean(store["thr"]))
        metrics = compute_metrics(y, p, thr)
        ci = bootstrap_ci(
            y, p, g, threshold=thr,
            n_boot=int(cfg["eval"]["bootstrap"]), ci=float(cfg["eval"]["ci"]),
            unit=cfg["eval"]["bootstrap_unit"], seed=int(cfg["seed"]),
        )
        summary["pooled"][key] = {
            "metrics": metrics,
            "ci": {k: list(v) for k, v in ci.items()},
            "positive_rate": float(y.mean()),
            "n_residues": int(len(y)),
            "n_antigens": int(len(np.unique(g))),
        }

    # ------------------------------------------------- phép trừ theo kháng nguyên
    deltas: dict = {}
    for kind in args.models:
        base_key, full_key = f"{kind}/rsa+onehot", f"{kind}/all33"
        if base_key not in pooled or full_key not in pooled:
            continue
        yb = np.concatenate(pooled[base_key]["y"])
        gb = np.concatenate(pooled[base_key]["g"])
        pb = np.concatenate(pooled[base_key]["p"])
        pf = np.concatenate(pooled[full_key]["p"])
        thr_b = float(np.mean(pooled[base_key]["thr"]))
        thr_f = float(np.mean(pooled[full_key]["thr"]))
        ab = per_antigen_metrics(yb, pb, gb, thr_b)
        af = per_antigen_metrics(yb, pf, gb, thr_f)
        diffs = [
            af[n]["ap"] - ab[n]["ap"]
            for n in ab
            if not (np.isnan(ab[n]["ap"]) or np.isnan(af[n]["ap"]))
        ]
        arr = np.asarray(diffs)
        entry = {
            "n_antigens": int(len(arr)),
            "mean": float(arr.mean()) if len(arr) else float("nan"),
            "median": float(np.median(arr)) if len(arr) else float("nan"),
            "wins": int((arr > 0).sum()),
        }
        try:
            from scipy.stats import wilcoxon

            if len(arr) > 10 and np.any(arr != 0):
                entry["wilcoxon_p"] = float(wilcoxon(arr).pvalue)
        except Exception:  # pragma: no cover
            pass
        deltas[f"{kind}: all33 - rsa+onehot"] = entry
    summary["paired_deltas_ap"] = deltas

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ------------------------------------------------------------------- in bảng
    lines = ["", "| baseline | AP | AUROC | MCC | F1 |", "|---|---|---|---|---|"]
    for key in per_fold:
        agg = summary["across_folds"][key]
        lines.append(
            f"| {key} | {agg['ap']['mean']:.4f} ± {agg['ap']['std']:.4f} "
            f"| {agg['auroc']['mean']:.4f} ± {agg['auroc']['std']:.4f} "
            f"| {agg['mcc']['mean']:.4f} ± {agg['mcc']['std']:.4f} "
            f"| {agg['f1']['mean']:.4f} ± {agg['f1']['std']:.4f} |"
        )
    lines += ["", "Gộp toàn bộ residue, bootstrap theo kháng nguyên:", "", "| baseline | AP [CI] | tỉ lệ dương |", "|---|---|---|"]
    for key, row in summary["pooled"].items():
        lo, hi = row["ci"]["ap"]
        lines.append(f"| {key} | {row['metrics']['ap']:.4f} [{lo:.4f}, {hi:.4f}] | {row['positive_rate']:.4f} |")
    if deltas:
        lines += ["", "Đóng góp biên của 10 chiều surface_geometry (AP, theo từng kháng nguyên):", ""]
        for key, d in deltas.items():
            extra = f", Wilcoxon p = {d['wilcoxon_p']:.3e}" if "wilcoxon_p" in d else ""
            lines.append(
                f"  {key}: trung bình {d['mean']:+.4f}, trung vị {d['median']:+.4f}, "
                f"thắng {d['wins']}/{d['n_antigens']}{extra}"
            )
    table = "\n".join(lines)
    (out_dir / "table.md").write_text(table + "\n")
    print(table)
    print(f"\nkết quả: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
