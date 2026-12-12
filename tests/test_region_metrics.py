"""Nghiệm thu metric mức vùng.

Hai bài quan trọng nhất là hai đầu của thang đo:
  - nhãn thật so với CHÍNH NÓ phải ra IoU 1,0 và precision/recall 1,0;
  - vùng ngẫu nhiên phải ra gần 0.
Nếu một trong hai sai thì mọi con số mức vùng sau đó vô nghĩa.
"""
from __future__ import annotations

import numpy as np
import pytest

from epicover.eval.region_metrics import (
    IOU_THRESHOLDS,
    aggregate_region_metrics,
    iou_matrix,
    match_regions,
    paired_region_test,
    region_average_precision,
    region_detection_metrics,
)

N = 60


def mask(idx):
    m = np.zeros(N, dtype=bool)
    m[idx] = True
    return m


# ------------------------------------------------------------------ nghiệm thu
def test_nhan_that_so_voi_chinh_no_ra_hoan_hao():
    true = [mask(range(0, 10)), mask(range(20, 32))]
    met = region_detection_metrics(true, true, N)
    assert met["mean_iou_matched"] == pytest.approx(1.0)
    for thr in IOU_THRESHOLDS:
        tag = f"{int(round(thr * 100)):02d}"
        assert met[f"precision@{tag}"] == pytest.approx(1.0)
        assert met[f"recall@{tag}"] == pytest.approx(1.0)
        assert met[f"f1@{tag}"] == pytest.approx(1.0)


def test_region_ap_tren_nhan_that_bang_1():
    true = [mask(range(0, 10)), mask(range(20, 32))]
    ap = region_average_precision(
        [{"pred": true, "scores": [1.0, 0.9], "true": true, "n_res": N}],
        iou_threshold=0.25,
    )
    assert ap == pytest.approx(1.0)


def test_vung_ngau_nhien_gan_khong():
    rng = np.random.default_rng(0)
    true = [mask(range(0, 10)), mask(range(20, 32))]
    rows, f1s = [], []
    for _ in range(40):
        pred = [mask(rng.choice(N, size=11, replace=False)) for _ in range(2)]
        met = region_detection_metrics(pred, true, N)
        rows.append(met)
        f1s.append(met["f1@50"])
    assert np.nanmean(f1s) < 0.05, f"vùng ngẫu nhiên không nên ghép được: F1={np.nanmean(f1s)}"
    agg = aggregate_region_metrics(rows, n_boot=100)
    assert agg["f1@50"]["mean"] < 0.05


def test_khong_giao_nhau_thi_khong_ghep():
    true = [mask(range(0, 10))]
    pred = [mask(range(40, 50))]
    ri, ci, ious = match_regions(pred, true, N)
    assert len(ri) == 0, "cặp IoU=0 không được tính là ghép"
    met = region_detection_metrics(pred, true, N)
    assert met["precision@25"] == 0.0 and met["recall@25"] == 0.0


# ------------------------------------------------------------------ IoU, ghép
def test_iou_tinh_dung():
    a = np.array([mask(range(0, 10))])
    b = np.array([mask(range(5, 15))])
    # giao 5, hợp 15
    assert iou_matrix(a, b)[0, 0] == pytest.approx(5 / 15)


def test_hungarian_ghep_mot_mot_toi_uu():
    true = [mask(range(0, 10)), mask(range(20, 30))]
    # đảo thứ tự: ghép tham lam theo thứ tự có thể sai, Hungarian thì không
    pred = [mask(range(20, 30)), mask(range(0, 10))]
    ri, ci, ious = match_regions(pred, true, N)
    assert len(ri) == 2
    assert np.allclose(ious, 1.0)
    assert set(zip(ri.tolist(), ci.tolist())) == {(0, 1), (1, 0)}


def test_nhan_danh_sach_chi_so_va_mat_na():
    true_mask = [mask(range(0, 10))]
    true_idx = [np.arange(0, 10)]
    m1 = region_detection_metrics(true_idx, true_mask, N)
    m2 = region_detection_metrics(true_mask, true_mask, N)
    assert m1["mean_iou_matched"] == pytest.approx(m2["mean_iou_matched"])


# ------------------------------------------------------------------ region AP
def test_region_ap_khong_phat_trung_lap_xep_SAU():
    """Tính chất chuẩn của AP: dương tính giả sau khi đạt recall=1 KHÔNG giảm AP.

    Ghi lại thành test để không ai (kể cả tôi) lại tuyên bố region-AP một mình đủ
    để bắt bộ trích sinh quá nhiều vùng. Phải đọc kèm precision@IoU.
    """
    true = [mask(range(0, 10))]
    one = region_average_precision(
        [{"pred": [mask(range(0, 10))], "scores": [1.0], "true": true, "n_res": N}]
    )
    many = region_average_precision(
        [{
            "pred": [mask(range(0, 10))] + [mask(range(i, i + 10)) for i in range(1, 9)],
            "scores": [1.0] * 9, "true": true, "n_res": N,
        }]
    )
    assert one == pytest.approx(1.0)
    assert many == pytest.approx(1.0)


def test_trung_lap_bi_phat_o_precision():
    """Số lượng vùng dư bị bắt ở precision@IoU, không ở region-AP."""
    true = [mask(range(0, 10))]
    pred_one = [mask(range(0, 10))]
    pred_many = pred_one + [mask(range(i, i + 10)) for i in range(1, 9)]
    m1 = region_detection_metrics(pred_one, true, N)
    m9 = region_detection_metrics(pred_many, true, N)
    assert m1["precision@50"] == pytest.approx(1.0)
    assert m9["precision@50"] == pytest.approx(1 / 9)
    assert m9["n_pred"] == 9


def test_region_ap_phat_trung_lap_xep_TREN():
    """Trùng lặp xếp TRÊN cặp đúng thì AP giảm thật."""
    true = [mask(range(0, 10))]
    ap = region_average_precision([{
        "pred": [mask(range(40, 50)), mask(range(0, 10))],  # rác điểm cao, đúng điểm thấp
        "scores": [1.0, 0.1], "true": true, "n_res": N,
    }])
    assert ap == pytest.approx(0.5)


def test_region_ap_khong_co_du_doan():
    true = [mask(range(0, 10))]
    ap = region_average_precision([{"pred": [], "scores": [], "true": true, "n_res": N}])
    assert ap == pytest.approx(0.0)


# ------------------------------------------- phép kiểm theo cặp, trọng tâm ca hoà
def test_paired_test_bao_ca_hoa_rieng():
    """Ba con số n/hoà/tỉ-lệ-thắng phải nhất quán — đây là lỗi đã gặp thật."""
    a = np.array([0.5, 0.6, 0.7, 0.5, 0.5])
    b = np.array([0.4, 0.5, 0.6, 0.5, 0.5])
    out = paired_region_test(a, b)
    assert out["n_valid"] == 5
    assert out["ties"] == 2
    assert out["n_nontied"] == 3
    assert out["wins"] == 3
    # tỉ lệ thắng tính trên phần KHÔNG hoà, nên 3/3 = 1.0, không phải 3/5
    assert out["win_rate_nontied"] == pytest.approx(1.0)


def test_paired_test_toan_hoa():
    a = np.array([0.5] * 6)
    out = paired_region_test(a, a.copy())
    assert out["ties"] == 6 and out["n_nontied"] == 0
    assert np.isnan(out["win_rate_nontied"])
    assert np.isnan(out["wilcoxon_p"])


def test_paired_test_bo_nan():
    a = np.array([0.5, np.nan, 0.7])
    b = np.array([0.4, 0.5, np.nan])
    out = paired_region_test(a, b)
    assert out["n_total"] == 3 and out["n_valid"] == 1 and out["n_dropped_nan"] == 2


def test_paired_test_do_dai_lech_thi_bao_loi():
    with pytest.raises(ValueError):
        paired_region_test([0.1, 0.2], [0.1])
