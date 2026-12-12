"""Nghiệm thu `per_antigen_precision_at_k`.

Điểm cốt lõi: **mỗi kháng nguyên một phiếu**. Nếu nó bị kháng nguyên dài lấn thì nó
lại thành một chỉ số gộp nữa, tức không giải quyết được đúng vấn đề nó sinh ra để đo.
"""
from __future__ import annotations

import numpy as np

from epicover.eval.metrics import per_antigen_precision_at_k


def test_k_mac_dinh_la_so_duong_that_cua_tung_khang_nguyen():
    # KN A: 2 dương, xếp đúng lên đầu -> precision@2 = 1
    # KN B: 1 dương, xếp cuối         -> precision@1 = 0
    g = np.array(["A", "A", "A", "A", "B", "B", "B"])
    y = np.array([1, 1, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.9, 0.8, 0.1])
    r = per_antigen_precision_at_k(y, p, g)
    assert r["n_antigens"] == 2
    assert r["mean"] == 0.5 and r["median"] == 0.5
    assert r["n_missed"] == 1


def test_moi_khang_nguyen_MOT_PHIEU_khong_bi_KN_dai_lan():
    """KN dài xếp sai không được dìm KN ngắn xếp đúng quá mức."""
    # A: 1 dương / 3 residue, đúng.  B: 1 dương / 200 residue, sai bét.
    gA, yA, pA = ["A"] * 3, [1, 0, 0], [0.9, 0.1, 0.1]
    gB = ["B"] * 200
    yB = [1] + [0] * 199
    pB = [0.0] + list(np.linspace(1.0, 0.5, 199))
    r = per_antigen_precision_at_k(
        np.array(yA + yB), np.array(pA + pB), np.array(gA + gB)
    )
    assert r["mean"] == 0.5, r      # (1 + 0) / 2, không phải trung bình theo residue
    assert r["n_antigens"] == 2 and r["n_missed"] == 1


def test_k_tuong_minh():
    g = np.array(["A"] * 10)
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.05])
    # top-2 la hai duong dau -> 1.0 ; top-4 la (1,1,0,0) -> 0.5
    assert per_antigen_precision_at_k(y, p, g, k=2)["mean"] == 1.0
    assert per_antigen_precision_at_k(y, p, g, k=4)["mean"] == 0.5
    # k lon hon so residue thi cat lai
    assert per_antigen_precision_at_k(y, p, g, k=99)["mean"] == 0.3


def test_bo_qua_khang_nguyen_chi_co_mot_lop():
    g = np.array(["A", "A", "B", "B", "C", "C"])
    y = np.array([1, 0, 1, 1, 0, 0])      # B toàn dương, C toàn âm -> bỏ cả hai
    p = np.array([0.9, 0.1, 0.5, 0.5, 0.5, 0.5])
    r = per_antigen_precision_at_k(y, p, g)
    assert r["n_antigens"] == 1 and r["mean"] == 1.0


def test_rong_thi_tra_nan_khong_no():
    r = per_antigen_precision_at_k(np.array([1, 1]), np.array([0.5, 0.5]), np.array(["A", "A"]))
    assert np.isnan(r["median"]) and r["n_antigens"] == 0


def test_trung_vi_khac_trung_binh_khi_lech():
    # ba KN: 0, 0, 1 -> trung vị 0, trung bình 1/3. Phân biệt được hai thống kê.
    g = np.array(["A", "A", "B", "B", "C", "C"])
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.1, 0.9, 0.1, 0.9, 0.9, 0.1])
    r = per_antigen_precision_at_k(y, p, g)
    assert r["median"] == 0.0
    assert abs(r["mean"] - 1.0 / 3.0) < 1e-9
    assert r["n_missed"] == 2
