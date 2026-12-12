"""Khoảng cách địa tuyến phải phân biệt được đường men bề mặt với đường chim bay.

Bài quan trọng nhất là `test_khe_sau_tren_khang_nguyen_that`: hai bờ đối diện của
một khe có khoảng cách Euclid nhỏ nhưng địa tuyến lớn. Nó chạy trên dữ liệu THẬT
(`2zch_P`), không phải hình tổng hợp, vì hình tổng hợp dễ được dựng sao cho vừa
khít giả thuyết. Bài đó tự bỏ qua nếu máy không có dữ liệu, nên suite vẫn chạy
được ở nơi chỉ có mã nguồn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from epicover.data.geodesic import (
    geodesic_diameter,
    geodesic_distances,
    geodesic_from_sources,
    grow_region_geodesic,
    surface_graph,
)

DATA = Path(__file__).resolve().parent.parent / "data"
HAS_DATA = (DATA / "robep").exists() and (DATA / "pdb").exists()


# ------------------------------------------------------------- tính chất cơ bản
def test_duong_thang_thi_dia_tuyen_bang_euclid():
    """Trên một chuỗi thẳng, đi men theo đồ thị = đi thẳng."""
    coords = np.stack([np.arange(10) * 4.0, np.zeros(10), np.zeros(10)], axis=1)
    d = geodesic_distances(coords, cutoff=8.0)
    assert d[0, 9] == pytest.approx(36.0, rel=1e-6)
    assert d[0, 9] == pytest.approx(np.linalg.norm(coords[0] - coords[9]), rel=1e-6)


def test_dia_tuyen_luon_lon_hon_hoac_bang_euclid():
    rng = np.random.default_rng(0)
    coords = rng.normal(scale=12.0, size=(60, 3))
    d = geodesic_distances(coords, cutoff=10.0)
    e = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    ok = np.isfinite(d)
    assert (d[ok] >= e[ok] - 1e-6).all(), "địa tuyến không bao giờ được ngắn hơn Euclid"


def test_vong_tron_phai_di_men_vanh():
    """Hai điểm đối tâm trên một vòng tròn: địa tuyến ~ nửa chu vi, Euclid = đường kính."""
    n, r = 40, 30.0
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    coords = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)], axis=1)
    d = geodesic_distances(coords, cutoff=8.0)
    euclid = 2 * r
    geo = d[0, n // 2]
    assert geo > 1.4 * euclid, f"địa tuyến {geo:.1f} phải lớn hơn hẳn Euclid {euclid:.1f}"
    assert geo == pytest.approx(np.pi * r, rel=0.1)


def test_khong_toi_duoc_thi_inf():
    coords = np.array([[0.0, 0, 0], [4.0, 0, 0], [500.0, 0, 0]])
    d = geodesic_distances(coords, cutoff=8.0)
    assert np.isinf(d[0, 2])


def test_cutoff_trung_component_distance():
    """Đồ thị bề mặt phải dùng cùng ngưỡng với labels.component_distance = 8.0,
    để tính liên thông của nhãn và của vùng là cùng một khái niệm."""
    from epicover.config import DEFAULTS
    from epicover.data.geodesic import DEFAULT_CUTOFF

    assert DEFAULT_CUTOFF == DEFAULTS["labels"]["component_distance"]


# ------------------------------------------------------------------- mọc vùng
def test_moc_vung_lien_thong_va_ton_trong_gioi_han():
    rng = np.random.default_rng(1)
    coords = rng.normal(scale=10.0, size=(80, 3))
    graph = surface_graph(coords, cutoff=10.0)
    mask, total = grow_region_geodesic(graph, seed=0, max_count=12)
    assert mask.sum() <= 12 and mask[0]
    idx = np.flatnonzero(mask)
    sub = surface_graph(coords[idx], cutoff=10.0)
    n_comp, _ = connected_components(sub, directed=False)
    assert n_comp == 1, "vùng mọc theo địa tuyến phải liên thông"


def test_moc_vung_theo_tong_sasa():
    coords = np.stack([np.arange(20) * 4.0, np.zeros(20), np.zeros(20)], axis=1)
    graph = surface_graph(coords, cutoff=8.0)
    weight = np.full(20, 100.0)  # 100 A^2 mỗi residue
    mask, total = grow_region_geodesic(graph, seed=0, weight=weight, max_total=850.0)
    assert total <= 850.0
    assert mask.sum() == 8, f"8 x 100 = 800 <= 850 < 900, nhận {mask.sum()}"


def test_duong_kinh_dia_tuyen_do_tren_do_thi_con():
    """Đường kính của một dấu chân là khoảng cách đi TRONG dấu chân đó."""
    n, r = 40, 30.0
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    coords = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)], axis=1)
    member = np.zeros(n, dtype=bool)
    member[:6] = True  # một cung liền
    dia = geodesic_diameter(coords, member, cutoff=8.0)
    assert np.isfinite(dia) and dia > 0
    # hai cung rời nhau -> không liên thông -> inf
    split = np.zeros(n, dtype=bool)
    split[:3] = True
    split[20:23] = True
    assert np.isinf(geodesic_diameter(coords, split, cutoff=8.0))


# --------------------------------------------------- bài trên kháng nguyên THẬT
@pytest.mark.skipif(not HAS_DATA, reason="cần data/robep và data/pdb")
def test_khe_sau_tren_khang_nguyen_that():
    """`2zch_P`: residue 98 và 52 cách nhau 8,74 A Euclid nhưng ~198 A địa tuyến.

    Cặp này tìm bằng cách quét tỉ lệ địa-tuyến/Euclid trên 120 kháng nguyên đầu;
    nó là hai bờ đối diện của một khe. Đây đúng là trường hợp mà quả cầu Euclid
    bán kính 18-19 A kiểu RoBep sẽ gộp sai hai mảng bề mặt không liên quan.
    """
    from epicover.config import load_config
    from epicover.data.dataset import EpitopeDataset
    from epicover.data.robep_io import load_robep_index

    cfg = load_config(str(Path(__file__).resolve().parent.parent / "configs/base.yaml"), [])
    index = load_robep_index(cfg["data"]["robep_dir"])
    if "2zch_P" not in index.records:
        pytest.skip("không có 2zch_P trong chỉ mục")

    ds = EpitopeDataset(["2zch_P"], index, cfg, need_embedding=False)
    coords = ds[0].coords.numpy()
    i, j = 98, 52
    assert len(coords) > max(i, j)

    euclid = float(np.linalg.norm(coords[i] - coords[j]))
    d = geodesic_from_sources(surface_graph(coords, cutoff=8.0), i)
    geo = float(d[j])

    assert euclid < 10.0, f"cặp này phải GẦN theo Euclid, nhận {euclid:.2f}"
    assert np.isfinite(geo), "phải tới được trên đồ thị bề mặt"
    assert geo > 5.0 * euclid, (
        f"địa tuyến {geo:.1f} A phải lớn hơn hẳn Euclid {euclid:.1f} A "
        "— nếu không thì đồ thị bề mặt đang cắt thẳng qua khe"
    )


@pytest.mark.skipif(not HAS_DATA, reason="cần data/robep và data/pdb")
def test_qua_cau_euclid_gop_sai_mang_be_mat():
    """Cho thấy TRỰC TIẾP vì sao cần địa tuyến: một quả cầu Euclid 19 A quanh
    residue 98 của `2zch_P` chứa residue mà đường đi trên bề mặt phải rất dài."""
    from epicover.config import load_config
    from epicover.data.dataset import EpitopeDataset
    from epicover.data.robep_io import load_robep_index

    cfg = load_config(str(Path(__file__).resolve().parent.parent / "configs/base.yaml"), [])
    index = load_robep_index(cfg["data"]["robep_dir"])
    if "2zch_P" not in index.records:
        pytest.skip("không có 2zch_P trong chỉ mục")
    coords = EpitopeDataset(["2zch_P"], index, cfg, need_embedding=False)[0].coords.numpy()

    seed = 98
    euclid = np.linalg.norm(coords - coords[seed], axis=1)
    in_ball = euclid <= 19.0
    geo = geodesic_from_sources(surface_graph(coords, cutoff=8.0), seed)
    far_on_surface = in_ball & (geo > 40.0)
    assert far_on_surface.sum() > 0, (
        "quả cầu Euclid 19 A phải chứa ít nhất một residue cách xa trên bề mặt; "
        "nếu không, kháng nguyên này không còn là ví dụ tốt và phải chọn lại"
    )
