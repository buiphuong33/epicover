"""Tách thành phần liên thông của mặt nạ epitope.

Nhãn dạng `components` tính được, nhưng CHƯA có mất mát đi kèm: mất mát huấn
luyện vẫn là nhị phân theo từng residue. Các bài test dưới đây canh phần đã cài
(gán id, ngưỡng khoảng cách, bỏ thành phần nhỏ, dịch id khi ghép batch), không
canh một mục tiêu huấn luyện chưa tồn tại.
"""
from __future__ import annotations

import numpy as np

from epicover.data.components import components_to_masks, connected_epitope_components
from epicover.data.dataset import collate, featurize
from epicover.channels import build_channels


def test_two_far_clusters_are_two_components():
    """Hai mảng cách nhau xa hơn ngưỡng phải ra hai thành phần."""
    left = np.array([[0.0, 0.0, z] for z in range(6)])
    right = left + np.array([100.0, 0.0, 0.0])
    coords = np.vstack([left, right])
    label = np.ones(len(coords), dtype=bool)

    comp = connected_epitope_components(coords, label, distance=8.0, min_size=3)
    assert set(np.unique(comp)) == {0, 1}
    assert sorted(np.bincount(comp[comp >= 0]).tolist()) == [6, 6]
    # hai mảng không trộn vào nhau
    assert len(set(comp[:6])) == 1 and len(set(comp[6:])) == 1
    assert comp[0] != comp[6]


def test_one_cluster_when_within_distance():
    """Cùng một mảng liền thì chỉ một thành phần."""
    coords = np.array([[0.0, 0.0, 4.0 * i] for i in range(8)])
    comp = connected_epitope_components(coords, np.ones(8, bool), distance=8.0, min_size=3)
    assert set(np.unique(comp)) == {0}


def test_distance_threshold_splits():
    """Cùng toạ độ, hạ ngưỡng thì số thành phần tăng."""
    coords = np.array([[0.0, 0.0, 6.0 * i] for i in range(6)])
    label = np.ones(6, bool)
    loose = connected_epitope_components(coords, label, distance=8.0, min_size=1)
    tight = connected_epitope_components(coords, label, distance=4.0, min_size=1)
    assert len(set(loose[loose >= 0])) == 1
    assert len(set(tight[tight >= 0])) == 6


def test_small_components_are_dropped():
    """Thành phần nhỏ hơn `min_size` bị gán -1, không bị gộp vào cái khác."""
    big = np.array([[0.0, 0.0, 3.0 * i] for i in range(7)])
    tiny = np.array([[200.0, 0.0, 0.0], [200.0, 0.0, 3.0]])
    coords = np.vstack([big, tiny])
    comp = connected_epitope_components(coords, np.ones(len(coords), bool), distance=8.0, min_size=5)
    assert set(np.unique(comp[:7])) == {0}
    assert set(np.unique(comp[7:])) == {-1}


def test_negatives_stay_minus_one():
    """Residue âm luôn là -1, và không làm cầu nối giữa hai mảng dương."""
    coords = np.array([[0.0, 0.0, 5.0 * i] for i in range(9)])
    label = np.zeros(9, bool)
    label[[0, 1, 2]] = True
    label[[6, 7, 8]] = True
    comp = connected_epitope_components(coords, label, distance=6.0, min_size=2)
    assert (comp[[3, 4, 5]] == -1).all()
    assert comp[0] != comp[8], "residue âm ở giữa đã nối hai mảng lại"


def test_components_are_ordered_by_size():
    """Id đánh lại liên tục theo kích thước giảm dần: 0 là thành phần lớn nhất."""
    big = np.array([[0.0, 0.0, 3.0 * i] for i in range(10)])
    mid = np.array([[300.0, 0.0, 3.0 * i] for i in range(6)])
    coords = np.vstack([big, mid])
    comp = connected_epitope_components(coords, np.ones(len(coords), bool), distance=8.0, min_size=3)
    sizes = [int((comp == c).sum()) for c in sorted(set(comp[comp >= 0]))]
    assert sizes == sorted(sizes, reverse=True) == [10, 6]


def test_empty_mask_returns_all_minus_one():
    coords = np.random.default_rng(0).normal(size=(10, 3))
    comp = connected_epitope_components(coords, np.zeros(10, bool))
    assert (comp == -1).all()


def test_components_to_masks_roundtrip():
    coords = np.vstack([
        np.array([[0.0, 0.0, 3.0 * i] for i in range(5)]),
        np.array([[150.0, 0.0, 3.0 * i] for i in range(7)]),
    ])
    comp = connected_epitope_components(coords, np.ones(12, bool), distance=8.0, min_size=3)
    masks, sizes = components_to_masks(comp)
    assert masks.shape == (2, 12)
    assert sizes == [7, 5]
    assert masks.sum(axis=0).max() == 1, "một residue thuộc hai thành phần"


def test_collate_shifts_component_ids_between_graphs(cfg, small_index):
    """Ghép batch phải dịch id, nếu không hai kháng nguyên dùng chung id 0."""
    index, structures = small_index
    cfg = dict(cfg)
    cfg["labels"] = dict(cfg["labels"])
    cfg["labels"]["mode"] = "components"
    cfg["labels"]["min_component_size"] = 1
    channels = build_channels(cfg["channels"]["enabled"])

    names = sorted(index.records)[:3]
    samples = [
        featurize(index.records[n], structures[n], cfg, channels) for n in names
    ]
    assert any((s.component_id >= 0).any() for s in samples), "không kháng nguyên nào có thành phần"

    batch = collate(samples)
    cursor = 0
    seen = set()
    for i, sample in enumerate(samples):
        chunk = batch.component_id[cursor : cursor + sample.n_res]
        local = sample.component_id
        assert (chunk[local < 0] == -1).all()
        ids = {int(c) for c in chunk[local >= 0].tolist()}
        assert not (ids & seen), f"id thành phần của đồ thị {i} trùng với đồ thị trước"
        seen |= ids
        cursor += sample.n_res
    assert cursor == len(batch.component_id)
