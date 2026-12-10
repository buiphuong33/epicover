"""Chia dữ liệu: không cụm nào được bắc qua hai fold, và chế độ `official` bỏ 38 kháng nguyên.

Rò rỉ qua cụm là kiểu lỗi làm mọi con số đẹp lên mà không báo lỗi, nên nó được
canh bằng test chứ không bằng niềm tin.
"""
from __future__ import annotations

from epicover.data.robep_io import cluster_kfold, normalize_name
from epicover.train.runner import fold_list, split_train_val


def test_no_cluster_spans_two_folds(small_index):
    index, _ = small_index
    names = sorted(index.records)
    folds = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=0)

    assert len(folds) == 3
    for _, test in folds:
        pass
    seen_in_fold = {}
    for i, (_, test) in enumerate(folds):
        for name in test:
            cluster = index.member_to_cluster[name]
            assert seen_in_fold.setdefault(cluster, i) == i, (
                f"cụm {cluster} xuất hiện ở cả fold {seen_in_fold[cluster]} và {i}"
            )


def test_folds_partition_the_pool(small_index):
    index, _ = small_index
    names = sorted(index.records)
    folds = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=0)

    all_test = [n for _, test in folds for n in test]
    assert sorted(all_test) == names, "fold không phủ đúng một lần mỗi kháng nguyên"
    for train, test in folds:
        assert not set(train) & set(test)
        assert sorted(train + test) == names


def test_val_split_is_also_by_cluster(small_index):
    """Tập val không được chứa họ hàng của train, nếu không dừng sớm bị lệch."""
    index, _ = small_index
    names = sorted(index.records)
    train, val = split_train_val(names, index, val_frac=0.33, seed=0)
    train_clusters = {index.member_to_cluster[n] for n in train}
    val_clusters = {index.member_to_cluster[n] for n in val}
    assert not (train_clusters & val_clusters), "cụm xuất hiện ở cả train và val"


def test_cluster_kfold_is_deterministic(small_index):
    index, _ = small_index
    names = sorted(index.records)
    a = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=0)
    b = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=0)
    assert a == b
    c = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=1)
    assert isinstance(c, list) and len(c) == 3


def test_fold_sizes_are_balanced(small_index):
    index, _ = small_index
    names = sorted(index.records)
    folds = cluster_kfold(names, index.member_to_cluster, n_splits=3, seed=0)
    sizes = [len(test) for _, test in folds]
    assert max(sizes) - min(sizes) <= 2, f"fold lệch kích thước: {sizes}"


def test_normalize_name_handles_mixed_case():
    """Bốn tệp RoBep không viết hoa thống nhất; dùng sai là IM LẶNG mất dữ liệu."""
    assert normalize_name("7WN2_A") == normalize_name("7wn2_A") == "7wn2_A"
    assert normalize_name("7wn2_a") == "7wn2_A"
    assert normalize_name(" 7WN2_a ") == "7wn2_A"


def test_official_mode_uses_the_published_splits(small_index):
    """Chế độ `official` dùng đúng hai danh sách trong data_splits.json.

    Với dữ liệu RoBep thật, hai danh sách đó chỉ phủ 718/756 kháng nguyên: chế
    độ này BỎ 38 cái. `cluster_kfold` gộp cả hai rồi chia lại nên dùng hết. Cần
    biết trước khi so số với bài báo.
    """
    index, _ = small_index
    cfg = {"eval": {"split_mode": "official", "n_splits": 5}, "seed": 0}
    folds = fold_list(cfg, index)
    assert len(folds) == 1
    name, train, test = folds[0]
    assert name == "official"
    assert sorted(train) == sorted(index.splits["train"])
    assert sorted(test) == sorted(index.splits["test"])
    assert not set(train) & set(test)


def test_cluster_kfold_mode_uses_every_antigen(small_index):
    """Chế độ cluster_kfold gộp train + test rồi chia lại, nên không bỏ ai."""
    index, _ = small_index
    cfg = {"eval": {"split_mode": "cluster_kfold", "n_splits": 3}, "seed": 0}
    folds = fold_list(cfg, index)
    covered = {n for _, _, test in folds for n in test}
    assert covered == set(index.records)
