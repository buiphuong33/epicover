"""Hình dạng tensor của loader, và các bất biến của việc ghép batch.

Kiểu lỗi mà các bài test này đón: một kênh trả sai số chiều, chỉ số cạnh không
được dịch khi ghép batch, nhãn không căn được bị tính là âm thay vì bị loại,
hay số chiều đặc trưng khai trong `channel_dim` lệch với thực tế — tất cả đều
không báo lỗi, chỉ làm số đo sai.
"""
from __future__ import annotations

import numpy as np
import torch

from epicover.channels import build_channels, channel_dim
from epicover.data.dataset import EpitopeDataset, collate, featurize, load_embedding
from epicover.data.graph import edge_feature_dim
from epicover.data.synthetic import write_synthetic_embeddings
from epicover.train.loop import make_loader


def test_sample_shapes_agree_with_declared_dims(cfg, one_antigen):
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])
    sample = featurize(record, struct, cfg, channels)

    n = sample.n_res
    assert 0 < n <= struct.n_res
    assert sample.node_feat.shape == (n, channel_dim(cfg["channels"]["enabled"]))
    assert sample.node_feat.shape[1] == 21 + 2 + 10
    assert sample.edge_attr.shape == (
        sample.edge_index.shape[1],
        edge_feature_dim(cfg["graph"]["num_rbf"], cfg["graph"]["seq_sep_dim"], cfg["graph"]["use_local_frame"]),
    )
    assert sample.edge_index.shape[0] == 2
    assert sample.y.shape == (n,)
    assert sample.label_mask.shape == (n,)
    assert sample.component_id.shape == (n,)
    assert sample.coords.shape == (n, 3)

    assert sample.node_feat.dtype == torch.float32
    assert sample.edge_attr.dtype == torch.float32
    assert sample.y.dtype == torch.float32
    assert sample.label_mask.dtype == torch.bool
    assert sample.component_id.dtype == torch.int64
    assert torch.isfinite(sample.node_feat).all(), "kênh trả nan/inf"
    assert torch.isfinite(sample.edge_attr).all()


def test_edges_are_valid_and_symmetric(cfg, one_antigen):
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])
    sample = featurize(record, struct, cfg, channels)
    src, dst = sample.edge_index
    n = sample.n_res

    assert int(src.min()) >= 0 and int(src.max()) < n
    assert int(dst.min()) >= 0 and int(dst.max()) < n
    assert not (src == dst).any(), "có self-loop"

    forward = {(int(a), int(b)) for a, b in zip(src, dst)}
    assert all((b, a) in forward for a, b in forward), "cạnh không đối xứng hai chiều"


def test_unmapped_labels_are_masked_not_negative(cfg, one_antigen):
    """`label = -1` phải vào `label_mask=False`, không được tính là âm."""
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])
    sample = featurize(record, struct, cfg, channels)

    keep = np.flatnonzero(struct.rsa_chain >= float(cfg["data"]["rsa_threshold"]))
    expected_unmapped = int((struct.label[keep] < 0).sum())
    assert int((~sample.label_mask).sum()) == expected_unmapped
    assert expected_unmapped > 0, "dữ liệu giả phải có residue không căn được để bài test có nghĩa"
    # y ở các vị trí bị che được đặt 0 nhưng không được dùng
    assert (sample.y[~sample.label_mask] == 0).all()
    assert set(torch.unique(sample.y).tolist()) <= {0.0, 1.0}


def test_collate_offsets_edge_indices(cfg, small_index):
    index, structures = small_index
    channels = build_channels(cfg["channels"]["enabled"])
    names = sorted(index.records)[:3]
    samples = [featurize(index.records[n], structures[n], cfg, channels) for n in names]
    batch = collate(samples)

    total = sum(s.n_res for s in samples)
    assert batch.node_feat.shape == (total, samples[0].node_feat.shape[1])
    assert batch.edge_index.shape == (2, sum(s.edge_index.shape[1] for s in samples))
    assert batch.y.shape == (total,)
    assert batch.graph_id.shape == (total,)
    assert batch.n_graphs == 3
    assert batch.names == names

    assert int(batch.edge_index.max()) < total
    # cạnh không được bắc qua hai đồ thị
    assert torch.equal(batch.graph_id[batch.edge_index[0]], batch.graph_id[batch.edge_index[1]])
    assert torch.equal(
        torch.bincount(batch.graph_id, minlength=3),
        torch.tensor([s.n_res for s in samples]),
    )


def test_dataloader_end_to_end(cfg, small_index, tmp_path):
    """Qua DataLoader thật, có embedding trên đĩa, batch 2 kháng nguyên."""
    index, structures = small_index
    emb_dim = int(cfg["data"]["embedding_dim"])
    write_synthetic_embeddings(cfg["data"]["emb_dir"], index, dim=emb_dim, seed=5)

    loader = make_loader(sorted(index.records), index, cfg, shuffle=False, structures=structures)
    seen = 0
    for batch in loader:
        assert batch.embedding.shape == (batch.node_feat.shape[0], emb_dim)
        assert batch.embedding.dtype == torch.float32
        assert batch.n_graphs <= int(cfg["train"]["batch_antigens"])
        seen += batch.n_graphs
    assert seen == len(index.records)


def test_geom_only_skips_embedding_io(cfg, small_index):
    """`geom_only` phải chạy được KHI CHƯA CÓ tệp embedding nào."""
    index, structures = small_index
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["arch"] = "geom_only"

    loader = make_loader(sorted(index.records), index, cfg, shuffle=False, structures=structures)
    batch = next(iter(loader))     # không FileNotFoundError
    assert batch.embedding.shape[1] == 1, "placeholder embedding phải là 1 chiều"


def test_load_embedding_scatters_by_seq_index(tmp_path):
    """Embedding đánh chỉ số theo TRÌNH TỰ, tán xạ qua `seq_index`; -1 ra véctơ 0."""
    emb = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    np.save(tmp_path / "x_A.npy", emb)
    seq_index = np.array([2, -1, 0, 4])

    out = load_embedding(tmp_path, "x_A", seq_index, expected_dim=4)
    assert out.shape == (4, 4)
    np.testing.assert_array_equal(out[0], emb[2])
    np.testing.assert_array_equal(out[1], np.zeros(4))
    np.testing.assert_array_equal(out[2], emb[0])
    np.testing.assert_array_equal(out[3], emb[4])


def test_surface_filter_reduces_nodes(cfg, one_antigen):
    """Bộ lọc bề mặt phải thật sự bỏ residue vùi, nhưng không bỏ sạch."""
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])
    kept = featurize(record, struct, cfg, channels).n_res

    off = dict(cfg)
    off["data"] = dict(cfg["data"])
    off["data"]["surface_only"] = False
    all_res = featurize(record, struct, off, channels).n_res

    assert all_res == struct.n_res
    assert 0 < kept < all_res


def test_dataset_without_structures_dict_needs_pdb(cfg, small_index):
    """Không truyền `structures` thì dataset đi tìm tệp PDB và báo lỗi rõ ràng."""
    import pytest

    index, _ = small_index
    dataset = EpitopeDataset(sorted(index.records), index, cfg, need_embedding=False)
    with pytest.raises((FileNotFoundError, OSError)):
        _ = dataset[0]
