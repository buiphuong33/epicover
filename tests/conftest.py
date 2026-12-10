"""Fixture dùng chung. Không test nào ở đây cần tệp PDB, embedding thật hay GPU."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from epicover.config import load_config                                      # noqa: E402
from epicover.data.synthetic import synthetic_index, synthetic_structure     # noqa: E402

EMB_DIM = 16


@pytest.fixture
def cfg(tmp_path):
    """Cấu hình nhỏ: embedding 16 chiều, đồ thị thưa, không lọc max_residues."""
    return load_config(
        None,
        [
            f'data.emb_dir="{tmp_path / "emb"}"',
            f'data.cache_dir="{tmp_path / "cache"}"',
            f"data.embedding_dim={EMB_DIM}",
            "data.max_residues=0",
            "graph.k=8",
            "train.batch_antigens=2",
            'channels.enabled=["residue_onehot","rsa","surface_geometry"]',
        ],
    )


@pytest.fixture
def one_antigen():
    """(record, struct) của một kháng nguyên giả, backbone KHÔNG thẳng hàng."""
    return synthetic_structure(name="0aaa_A", n_res=48, seed=7, unmapped=3)


@pytest.fixture
def small_index():
    """(index, structures) với 6 kháng nguyên, 3 cụm mỗi cụm 2 thành viên."""
    return synthetic_index(n_antigens=6, n_res=40, seed=3, clusters_of=2)
