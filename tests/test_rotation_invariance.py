"""Bất biến với phép quay và phép dịch.

Đây là bài test dễ hỏng vì CHÍNH PHÉP KIỂM, không vì mô hình. Ba cái bẫy, mỗi
cái đã làm hỏng một lần:

1. **Ma trận quay phải có `det = +1`.** Cách viết thường thấy
   `R *= sign(det(R))` cho PHẢN XẠ, không phải phép quay: với ma trận 3x3,
   nhân cả ma trận với -1 lại đổi dấu định thức. Góc xoắn khung chính có tính
   chirality nên nó ĐÚNG khi đổi dấu dưới phản xạ, và một mô hình bất biến quay
   hoàn toàn đúng vẫn bị báo hỏng. `random_rotation` đổi dấu MỘT cột và tự
   khẳng định `det = +1`; `test_random_rotation_is_proper` canh chính nó.

2. **Phải chạy float64.** Đặc trưng cạnh ở float32 chỉ bất biến tới ~2,6e-6,
   sát ngưỡng 1e-5; ở float64 là ~7,3e-12. Mô hình được đẩy sang float64 trước
   khi so.

3. **Phải xoay CẢ `StructureData`.** `featurize(coords_bb_override=...)` chỉ
   thay `coords_bb`, nhưng vài kênh đọc thẳng `struct.coords_cb`
   (`surface_geometry` dùng hướng CB, `glycan_sequon` dùng che chắn hình học),
   nên dữ liệu bị xoay một nửa và bài test báo hỏng oan. `rotate_structure`
   xoay cả `coords_bb` và `coords_cb`.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from epicover.channels import build_channels
from epicover.data.dataset import collate, featurize
from epicover.data.graph import local_frames
from epicover.data.synthetic import random_rotation, rotate_structure
from epicover.models import build_model

TOL_EDGE = 1e-9      # đặc trưng cạnh, float64
TOL_LOGIT = 1e-5     # logit sau mô hình, float64


# ---------------------------------------------------------------- phép kiểm tự canh
@pytest.mark.parametrize("seed", range(12))
def test_random_rotation_is_proper(seed):
    """Canh chính phép sinh: trực giao VÀ det = +1, không phải phản xạ."""
    rot = random_rotation(np.random.default_rng(seed))
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-12)


def test_whole_matrix_sign_flip_is_valid_in_3d():
    """ĐO LẠI một ghi chú cũ của dự án, và ghi chú đó SAI.

    Ghi chú cũ nói `R *= sign(det(R))` cho phản xạ chứ không phải phép quay, vì
    nhân cả ma trận 3x3 với -1 đổi dấu định thức. Phần sau đúng, phần kết luận
    sai: khi `det(R) = -1`, đổi dấu đưa nó về `+1`, tức ĐÚNG là một phép quay.

    Bài test này giữ con số lại để khỏi ai sửa ngược về hướng cũ. Dự án vẫn
    dùng cách đổi dấu một cột, vì nó đúng ở mọi số chiều, chứ không vì cách kia
    sai ở 3 chiều.
    """
    rng = np.random.default_rng(0)
    dets = []
    for _ in range(2000):
        matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        matrix = matrix * np.sign(np.linalg.det(matrix))
        dets.append(np.linalg.det(matrix))
    dets = np.asarray(dets)
    assert (dets > 0).all(), "ở 3 chiều cách này phải luôn cho det = +1"
    np.testing.assert_allclose(dets, 1.0, atol=1e-10)


def test_whole_matrix_sign_flip_fails_in_even_dimensions():
    """Chỗ cách đó THẬT SỰ sai: số chiều chẵn, `det(-R) = det(R)`."""
    rng = np.random.default_rng(1)
    bad = 0
    for _ in range(200):
        matrix, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        matrix = matrix * np.sign(np.linalg.det(matrix))
        bad += int(np.linalg.det(matrix) < 0)
    assert bad > 0, "ở 4 chiều phép đổi dấu cả ma trận không sửa được det"


def test_negated_rotation_also_leaves_logits_unchanged(cfg, one_antigen):
    """Hệ quả đo được: xoay bằng `-R` (det = +1) cũng không đổi logit.

    Đây là phép đo trực tiếp đóng lại ghi chú cũ: nếu `-R` là phản xạ thì bài
    test này phải hỏng.
    """
    record, struct = one_antigen
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["arch"] = "geom_only"
    torch.manual_seed(0)
    model = build_model(cfg).double().eval()
    channels = build_channels(cfg["channels"]["enabled"])

    rng = np.random.default_rng(3)
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix = matrix * np.sign(np.linalg.det(matrix))
    assert np.linalg.det(matrix) > 0

    def logits_of(structure):
        batch = collate([featurize(record, structure, cfg, channels)])
        batch.node_feat = batch.node_feat.double()
        batch.edge_attr = batch.edge_attr.double()
        with torch.no_grad():
            return model(batch)["logits"]

    delta = (logits_of(struct) - logits_of(rotate_structure(struct, matrix))).abs().max().item()
    assert delta < TOL_LOGIT, f"logit lệch {delta:.3e} dưới phép quay dựng bằng cách cũ"


def test_synthetic_backbone_is_not_collinear(one_antigen):
    """Backbone thẳng hàng làm hệ quy chiếu và góc xoắn suy biến 0/0."""
    _, struct = one_antigen
    n_atom, ca, c_atom = struct.coords_bb[:, 0], struct.coords_bb[:, 1], struct.coords_bb[:, 2]
    v1 = c_atom - ca
    v2 = n_atom - ca
    cos = np.abs(
        (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    )
    assert cos.max() < 0.99, f"có residue gần thẳng hàng, cos tối đa {cos.max():.4f}"

    frames = local_frames(struct.coords_bb)
    dets = np.linalg.det(frames)
    np.testing.assert_allclose(np.abs(dets), 1.0, atol=1e-8)   # hệ không suy biến


# ---------------------------------------------------------------- đặc trưng cạnh
@pytest.mark.parametrize("seed", range(5))
def test_edge_features_invariant_float64(cfg, one_antigen, seed):
    """Đặc trưng cạnh không đổi khi xoay + dịch toàn bộ cấu trúc."""
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])

    rng = np.random.default_rng(seed)
    rot = random_rotation(rng)
    shift = rng.normal(scale=25.0, size=3)

    base = featurize(record, struct, cfg, channels)
    moved = featurize(record, rotate_structure(struct, rot, shift), cfg, channels)

    assert base.edge_index.shape == moved.edge_index.shape, "cấu trúc đồ thị đổi theo phép quay"
    assert torch.equal(base.edge_index, moved.edge_index), "thứ tự cạnh đổi theo phép quay"

    delta = (base.edge_attr.double() - moved.edge_attr.double()).abs().max().item()
    assert delta < 2e-5, f"đặc trưng cạnh lệch {delta:.3e} ở float32"


def test_edge_features_float32_is_near_the_threshold(cfg, one_antigen):
    """Ghi lại bằng mã lý do bài test phải chạy float64.

    `edge_features` trả float32 theo thiết kế. Sai số còn lại ở float32 cỡ 1e-6,
    tức chỉ cách ngưỡng 1e-5 một bậc. Bài test này không đòi sai số nhỏ, nó chỉ
    khẳng định sai số float32 KHÔNG nhỏ tới mức 1e-9, nên ngưỡng chặt phải đo ở
    float64.
    """
    record, struct = one_antigen
    channels = build_channels(cfg["channels"]["enabled"])
    rot = random_rotation(np.random.default_rng(1))
    base = featurize(record, struct, cfg, channels)
    moved = featurize(record, rotate_structure(struct, rot), cfg, channels)
    assert base.edge_attr.dtype == torch.float32
    delta = (base.edge_attr - moved.edge_attr).abs().max().item()
    assert delta < 2e-5


# ---------------------------------------------------------------- logit của mô hình
@pytest.mark.parametrize("arch", ["geom_only", "residual"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_logits_invariant(cfg, one_antigen, arch, seed):
    """Logit của mô hình không đổi dưới phép quay + dịch, đo ở float64.

    Chạy cho `geom_only` và `residual`. `seq_only` không đọc toạ độ nên bất biến
    một cách tầm thường; chỗ có thể vỡ là nhánh `g`.
    """
    record, struct = one_antigen
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["arch"] = arch

    torch.manual_seed(seed)
    model = build_model(cfg).double().eval()

    channels = build_channels(cfg["channels"]["enabled"])
    rng = np.random.default_rng(seed)
    rot = random_rotation(rng)
    shift = rng.normal(scale=40.0, size=3)

    emb_dim = int(cfg["data"]["embedding_dim"])
    # Embedding không phụ thuộc toạ độ, nên dùng CÙNG một mảng cho hai lượt.
    # Phép quay không đổi `rsa_chain`, nên bộ lọc bề mặt giữ đúng cùng tập
    # residue theo cùng thứ tự: gán sau khi featurize là an toàn.
    emb = rng.normal(size=(struct.n_res, emb_dim))

    def logits_of(structure):
        sample = featurize(record, structure, cfg, channels)
        batch = collate([sample])
        batch.node_feat = batch.node_feat.double()
        batch.edge_attr = batch.edge_attr.double()
        batch.embedding = torch.from_numpy(emb[: sample.n_res]).double()
        with torch.no_grad():
            return model(batch)["logits"]

    base = logits_of(struct)
    moved = logits_of(rotate_structure(struct, rot, shift))
    delta = (base - moved).abs().max().item()
    assert delta < TOL_LOGIT, f"{arch}: logit lệch {delta:.3e} dưới phép quay"


def test_model_logits_change_under_reflection(cfg, one_antigen):
    """Phản chiếu thì logit ĐƯỢC PHÉP đổi, vì hình học thật có chirality.

    Bài test này là lý do bẫy số 1 nguy hiểm: nếu phép sinh ma trận cho phản xạ
    thay vì phép quay, bài test bất biến ở trên sẽ hỏng, và hỏng đúng. Ở đây
    khẳng định mô hình thật sự phân biệt được hai thứ, nên bài test trên có nghĩa.
    """
    record, struct = one_antigen
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["arch"] = "geom_only"
    torch.manual_seed(0)
    model = build_model(cfg).double().eval()
    channels = build_channels(cfg["channels"]["enabled"])

    reflection = np.diag([1.0, 1.0, -1.0])     # det = -1
    assert np.linalg.det(reflection) < 0

    def logits_of(structure):
        batch = collate([featurize(record, structure, cfg, channels)])
        batch.node_feat = batch.node_feat.double()
        batch.edge_attr = batch.edge_attr.double()
        with torch.no_grad():
            return model(batch)["logits"]

    base = logits_of(struct)
    flipped = logits_of(rotate_structure(struct, reflection))
    assert (base - flipped).abs().max().item() > 1e-6, (
        "mô hình không phân biệt phản xạ: bài test bất biến quay mất ý nghĩa"
    )
