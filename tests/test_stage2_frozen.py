"""Giai đoạn 2: gradient KHÔNG được chảy vào `f_seq`.

Đây là bài test quan trọng nhất của repo. Cả phát biểu của bài dựa vào nó: nếu
`f_seq` còn học tiếp ở giai đoạn 2 thì mọi cải thiện của `residual` so với
`seq_only` có thể chỉ là huấn luyện phần trình tự thêm vài epoch, và không chứng
minh được gì về cấu trúc.

Ba điều được khẳng định riêng, vì ba kiểu hỏng khác nhau:
  1. `requires_grad=False` trên mọi tham số `f_seq` (hỏng khi ai đó dựng
     optimizer trên `model.parameters()` thay vì `trainable_parameters()`).
  2. Sau `backward()`, không tham số `f_seq` nào có `.grad` khác 0 (hỏng khi
     `.detach()` bị bỏ ở đâu đó trong forward).
  3. Sau một bước optimizer, trọng số `f_seq` KHÔNG đổi (hỏng khi optimizer
     nhận cả `f_seq` dù gradient bằng 0 — weight decay vẫn làm trọng số trôi).
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from epicover.channels import build_channels
from epicover.data.dataset import collate, featurize
from epicover.models import build_model
from epicover.train.losses import compute_loss


def _batch(cfg, index, structures, n=2):
    channels = build_channels(cfg["channels"]["enabled"])
    names = sorted(index.records)[:n]
    samples = [featurize(index.records[x], structures[x], cfg, channels) for x in names]
    batch = collate(samples)
    rng = np.random.default_rng(0)
    batch.embedding = torch.from_numpy(
        rng.normal(size=(batch.node_feat.shape[0], int(cfg["data"]["embedding_dim"]))).astype(np.float32)
    )
    return batch


def _residual_cfg(cfg):
    out = dict(cfg)
    out["model"] = dict(cfg["model"])
    out["model"]["arch"] = "residual"
    return out


def test_f_seq_params_do_not_require_grad(cfg, small_index):
    index, structures = small_index
    model = build_model(_residual_cfg(cfg))

    assert model.f_seq is not None and model.g is not None
    frozen = [n for n, p in model.f_seq.named_parameters() if p.requires_grad]
    assert not frozen, f"tham số f_seq còn requires_grad: {frozen}"
    assert all(p.requires_grad for p in model.g.parameters()), "g phải học được"

    trainable = {id(p) for p in model.trainable_parameters()}
    assert not (trainable & {id(p) for p in model.f_seq.parameters()})
    assert trainable == {id(p) for p in model.g.parameters()}


def test_model_train_keeps_f_seq_in_eval_mode(cfg):
    """`model.train()` không được bật dropout/BN của `f_seq` trở lại."""
    model = build_model(_residual_cfg(cfg))
    model.train()
    assert model.training is True
    assert model.f_seq.training is False, "f_seq bị bật lại train mode"
    assert model.g.training is True


def test_zero_grad_in_f_seq_after_backward(cfg, small_index):
    """Khẳng định mạnh nhất: sau backward, f_seq không có gradient nào."""
    index, structures = small_index
    cfg = _residual_cfg(cfg)
    model = build_model(cfg)
    model.train()
    batch = _batch(cfg, index, structures)

    out = model(batch)
    loss = compute_loss(out, batch, cfg["loss"], 0.0)["total"]
    loss.backward()

    with_grad = [
        n for n, p in model.f_seq.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum()) > 0
    ]
    assert not with_grad, f"gradient chảy vào f_seq: {with_grad}"

    g_grad = [n for n, p in model.g.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert g_grad, "g không nhận gradient nào — mất mát không nối tới g"


def test_f_seq_weights_unchanged_after_optimizer_step(cfg, small_index):
    """Một bước AdamW có weight_decay cũng không được làm f_seq trôi."""
    index, structures = small_index
    cfg = _residual_cfg(cfg)
    model = build_model(cfg)
    model.train()
    before = copy.deepcopy({n: p.detach().clone() for n, p in model.f_seq.named_parameters()})

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-2, weight_decay=1e-1)
    for _ in range(3):
        batch = _batch(cfg, index, structures)
        out = model(batch)
        loss = compute_loss(out, batch, cfg["loss"], 0.0)["total"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for name, old in before.items():
        new = dict(model.f_seq.named_parameters())[name]
        assert torch.equal(old, new), f"f_seq.{name} đã đổi sau bước optimizer"

    changed = any(
        not torch.equal(p, torch.zeros_like(p)) for p in model.g.parameters() if p.requires_grad
    )
    assert changed, "g không đổi gì sau 3 bước — optimizer không chạm tới g"


def test_initial_logits_equal_f_seq_exactly(cfg, small_index):
    """`zero_init_output` làm logit khởi điểm ĐÚNG BẰNG f_seq: phần dư bắt đầu từ 0."""
    index, structures = small_index
    cfg = _residual_cfg(cfg)
    model = build_model(cfg).eval()
    batch = _batch(cfg, index, structures)

    with torch.no_grad():
        out = model(batch)
    assert torch.allclose(out["g_logits"], torch.zeros_like(out["g_logits"]), atol=0.0)
    assert torch.equal(out["logits"], out["seq_logits"])


def test_loaded_f_seq_state_is_the_one_used(cfg, small_index):
    """Trọng số nạp vào f_seq ở giai đoạn 2 cho đúng logit của ô seq_only."""
    index, structures = small_index
    seq_cfg = dict(cfg)
    seq_cfg["model"] = dict(cfg["model"])
    seq_cfg["model"]["arch"] = "seq_only"

    torch.manual_seed(0)
    seq_model = build_model(seq_cfg).eval()
    batch = _batch(seq_cfg, index, structures)
    with torch.no_grad():
        seq_logits = seq_model(batch)["logits"]

    res_cfg = _residual_cfg(cfg)
    torch.manual_seed(1)       # khởi tạo khác, để phép so có nghĩa
    res_model = build_model(res_cfg)
    res_model.f_seq.load_state_dict(seq_model.f_seq.state_dict())
    res_model.freeze_f_seq()
    res_model.eval()
    with torch.no_grad():
        res_logits = res_model(batch)["logits"]

    assert torch.allclose(seq_logits, res_logits, atol=1e-6), (
        "logit giai đoạn 2 lúc khởi điểm không bằng ô seq_only"
    )


def test_geom_only_has_no_f_seq(cfg):
    """Ô chỉ hình học không được dựng f_seq, kể cả để đó không dùng."""
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"])
    cfg["model"]["arch"] = "geom_only"
    model = build_model(cfg)
    assert model.f_seq is None
    assert model.g is not None
    assert model.g.seq_dim == 0, "g ở ô geom_only vẫn nhận embedding — ô này mất ý nghĩa"
