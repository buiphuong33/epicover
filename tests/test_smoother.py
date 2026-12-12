"""Nghiệm thu `LearnedSmoother`.

Bài quan trọng nhất: **tại khởi tạo nó phải bằng phép trung bình ĐỀU 50/50**. Nếu
không thì mọi so sánh "học vs cố định" bắt đầu từ hai điểm khác nhau và kết luận
không tách được biến.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from epicover.models.smoother import LearnedSmoother

EDGE_DIM = 49


def chain_graph(n: int):
    """Đồ thị chuỗi i<->i+1, cạnh có hướng cả hai chiều."""
    src = list(range(n - 1)) + list(range(1, n))
    dst = list(range(1, n)) + list(range(n - 1))
    return torch.tensor([src, dst], dtype=torch.long)


def test_khoi_tao_mot_vong_bang_trung_binh_deu_50_50():
    """Vòng ĐẦU khởi tạo alpha=0 nên nó bằng trung bình đều 50/50."""
    torch.manual_seed(0)
    n = 8
    ei = chain_graph(n)
    ea = torch.randn(ei.shape[1], EDGE_DIM)
    logit = torch.randn(n)
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=1)
    out = sm(logit, ei, ea)["logits"]

    A = torch.zeros(n, n)
    A[ei[1], ei[0]] = 1.0
    deg = A.sum(1).clamp(min=1)
    expect = 0.5 * logit + 0.5 * (A @ logit) / deg
    assert torch.allclose(out, expect, atol=1e-5), "khởi tạo phải bằng trung bình đều 50/50"


def test_alpha_khoi_tao_LECH_NHAU_de_pha_doi_xung():
    """Khoá đối xứng đã làm bản đầu không học được gì — xem docstring module.

    Hai vòng dùng CÙNG W thì các toán tử giao hoán, hàm mất mát đối xứng theo các
    alpha, nên alpha khởi tạo bằng nhau sẽ nhận gradient BẰNG NHAU và bị khoá trên
    đường chéo vĩnh viễn. Test này chặn việc ai đó "dọn dẹp" về zeros().
    """
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=3)
    a = sm.alpha.detach()
    assert len(torch.unique(a)) == 3, f"alpha phải lệch nhau, nhận {a.tolist()}"
    assert isinstance(sm.edge_mlp, torch.nn.ModuleList) and len(sm.edge_mlp) == 3, \
        "mỗi vòng phải có edge_mlp riêng, nếu không W giống nhau và lại giao hoán"


def test_alpha_TACH_RA_khi_huan_luyen():
    torch.manual_seed(5)
    n = 120
    ei = chain_graph(n)
    ea = torch.randn(ei.shape[1], EDGE_DIM)
    logit = torch.randn(n)
    y = (torch.rand(n) > 0.85).float()
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=2)
    opt = torch.optim.AdamW(sm.parameters(), lr=3e-3)
    for _ in range(150):
        out = sm(logit, ei, ea)["logits"]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    gap = float((sm.alpha[0] - sm.alpha[1]).detach().abs())
    assert gap > 1e-3, f"hai alpha phải tách ra khi huấn luyện, khoảng cách {gap:.2e}"


def test_edge_attr_khong_doi_ket_qua_luc_khoi_tao():
    """Lớp cuối edge_mlp = 0 nên edge_attr nào cũng cho cùng kết quả ban đầu."""
    torch.manual_seed(1)
    n = 10
    ei = chain_graph(n)
    logit = torch.randn(n)
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=2)
    a = sm(logit, ei, torch.randn(ei.shape[1], EDGE_DIM))["logits"]
    b = sm(logit, ei, torch.randn(ei.shape[1], EDGE_DIM) * 100)["logits"]
    assert torch.allclose(a, b, atol=1e-6)


def test_use_edges_false_bo_han_edge_attr():
    n = 6
    ei = chain_graph(n)
    logit = torch.randn(n)
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=1, use_edges=False)
    out = sm(logit, ei, None)["logits"]
    assert out.shape == (n,)
    assert sm.edge_mlp is None
    assert sum(p.numel() for p in sm.parameters()) == 1, "chỉ còn alpha của 1 vòng"


def test_trong_so_softmax_tong_bang_1_moi_dich():
    torch.manual_seed(2)
    n = 12
    ei = chain_graph(n)
    ea = torch.randn(ei.shape[1], EDGE_DIM)
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=1)
    with torch.no_grad():
        for p in sm.edge_mlp[0][-1].parameters():
            p.add_(torch.randn_like(p))  # pha the khoi tao 0
    ones = torch.ones(n)
    agg = sm._neighbour_mean(ones, ei, ea)
    has_in = torch.zeros(n, dtype=torch.bool)
    has_in[ei[1]] = True
    assert torch.allclose(agg[has_in], torch.ones(int(has_in.sum())), atol=1e-5)


def test_do_thi_rong_tra_ve_chinh_no():
    n = 5
    ei = torch.zeros((2, 0), dtype=torch.long)
    ea = torch.zeros((0, EDGE_DIM))
    logit = torch.randn(n)
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=1)
    out = sm(logit, ei, ea)["logits"]
    # khong co lang gieng -> agg = 0 -> out = 0.5 * logit
    assert torch.allclose(out, 0.5 * logit, atol=1e-6)


def test_gradient_chay_den_moi_tham_so():
    torch.manual_seed(3)
    n = 20
    ei = chain_graph(n)
    ea = torch.randn(ei.shape[1], EDGE_DIM)
    logit = torch.randn(n)
    y = (torch.rand(n) > 0.8).float()
    sm = LearnedSmoother(edge_dim=EDGE_DIM, rounds=2)
    out = sm(logit, ei, ea)["logits"]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()
    for name, p in sm.named_parameters():
        assert p.grad is not None, name
    assert sm.alpha.grad.abs().sum() > 0


def test_nhieu_vong_lam_tron_manh_hon():
    """Nhiều vòng -> phương sai giảm nhiều hơn, vì làm trơn lặp lại."""
    torch.manual_seed(4)
    n = 60
    ei = chain_graph(n)
    ea = torch.randn(ei.shape[1], EDGE_DIM)
    logit = torch.randn(n) * 3.0
    s1 = LearnedSmoother(edge_dim=EDGE_DIM, rounds=1)(logit, ei, ea)["logits"]
    s4 = LearnedSmoother(edge_dim=EDGE_DIM, rounds=4)(logit, ei, ea)["logits"]
    assert s4.std() < s1.std() < logit.std()


def test_so_tham_so_nho():
    sm = LearnedSmoother(edge_dim=EDGE_DIM, hidden=32, rounds=2)
    n = sum(p.numel() for p in sm.parameters())
    assert n < 5000, f"phải rất nhỏ so với f_seq 1,84M; nhận {n}"
