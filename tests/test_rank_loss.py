"""Nghiệm thu `within_antigen_rank`.

Bài quan trọng nhất: nó phải **bất biến khi cộng hằng số vào điểm của MỘT kháng
nguyên**. Nếu không thì nó vẫn được thưởng vì xếp hạng đúng giữa các kháng nguyên, tức
không tách được phần "trong" khỏi phần "giữa" — đúng thứ nó sinh ra để làm.
"""
from __future__ import annotations

import torch

from epicover.train.losses import within_antigen_rank

SP = torch.nn.functional.softplus


def case(n_per=6, n_graphs=3, seed=0):
    g = torch.repeat_interleave(torch.arange(n_graphs), n_per)
    torch.manual_seed(seed)
    y = torch.zeros(n_per * n_graphs)
    for i in range(n_graphs):
        y[i * n_per : i * n_per + 2] = 1.0  # 2 dương mỗi đồ thị
    s = torch.randn(n_per * n_graphs)
    m = torch.ones_like(s)
    return s, y, m, g


def test_bat_bien_khi_dich_diem_cua_mot_khang_nguyen():
    s, y, m, g = case()
    a = within_antigen_rank(s, y, m, g)
    s2 = s.clone()
    s2[g == 1] += 7.5           # chỉ dịch kháng nguyên thứ hai
    b = within_antigen_rank(s2, y, m, g)
    assert torch.allclose(a, b, atol=1e-6), "phải bất biến với dịch chuyển trong từng KN"


def test_khop_cong_thuc_tho():
    s, y, m, g = case(seed=3)
    got = within_antigen_rank(s, y, m, g)
    per = []
    for gi in g.unique():
        sel = g == gi
        p = s[sel][y[sel] > 0.5]
        n = s[sel][y[sel] <= 0.5]
        acc = [SP(-(pi - nj)) for pi in p for nj in n]
        per.append(torch.stack(acc).mean())
    assert torch.allclose(got, torch.stack(per).mean(), atol=1e-6)


def test_xep_hang_dung_thi_mat_mat_nho_hon():
    g = torch.zeros(8, dtype=torch.long)
    y = torch.tensor([1.0, 1.0, 0, 0, 0, 0, 0, 0])
    m = torch.ones(8)
    tot = within_antigen_rank(torch.tensor([5.0, 5, -5, -5, -5, -5, -5, -5]), y, m, g)
    xau = within_antigen_rank(torch.tensor([-5.0, -5, 5, 5, 5, 5, 5, 5]), y, m, g)
    assert tot < 0.01 < 1.0 < xau


def test_bo_qua_khang_nguyen_chi_co_mot_lop():
    g = torch.tensor([0, 0, 0, 1, 1, 1])
    y = torch.tensor([1.0, 0, 0, 0, 0, 0])     # đồ thị 1 không có dương
    m = torch.ones(6)
    s = torch.randn(6)
    got = within_antigen_rank(s, y, m, g)
    chi_g0 = within_antigen_rank(s[:3], y[:3], m[:3], torch.zeros(3, dtype=torch.long))
    assert torch.allclose(got, chi_g0, atol=1e-6)


def test_khong_co_cap_nao_thi_bang_0_va_van_co_gradient():
    g = torch.zeros(4, dtype=torch.long)
    y = torch.zeros(4)
    s = torch.randn(4, requires_grad=True)
    out = within_antigen_rank(s, y, torch.ones(4), g)
    assert float(out) == 0.0
    out.backward()
    assert s.grad is not None


def test_ton_trong_label_mask():
    g = torch.zeros(6, dtype=torch.long)
    y = torch.tensor([1.0, 0, 0, 1, 0, 0])
    s = torch.tensor([3.0, 1, 0, -9, -9, -9])
    m = torch.tensor([1.0, 1, 1, 0, 0, 0])      # bỏ ba cái sau
    got = within_antigen_rank(s, y, m, g)
    ref = within_antigen_rank(s[:3], y[:3], torch.ones(3), g[:3])
    assert torch.allclose(got, ref, atol=1e-6)


def test_moi_khang_nguyen_co_trong_so_bang_nhau():
    """KN dài không được lấn KN ngắn: chuẩn hoá theo số cặp TRƯỚC khi trung bình."""
    # KN 0: 1 dương 1 âm, xếp đúng. KN 1: 1 dương 50 âm, xếp sai hết.
    g = torch.cat([torch.zeros(2, dtype=torch.long), torch.ones(51, dtype=torch.long)])
    y = torch.cat([torch.tensor([1.0, 0.0]), torch.tensor([1.0]), torch.zeros(50)])
    s = torch.cat([torch.tensor([9.0, -9.0]), torch.tensor([-9.0]), torch.full((50,), 9.0)])
    got = float(within_antigen_rank(s, y, torch.ones(53), g))
    # trung bình của (≈0) và (≈18) -> ≈9, chứ không bị KN dài kéo lên gần 18
    assert 8.0 < got < 10.0, got


def test_margin_lam_tang_mat_mat():
    s, y, m, g = case(seed=1)
    a = within_antigen_rank(s, y, m, g, margin=0.0)
    b = within_antigen_rank(s, y, m, g, margin=1.0)
    assert b > a


def test_lay_mau_con_khi_qua_nhieu_cap():
    g = torch.zeros(400, dtype=torch.long)
    y = torch.zeros(400); y[:100] = 1.0
    s = torch.randn(400)
    out = within_antigen_rank(s, y, torch.ones(400), g, max_pairs_per_graph=500)
    assert torch.isfinite(out) and out > 0
