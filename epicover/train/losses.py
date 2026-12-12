"""Mất mát theo từng residue, có mặt nạ nhãn, cộng ràng buộc trực giao tuỳ chọn."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def masked_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    if mask.sum() == 0:
        return logits.sum() * 0.0
    weight = torch.ones_like(target)
    weight[target > 0.5] = float(pos_weight)
    loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="none")
    return (loss * mask).sum() / mask.sum()


def masked_focal(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Focal loss nhị phân, trung bình trên các residue có nhãn."""
    if mask.sum() == 0:
        return logits.sum() * 0.0
    prob = torch.sigmoid(logits)
    p_t = torch.where(target > 0.5, prob, 1.0 - prob).clamp(1e-6, 1.0 - 1e-6)
    alpha = torch.where(
        target > 0.5,
        torch.full_like(target, float(pos_weight)),
        torch.ones_like(target),
    )
    loss = -alpha * (1.0 - p_t) ** gamma * torch.log(p_t)
    return (loss * mask).sum() / mask.sum()


def orthogonality_penalty(
    g_features: torch.Tensor, seq_features: torch.Tensor
) -> torch.Tensor:
    """Ép biểu diễn của g không tương quan với biểu diễn của f_seq.

    Chỉ cần khi `model.g.use_sequence_embedding=True`: khi đó g thấy embedding
    nên có thể học lại chính thông tin trình tự mà f_seq đã dùng. Hình phạt là
    bình phương Frobenius của ma trận tương quan chéo đã chuẩn hoá.
    """
    if g_features.shape[0] < 2:
        return g_features.sum() * 0.0
    a = g_features - g_features.mean(0, keepdim=True)
    b = seq_features.detach() - seq_features.detach().mean(0, keepdim=True)
    a = a / (a.norm(dim=0, keepdim=True) + 1e-6)
    b = b / (b.norm(dim=0, keepdim=True) + 1e-6)
    cross = a.T @ b
    return (cross**2).sum() / (a.shape[1] * b.shape[1])


def region_contrastive(
    z: torch.Tensor,
    component_id: torch.Tensor,
    graph_id: torch.Tensor,
    label_mask: torch.Tensor,
    inv_temperature: torch.Tensor,
) -> torch.Tensor:
    """InfoNCE TRONG TỪNG kháng nguyên trên nhãn thành phần.

    Hai residue cùng một epitope -> `z` gần nhau; khác epitope, hoặc một trong hai
    không phải epitope -> xa. Chỉ lấy cặp **trong cùng một kháng nguyên**: so `z`
    giữa hai protein khác nhau là vô nghĩa, và nếu trộn thì mô hình học phân biệt
    protein thay vì phân biệt epitope.

    `component_id` âm nghĩa là residue không thuộc epitope nào (hoặc thành phần quá
    nhỏ). Những residue đó chỉ làm **mẫu âm**, không làm neo — vì "không epitope"
    không phải một cụm cần gom lại.

    Trả 0 nếu không có kháng nguyên nào đủ cặp dương.
    """
    device = z.device
    total = z.new_zeros(())
    count = 0
    inv_t = inv_temperature.clamp(1.0, 100.0)

    for gid in torch.unique(graph_id):
        sel = (graph_id == gid) & label_mask
        if sel.sum() < 4:
            continue
        zz = z[sel]
        cc = component_id[sel]
        anchors = torch.nonzero(cc >= 0, as_tuple=False).flatten()
        if anchors.numel() == 0:
            continue
        sim = (zz @ zz.T) * inv_t
        eye = torch.eye(len(zz), dtype=torch.bool, device=device)
        sim = sim.masked_fill(eye, -1e4)          # bỏ chính nó
        same = cc[:, None] == cc[None, :]
        pos = same & (cc[:, None] >= 0) & ~eye    # cùng epitope, không tính chính nó

        for a in anchors:
            p = pos[a]
            if not p.any():
                continue                           # epitope một residue, không có cặp dương
            log_prob = sim[a] - torch.logsumexp(sim[a], dim=0)
            total = total - log_prob[p].mean()
            count += 1

    if count == 0:
        return z.sum() * 0.0
    return total / count


def center_bce(
    center_logits: torch.Tensor,
    component_id: torch.Tensor,
    graph_id: torch.Tensor,
    label_mask: torch.Tensor,
    coords: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dạy `c_i` = "residue này là tâm của một epitope".

    Nhãn tâm: với mỗi thành phần, residue nào gần **trọng tâm** của thành phần đó
    nhất thì nhãn 1, còn lại 0. Một tâm cho một epitope, nên nhãn rất thưa — dùng
    `pos_weight` theo tỉ lệ thực tế trong từng batch thay vì hằng số.
    """
    target = torch.zeros_like(center_logits)
    for gid in torch.unique(graph_id):
        sel = (graph_id == gid) & label_mask
        if sel.sum() == 0:
            continue
        idx = torch.nonzero(sel, as_tuple=False).flatten()
        cc = component_id[idx]
        for cid in torch.unique(cc):
            if cid < 0:
                continue
            members = idx[cc == cid]
            if coords is None:
                target[members[0]] = 1.0
                continue
            xyz = coords[members]
            d = (xyz - xyz.mean(0, keepdim=True)).norm(dim=-1)
            target[members[int(d.argmin())]] = 1.0

    mask = label_mask.float()
    n_pos = float(target.sum().item())
    n_neg = float(mask.sum().item()) - n_pos
    pw = max(n_neg / max(n_pos, 1.0), 1.0)
    weight = torch.ones_like(target)
    weight[target > 0.5] = pw
    loss = F.binary_cross_entropy_with_logits(
        center_logits, target, weight=weight, reduction="none"
    )
    denom = mask.sum().clamp(min=1.0)
    return (loss * mask).sum() / denom



def within_antigen_rank(
    logits: torch.Tensor,
    y: torch.Tensor,
    label_mask: torch.Tensor,
    graph_id: torch.Tensor,
    margin: float = 0.0,
    max_pairs_per_graph: int = 200000,
) -> torch.Tensor:
    """Mất mát xếp hạng theo cặp, CHỈ trên các cặp trong CÙNG một kháng nguyên.

    Vì sao cần: BCE gộp tối ưu một ngưỡng toàn cục trên tất cả residue của tất cả
    kháng nguyên, nên nó được thưởng khi đoán đúng *kháng nguyên nào nhiều epitope*.
    Đã đo (report.md §17.1, §19.2): AUROC *giữa* kháng nguyên 0,7101 còn AUROC *trong*
    chỉ 0,6569, và với kháng nguyên trung vị thì k residue điểm cao nhất không chứa
    một epitope nào. 97,84% cặp của AUROC gộp là cặp liên-kháng-nguyên, nên chỉ số gộp
    che mất điểm yếu đó.

    Hàm này tối ưu trực tiếp đại lượng còn yếu: với mỗi kháng nguyên, mọi cặp
    (dương i, âm j) của CHÍNH nó phải thoả `s_i > s_j`. Nó bất biến với việc cộng một
    hằng số vào toàn bộ điểm của một kháng nguyên, nên không hề được thưởng vì xếp hạng
    đúng giữa các kháng nguyên — đúng phần muốn tách ra.

    Mất mát: trung bình trên các cặp của `softplus(-(s_i - s_j - margin))`, tức
    `log(1 + exp(-(s_i - s_j - margin)))`. Mỗi kháng nguyên được chuẩn hoá theo số cặp
    của nó TRƯỚC khi lấy trung bình qua các kháng nguyên, nên một kháng nguyên dài
    không lấn các kháng nguyên ngắn.

    Args:
        logits: [n] điểm thô.
        y: [n] nhãn 0/1.
        label_mask: [n] 1 ở residue có nhãn.
        graph_id: [n] kháng nguyên nào chứa residue này.
        margin: lề cộng vào, 0 là chuẩn.
        max_pairs_per_graph: chặn an toàn; vượt thì lấy mẫu con ngẫu nhiên các âm.

    Returns:
        vô hướng. Bằng 0 nếu không kháng nguyên nào có cả dương và âm.
    """
    valid = label_mask > 0.5
    terms = []
    for g in torch.unique(graph_id):
        sel = valid & (graph_id == g)
        if not bool(sel.any()):
            continue
        s = logits[sel]
        t = y[sel] > 0.5
        pos, neg = s[t], s[~t]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        if pos.numel() * neg.numel() > max_pairs_per_graph:
            keep = max(1, max_pairs_per_graph // int(pos.numel()))
            idx = torch.randperm(neg.numel(), device=neg.device)[:keep]
            neg = neg[idx]
        diff = pos.unsqueeze(1) - neg.unsqueeze(0) - margin
        terms.append(torch.nn.functional.softplus(-diff).mean())
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    batch,
    loss_cfg: Dict[str, float],
    ortho_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    mask = batch.label_mask.float()
    kind = str(loss_cfg.get("type", "focal"))
    if kind == "focal":
        main = masked_focal(
            outputs["logits"], batch.y, mask,
            gamma=float(loss_cfg.get("gamma", 2.0)),
            pos_weight=float(loss_cfg.get("pos_weight", 1.0)),
        )
    elif kind == "bce":
        main = masked_bce(
            outputs["logits"], batch.y, mask, pos_weight=float(loss_cfg.get("pos_weight", 1.0))
        )
    else:
        raise ValueError(f"loss.type phải là focal hoặc bce, nhận {kind!r}")

    total = main
    parts = {"main": main.detach()}

    # --- xếp hạng TRONG từng kháng nguyên. Cộng thêm vào BCE chứ không thay thế:
    # vẫn cần xác suất có nghĩa để chọn ngưỡng, mà mất mát xếp hạng thuần thì bất
    # biến với dịch chuyển nên không hiệu chuẩn được.
    w_rank = float(loss_cfg.get("rank_weight", 0.0))
    if w_rank > 0.0:
        rk = within_antigen_rank(
            outputs["logits"], batch.y, batch.label_mask, batch.graph_id,
            margin=float(loss_cfg.get("rank_margin", 0.0)),
        )
        total = total + w_rank * rk
        parts["rank"] = rk.detach()
    if ortho_weight > 0.0 and "g_features" in outputs and "seq_features" in outputs:
        pen = orthogonality_penalty(outputs["g_features"], outputs["seq_features"])
        total = total + ortho_weight * pen
        parts["ortho"] = pen.detach()

    # --- số hạng mức VÙNG, chỉ bật khi mô hình có RegionHead.
    # Trọng số CỐ ĐỊNH, không dùng GradNorm: RoBep dùng GradNorm và nó là một biến
    # khó kiểm soát — khi kết quả đổi thì không biết do kiến trúc hay do cân loss.
    w_con = float(loss_cfg.get("contrastive_weight", 0.0))
    w_cen = float(loss_cfg.get("center_weight", 0.0))
    if w_con > 0.0 and "z" in outputs:
        con = region_contrastive(
            outputs["z"], batch.component_id, batch.graph_id,
            batch.label_mask, outputs["inv_temperature"],
        )
        total = total + w_con * con
        parts["contrastive"] = con.detach()
    if w_cen > 0.0 and "center_logits" in outputs:
        cen = center_bce(
            outputs["center_logits"], batch.component_id, batch.graph_id,
            batch.label_mask, getattr(batch, "coords", None),
        )
        total = total + w_cen * cen
        parts["center"] = cen.detach()

    parts["total"] = total
    return parts
