"""Vòng huấn luyện một mô hình trên một fold."""
from __future__ import annotations

import copy
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import EpitopeDataset, collate
from ..data.robep_io import RobepIndex
from ..eval.metrics import best_threshold, compute_metrics, per_antigen_precision_at_k
from ..models import build_model
from .losses import compute_loss

logger = logging.getLogger("epicover.train")


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def needs_embedding(cfg: Dict[str, Any]) -> bool:
    """geom_only không đọc embedding; đỡ cả I/O lẫn chỗ nhớ."""
    if cfg["model"]["arch"] == "geom_only":
        return bool(cfg["model"]["g"].get("use_sequence_embedding", False))
    return True


def make_loader(
    names: Sequence[str],
    index: RobepIndex,
    cfg: Dict[str, Any],
    shuffle: bool,
    structures: Optional[Dict[str, Any]] = None,
) -> DataLoader:
    dataset = EpitopeDataset(
        names, index, cfg, need_embedding=needs_embedding(cfg), structures=structures
    )
    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))
    return DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_antigens"]),
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        generator=generator,
        drop_last=False,
    )


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả (y, p, nhóm) chỉ trên các residue có nhãn."""
    model.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    gs: List[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        mask = batch.label_mask.cpu().numpy().astype(bool)
        prob = torch.sigmoid(out["logits"]).cpu().numpy()
        y = batch.y.cpu().numpy()
        graph_id = batch.graph_id.cpu().numpy()
        names = np.array(batch.names)[graph_id]
        ys.append(y[mask])
        ps.append(prob[mask])
        gs.append(names[mask])
    if not ys:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)


def _lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_model(
    cfg: Dict[str, Any],
    train_names: Sequence[str],
    val_names: Sequence[str],
    index: RobepIndex,
    device: torch.device,
    f_seq_state: Optional[Dict[str, torch.Tensor]] = None,
    structures: Optional[Dict[str, Any]] = None,
    tag: str = "",
) -> Dict[str, Any]:
    """Huấn luyện một mô hình; chọn checkpoint theo AP trên tập val.

    Nếu `f_seq_state` được truyền và chế độ là `residual`, trọng số đó được nạp
    vào f_seq rồi đóng băng. Đây là giai đoạn 2.
    """
    model = build_model(cfg).to(device)
    if f_seq_state is not None:
        if model.f_seq is None:
            raise ValueError("cấu hình không có f_seq nhưng lại nhận trọng số f_seq")
        model.f_seq.load_state_dict(f_seq_state)
    if cfg["model"]["arch"] == "residual":
        model.freeze_f_seq()

    params = model.trainable_parameters()
    if not params:
        raise ValueError("không có tham số nào huấn luyện được")
    optimizer = torch.optim.AdamW(
        params, lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"])
    )

    train_loader = make_loader(train_names, index, cfg, shuffle=True, structures=structures)
    val_loader = make_loader(val_names, index, cfg, shuffle=False, structures=structures)

    max_epochs = int(cfg["train"]["max_epochs"])
    total_steps = max(len(train_loader) * max_epochs, 1)
    warmup = int(total_steps * float(cfg["train"]["warmup_frac"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_lambda(s, total_steps, warmup)
    )
    ortho_weight = float(cfg["model"]["g"].get("orthogonality_weight", 0.0)) if model.g else 0.0

    history: List[Dict[str, float]] = []
    # Tiêu chí chọn checkpoint. "ap" là mặc định và là hành vi cũ.
    # "prec_at_k_median" chọn theo precision@k TRUNG VỊ từng kháng nguyên — xem
    # `per_antigen_precision_at_k` về lý do: AP gộp chủ yếu thưởng phần
    # liên-kháng-nguyên, nên nó chọn ra model giỏi đúng phần không ai cần.
    select = str(cfg["train"].get("select_metric", "ap"))
    if select not in ("ap", "prec_at_k_median"):
        raise ValueError(f'train.select_metric phải là "ap" hoặc "prec_at_k_median", nhận {select!r}')
    best_ap = -np.inf
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = -1
    patience = int(cfg["train"]["patience"])
    step = 0

    for epoch in range(max_epochs):
        model.train()
        started = time.time()
        losses: List[float] = []
        for batch in train_loader:
            batch = batch.to(device)
            out = model(batch)
            parts = compute_loss(out, batch, cfg["loss"], ortho_weight)
            optimizer.zero_grad(set_to_none=True)
            parts["total"].backward()
            if float(cfg["train"]["grad_clip"]) > 0:
                torch.nn.utils.clip_grad_norm_(params, float(cfg["train"]["grad_clip"]))
            optimizer.step()
            scheduler.step()
            losses.append(float(parts["total"].detach()))
            step += 1

        y_val, p_val, g_val = predict(model, val_loader, device)
        val_metrics = compute_metrics(y_val, p_val, 0.5)
        pk = per_antigen_precision_at_k(y_val, p_val, g_val)
        score = val_metrics["ap"] if select == "ap" else pk["median"]
        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "val_ap": val_metrics["ap"],
            "val_auprc": val_metrics["auprc"],
            "val_prec_at_k_median": pk["median"],
            "val_prec_at_k_mean": pk["mean"],
            "seconds": time.time() - started,
        }
        history.append(record)
        logger.info(
            "%s epoch %d/%d loss %.4f val_ap %.4f prec@k %.4f (%.1fs)",
            tag, epoch + 1, max_epochs, record["loss"], record["val_ap"],
            record["val_prec_at_k_median"], record["seconds"],
        )

        if not math.isnan(score) and score > best_ap:
            best_ap = score
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_epoch = epoch
        elif patience > 0 and epoch - best_epoch >= patience:
            logger.info("%s dừng sớm ở epoch %d (tốt nhất %d)", tag, epoch + 1, best_epoch + 1)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, p_val, _ = predict(model, val_loader, device)
    threshold = best_threshold(y_val, p_val, objective="mcc")

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "val_ap": float(compute_metrics(y_val, p_val, 0.5)["ap"]),
        "val_select_score": float(best_ap),
        "select_metric": select,
        "threshold": float(threshold),
        "state_dict": best_state,
    }


def save_checkpoint(path: str | Path, cfg: Dict[str, Any], result: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": dict(cfg),
            "state_dict": result["state_dict"],
            "threshold": result["threshold"],
            "val_ap": result["val_ap"],
            "history": result["history"],
        },
        path,
    )
