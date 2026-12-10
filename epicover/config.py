"""Cấu hình: nạp YAML, hợp nhất với mặc định, ghi đè từ dòng lệnh."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

DEFAULTS: Dict[str, Any] = {
    "seed": 0,
    "run_name": "run",
    "out_dir": "runs",
    "device": "auto",  # auto | cpu | cuda
    "data": {
        "robep_dir": "data/robep",          # antigen_metadata.csv, epitopes.csv, clusters.csv, data_splits.json
        "pdb_dir": "data/pdb",              # {pdb_id}.pdb hoặc {pdb_id}.cif
        "emb_dir": "data/embeddings",       # {antigen}.npy do scripts/precompute_embeddings.py sinh
        "cache_dir": "cache",
        "embedding": "esmc-6b",             # nhãn thư mục/kiểm chiều; xem scripts/precompute_embeddings.py
        "embedding_dim": 2560,
        "rsa_threshold": 0.20,              # ngưỡng chọn residue bề mặt (RoBep: mã 0.25, bài 0.20)
        "surface_only": True,
        "max_residues": 2000,
        "exclude_antibody_chains": True,    # BẮT BUỘC: SASA phức hợp không được tính kèm kháng thể
        "msa_dir": None,                    # a3m/fasta cho kênh bảo tồn (chưa có dữ liệu)
        "num_workers": 0,
    },
    "graph": {
        "mode": "knn",       # knn | radius
        "k": 16,
        "radius": 10.0,
        "num_rbf": 32,
        "rbf_dmax": 32.0,    # phủ hết dải thật — KHÔNG chặn ở 10 A
        "rbf_dmin": 0.0,
        "use_local_frame": True,
        "seq_sep_dim": 8,
    },
    "labels": {
        "mode": "binary",            # binary | components
        "component_distance": 8.0,   # A, tách thành phần liên thông trên residue dương
        "min_component_size": 5,
    },
    "channels": {
        # Kênh cho nhánh hình học g. Chỉ các kênh ở đây đi vào g.
        "enabled": ["residue_onehot", "rsa", "surface_geometry"],
        "options": {},
    },
    "model": {
        "arch": "residual",          # seq_only | geom_only | residual
        "f_seq": {
            "type": "mlp",           # mlp | conv1d
            "hidden": 512,
            "layers": 2,
            "dropout": 0.2,
            "kernel_size": 5,
        },
        "g": {
            "hidden": 128,
            "layers": 3,
            "dropout": 0.1,
            "edge_hidden": 64,
            "zero_init_output": True,
            "use_sequence_embedding": False,   # mặc định TẮT: g không được thấy embedding
            "orthogonality_weight": 0.0,       # chỉ dùng khi use_sequence_embedding=True
        },
        "f_seq_checkpoint": None,    # bắt buộc cho arch=residual
    },
    "loss": {
        "type": "focal",     # bce | focal
        "pos_weight": 8.0,
        "gamma": 2.0,
    },
    "train": {
        "max_epochs": 40,
        "lr": 3e-4,
        "weight_decay": 1e-2,
        "grad_clip": 1.0,
        "batch_antigens": 4,
        "warmup_frac": 0.05,
        "patience": 10,
        "val_frac": 0.15,
        "amp": False,
        "log_every": 20,
    },
    "eval": {
        "split_mode": "cluster_kfold",   # cluster_kfold | official
        "n_splits": 5,
        "bootstrap": 1000,
        "bootstrap_unit": "antigen",     # antigen | residue
        "ci": 0.95,
    },
}


class Config(dict):
    """dict truy cập bằng dấu chấm, lồng nhau."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _coerce(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Ghi đè kiểu `a.b.c=value`; value đọc bằng JSON (null/true/1.5/[1,2])."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Ghi đè phải có dạng khoa=giá_trị, nhận: {item!r}")
        path, raw = item.split("=", 1)
        node = out
        keys: List[str] = path.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = _coerce(raw)
    return out


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, "r", encoding="utf-8") as handle:
            user = yaml.safe_load(handle) or {}
        if "_base_" in user:
            base_path = (Path(path).parent / user.pop("_base_")).resolve()
            with open(base_path, "r", encoding="utf-8") as handle:
                cfg = _deep_merge(cfg, yaml.safe_load(handle) or {})
        cfg = _deep_merge(cfg, user)
    cfg = apply_overrides(cfg, overrides)
    return Config(cfg)


def dump_config(cfg: Dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(cfg), handle, sort_keys=True, allow_unicode=True)
