"""Đọc dữ liệu theo đúng định dạng RoBep (không chuyển đổi gì).

Bốn tệp trong `robep_dir`:
  antigen_metadata.csv : antigen_chain, antibody_chains, epitopes, Resolution, pdb_id, year, species, species_class
  epitopes.csv         : antigen_name, sequence, binary_label   (nhãn hợp qua các cấu trúc cùng cụm)
  clusters.csv         : representative, member (chuỗi repr của list python), cluster_size
  data_splits.json     : {"train": [[pdb, chain], ...], "test": [...]}
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "normalize_name",
    "AntigenRecord",
    "RobepIndex",
    "load_robep_index",
    "cluster_kfold",
]


def normalize_name(raw: object) -> str:
    """Chuẩn hoá id kháng nguyên về dạng `7wn2_A`: mã PDB chữ thường, chuỗi chữ hoa.

    Bốn tệp của RoBep không viết hoa thống nhất (metadata `7WN2_A`, epitopes `7wn2_A`),
    nên mọi khoá đều đi qua hàm này.
    """
    text = str(raw).strip()
    pdb, _, chain = text.partition("_")
    return f"{pdb.lower()}_{chain.upper()}"


@dataclass
class AntigenRecord:
    """Một chuỗi kháng nguyên: id, trình tự công bố, nhãn nhị phân, chuỗi kháng thể cần loại."""

    antigen_name: str              # dạng '7wn2_a' (chữ thường), khoá của epitopes.csv
    pdb_id: str
    chain_id: str
    sequence: str
    label: np.ndarray              # [L] int8, cùng chiều dài với sequence
    antibody_chains: List[str] = field(default_factory=list)
    epitope_resseq: List[int] = field(default_factory=list)  # số residue trong tệp PDB, từ metadata
    cluster: str = ""

    @property
    def n_positive(self) -> int:
        return int(self.label.sum())


def _parse_epitope_field(raw: object) -> List[int]:
    """'45_TYR, 49_LEU' -> [45, 49]. Số này là resseq trong tệp PDB, không phải chỉ số trình tự."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    out: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        head = token.split("_")[0]
        try:
            out.append(int(head))
        except ValueError:
            continue
    return out


def _parse_antibody_chains(raw: object) -> List[str]:
    """'7WN2_C_light+7WN2_B_heavy' -> ['C', 'B']."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    chains: List[str] = []
    for part in raw.split("+"):
        bits = part.strip().split("_")
        if len(bits) >= 2 and bits[1]:
            chains.append(bits[1])
    return chains


@dataclass
class RobepIndex:
    records: Dict[str, AntigenRecord]
    splits: Dict[str, List[str]]
    member_to_cluster: Dict[str, str]
    cluster_to_members: Dict[str, List[str]]

    def names(self, split: str | None = None) -> List[str]:
        if split is None:
            return sorted(self.records)
        return [n for n in self.splits.get(split, []) if n in self.records]


def load_robep_index(robep_dir: str | Path) -> RobepIndex:
    """Nạp bốn tệp và ghép thành chỉ mục theo antigen_name chữ thường."""
    root = Path(robep_dir)
    meta = pd.read_csv(root / "antigen_metadata.csv")
    epi = pd.read_csv(root / "epitopes.csv", dtype={"antigen_name": str, "sequence": str, "binary_label": str})
    clusters = pd.read_csv(root / "clusters.csv")

    member_to_cluster: Dict[str, str] = {}
    cluster_to_members: Dict[str, List[str]] = {}
    for _, row in clusters.iterrows():
        try:
            members = [normalize_name(m) for m in ast.literal_eval(str(row["member"]))]
        except (ValueError, SyntaxError):
            members = [normalize_name(row["member"])]
        rep = normalize_name(row["representative"])
        cluster_to_members[rep] = members
        for m in members:
            member_to_cluster[m] = rep

    # metadata có nhiều dòng cho một kháng nguyên (một dòng mỗi Fv) -> gộp
    ab_chains: Dict[str, List[str]] = {}
    epi_resseq: Dict[str, List[int]] = {}
    for _, row in meta.iterrows():
        name = normalize_name(row["antigen_chain"])
        ab_chains.setdefault(name, [])
        for chain in _parse_antibody_chains(row.get("antibody_chains")):
            if chain not in ab_chains[name]:
                ab_chains[name].append(chain)
        epi_resseq.setdefault(name, [])
        for res in _parse_epitope_field(row.get("epitopes")):
            if res not in epi_resseq[name]:
                epi_resseq[name].append(res)

    records: Dict[str, AntigenRecord] = {}
    for _, row in epi.iterrows():
        name = normalize_name(row["antigen_name"])
        sequence = str(row["sequence"])
        label_raw = str(row["binary_label"])
        # pandas có thể đọc nhãn thành số và mất số 0 ở đầu -> đệm lại bên trái
        if len(label_raw) < len(sequence) and set(label_raw) <= {"0", "1"}:
            label_raw = label_raw.zfill(len(sequence))
        if len(label_raw) != len(sequence):
            raise ValueError(
                f"{name}: nhãn dài {len(label_raw)} nhưng trình tự dài {len(sequence)}"
            )
        label = np.frombuffer(label_raw.encode(), dtype=np.uint8) - ord("0")
        pdb_id, _, chain_id = name.partition("_")
        records[name] = AntigenRecord(
            antigen_name=name,
            pdb_id=pdb_id,
            chain_id=chain_id,
            sequence=sequence,
            label=label.astype(np.int8).copy(),
            antibody_chains=ab_chains.get(name, []),
            epitope_resseq=sorted(epi_resseq.get(name, [])),
            cluster=member_to_cluster.get(name, name),
        )

    with open(root / "data_splits.json", "r", encoding="utf-8") as handle:
        raw_splits = json.load(handle)
    splits = {
        key: [normalize_name(f"{pdb}_{chain}") for pdb, chain in value]
        for key, value in raw_splits.items()
    }

    return RobepIndex(
        records=records,
        splits=splits,
        member_to_cluster=member_to_cluster,
        cluster_to_members=cluster_to_members,
    )


def cluster_kfold(
    names: Sequence[str],
    member_to_cluster: Dict[str, str],
    n_splits: int = 5,
    seed: int = 0,
) -> List[Tuple[List[str], List[str]]]:
    """K-fold theo CỤM, không theo kháng nguyên: không cụm nào bắc qua hai fold.

    Trả về danh sách (train_names, test_names). Cân bằng kích thước fold bằng cách
    rải cụm lớn trước (greedy), để các fold có số kháng nguyên gần nhau.
    """
    buckets: Dict[str, List[str]] = {}
    for name in names:
        buckets.setdefault(member_to_cluster.get(name, name), []).append(name)

    rng = np.random.default_rng(seed)
    cluster_ids = sorted(buckets)
    rng.shuffle(cluster_ids)
    cluster_ids.sort(key=lambda c: -len(buckets[c]))

    folds: List[List[str]] = [[] for _ in range(n_splits)]
    for cid in cluster_ids:
        target = min(range(n_splits), key=lambda i: len(folds[i]))
        folds[target].extend(sorted(buckets[cid]))

    out: List[Tuple[List[str], List[str]]] = []
    for i in range(n_splits):
        test = sorted(folds[i])
        train = sorted(n for j in range(n_splits) if j != i for n in folds[j])
        out.append((train, test))
    return out
