"""Đọc cấu trúc, tính RSA, ánh xạ nhãn, và lưu cache mỗi kháng nguyên một tệp npz.

Quy tắc quan trọng: khi tính độ lộ "trong phức hợp", các chuỗi KHÁNG THỂ bị loại bỏ.
Nếu không loại, độ lộ đã mã hoá sẵn vị trí kháng thể và toàn bộ bài toán bị rò nhãn.
"""
from __future__ import annotations

import gzip
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .robep_io import AntigenRecord

logger = logging.getLogger("epicover.structure")

THREE_TO_ONE: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "C", "MSE": "M", "PYL": "K",
}

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# Diện tích tiếp cận tối đa lý thuyết (Tien et al. 2013, PLoS ONE 8:e80635).
MAX_ASA: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "Q": 225.0,
    "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0, "X": 200.0,
}

# Điện tích hình thức ở pH 7, dùng cho kênh tĩnh điện thô.
FORMAL_CHARGE: Dict[str, float] = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
}

# Thang kỵ nước Kyte-Doolittle, đã chuẩn hoá về [-1, 1].
KD_HYDROPATHY: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2, "X": 0.0,
}


@dataclass
class StructureData:
    """Dữ liệu cấu trúc đã tiền xử lý của một chuỗi kháng nguyên."""

    antigen_name: str
    resseq: np.ndarray            # [n] int, số residue trong tệp PDB
    icode: np.ndarray             # [n] '<U1', mã chèn
    seq: str                      # [n] một chữ cái mỗi residue, theo cấu trúc
    coords_bb: np.ndarray         # [n, 4, 3] N, CA, C, O (nan nếu thiếu)
    coords_cb: np.ndarray         # [n, 3] CB thật hoặc CB giả (từ N, CA, C)
    rsa_chain: np.ndarray         # [n] độ lộ tương đối khi chỉ có chuỗi này
    rsa_context: np.ndarray       # [n] độ lộ tương đối trong bối cảnh đa chuỗi (ĐÃ loại kháng thể)
    label: np.ndarray             # [n] int8: 0/1, -1 nếu không ánh xạ được nhãn
    seq_index: np.ndarray         # [n] int, chỉ số trong trình tự công bố (-1 nếu không khớp)
    context_chains: List[str]     # các chuỗi không phải kháng thể đã đưa vào bối cảnh
    antibody_chains: List[str]

    @property
    def n_res(self) -> int:
        return len(self.resseq)

    @property
    def coords_ca(self) -> np.ndarray:
        return self.coords_bb[:, 1, :]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            antigen_name=self.antigen_name,
            resseq=self.resseq,
            icode=self.icode,
            seq=np.array(self.seq),
            coords_bb=self.coords_bb.astype(np.float32),
            coords_cb=self.coords_cb.astype(np.float32),
            rsa_chain=self.rsa_chain.astype(np.float32),
            rsa_context=self.rsa_context.astype(np.float32),
            label=self.label.astype(np.int8),
            seq_index=self.seq_index.astype(np.int32),
            context_chains=np.array(self.context_chains, dtype=object),
            antibody_chains=np.array(self.antibody_chains, dtype=object),
        )

    @staticmethod
    def load(path: str | Path) -> "StructureData":
        data = np.load(path, allow_pickle=True)
        return StructureData(
            antigen_name=str(data["antigen_name"]),
            resseq=data["resseq"],
            icode=data["icode"],
            seq=str(data["seq"]),
            coords_bb=data["coords_bb"].astype(np.float64),
            coords_cb=data["coords_cb"].astype(np.float64),
            rsa_chain=data["rsa_chain"].astype(np.float64),
            rsa_context=data["rsa_context"].astype(np.float64),
            label=data["label"],
            seq_index=data["seq_index"],
            context_chains=[str(c) for c in data["context_chains"].tolist()],
            antibody_chains=[str(c) for c in data["antibody_chains"].tolist()],
        )


def _open_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8", errors="replace")


def find_structure_file(pdb_dir: str | Path, pdb_id: str) -> Path:
    """Tìm tệp cấu trúc theo mã PDB, thử các đuôi thường gặp."""
    root = Path(pdb_dir)
    candidates = [
        f"{pdb_id}.pdb", f"{pdb_id}.pdb.gz", f"{pdb_id}.cif", f"{pdb_id}.cif.gz",
        f"{pdb_id.upper()}.pdb", f"pdb{pdb_id}.ent", f"pdb{pdb_id}.ent.gz",
    ]
    for name in candidates:
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Không thấy cấu trúc cho {pdb_id} trong {root} (đã thử: {', '.join(candidates)})"
    )


def _parse_model(path: Path):
    from Bio.PDB import MMCIFParser, PDBParser

    is_cif = ".cif" in path.name
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    with _open_maybe_gz(path) as handle:
        structure = parser.get_structure("s", handle)
    return next(structure.get_models())


def _residue_list(chain) -> List:
    out = []
    for res in chain:
        if res.id[0] != " ":
            continue  # bỏ hetero và nước
        if res.get_resname().strip() not in THREE_TO_ONE:
            continue
        if "CA" not in res:
            continue
        out.append(res)
    return out


def _pseudo_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """CB giả theo công thức hình học chuẩn (dùng khi residue là GLY hoặc thiếu CB)."""
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def _backbone_arrays(residues: Sequence) -> Tuple[np.ndarray, np.ndarray, str]:
    n_res = len(residues)
    bb = np.full((n_res, 4, 3), np.nan)
    cb = np.full((n_res, 3), np.nan)
    letters: List[str] = []
    for i, res in enumerate(residues):
        letters.append(THREE_TO_ONE.get(res.get_resname().strip(), "X"))
        for j, atom in enumerate(("N", "CA", "C", "O")):
            if atom in res:
                bb[i, j] = res[atom].get_coord()
        if "CB" in res:
            cb[i] = res["CB"].get_coord()
        elif not np.isnan(bb[i, [0, 1, 2]]).any():
            cb[i] = _pseudo_cb(bb[i, 0], bb[i, 1], bb[i, 2])
        else:
            cb[i] = bb[i, 1]
    # residue thiếu CA đã bị loại; vá nốt các toạ độ trống bằng CA
    nan_bb = np.isnan(bb)
    if nan_bb.any():
        ca = bb[:, 1, :]
        for j in range(4):
            mask = np.isnan(bb[:, j, :]).any(axis=1)
            bb[mask, j, :] = ca[mask]
    return bb, cb, "".join(letters)


def _per_residue_sasa(model, chain_ids: Sequence[str]) -> Dict[Tuple[str, Tuple], float]:
    """SASA từng residue, tính trên đúng tập chuỗi được chỉ định."""
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model

    sub = Structure("sub")
    sub_model = Model(0)
    sub.add(sub_model)
    wanted = set(chain_ids)
    for chain in model:
        if chain.id in wanted:
            sub_model.add(chain.copy())
    ShrakeRupley(probe_radius=1.40, n_points=100).compute(sub_model, level="R")
    out: Dict[Tuple[str, Tuple], float] = {}
    for chain in sub_model:
        for res in chain:
            out[(chain.id, res.id)] = float(getattr(res, "sasa", 0.0))
    return out


def align_labels(
    struct_seq: str,
    ref_seq: str,
    ref_label: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Căn trình tự cấu trúc với trình tự công bố rồi chuyển nhãn sang cấu trúc.

    Dùng căn chỉnh toàn cục BLOSUM62 thay vì dò offset, vì các chuỗi trong cấu trúc
    thường thiếu đoạn ở giữa (vòng không thấy mật độ).

    Returns:
        label_struct [n] int8 (-1 nếu không khớp cột nào),
        seq_index [n] int (chỉ số trong ref_seq, -1 nếu không khớp),
        tỉ lệ đồng nhất của phần căn được.
    """
    from Bio import Align
    from Bio.Align import substitution_matrices

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    aligner.end_gap_score = 0.0

    safe_struct = struct_seq.replace("X", "A") or "A"
    safe_ref = ref_seq.replace("X", "A") or "A"
    alignment = aligner.align(safe_struct, safe_ref)[0]

    label_struct = np.full(len(struct_seq), -1, dtype=np.int8)
    seq_index = np.full(len(struct_seq), -1, dtype=np.int64)
    matched = 0
    total = 0
    for (s0, s1), (r0, r1) in zip(alignment.aligned[0], alignment.aligned[1]):
        for offset in range(s1 - s0):
            si, ri = s0 + offset, r0 + offset
            seq_index[si] = ri
            label_struct[si] = int(ref_label[ri])
            total += 1
            matched += int(struct_seq[si] == ref_seq[ri])
    identity = matched / total if total else 0.0
    return label_struct, seq_index, identity


def build_structure_data(
    record: AntigenRecord,
    pdb_dir: str | Path,
    exclude_antibody_chains: bool = True,
    min_identity: float = 0.8,
) -> StructureData:
    """Dựng `StructureData` cho một kháng nguyên từ tệp PDB/mmCIF."""
    path = find_structure_file(pdb_dir, record.pdb_id)
    model = _parse_model(path)
    chain_ids = [c.id for c in model]
    if record.chain_id not in chain_ids:
        raise KeyError(f"{record.antigen_name}: không có chuỗi {record.chain_id} trong {path.name}")

    residues = _residue_list(model[record.chain_id])
    if not residues:
        raise ValueError(f"{record.antigen_name}: chuỗi {record.chain_id} không có residue chuẩn nào")

    coords_bb, coords_cb, struct_seq = _backbone_arrays(residues)
    resseq = np.array([res.id[1] for res in residues], dtype=np.int64)
    icode = np.array([res.id[2] if res.id[2].strip() else " " for res in residues], dtype="<U1")

    antibody = set(record.antibody_chains) if exclude_antibody_chains else set()
    context_chains = [c for c in chain_ids if c not in antibody]
    if not exclude_antibody_chains:
        logger.warning(
            "%s: exclude_antibody_chains=False -> RSA bối cảnh có kháng thể, RÒ NHÃN.",
            record.antigen_name,
        )

    sasa_alone = _per_residue_sasa(model, [record.chain_id])
    sasa_context = _per_residue_sasa(model, context_chains)

    rsa_chain = np.zeros(len(residues))
    rsa_context = np.zeros(len(residues))
    for i, res in enumerate(residues):
        key = (record.chain_id, res.id)
        ref = MAX_ASA.get(struct_seq[i], 200.0)
        rsa_chain[i] = sasa_alone.get(key, 0.0) / ref
        rsa_context[i] = sasa_context.get(key, sasa_alone.get(key, 0.0)) / ref

    label, seq_index, identity = align_labels(struct_seq, record.sequence, record.label)
    if identity < min_identity:
        logger.warning(
            "%s: căn trình tự chỉ đồng nhất %.2f (<%.2f), nhãn có thể lệch.",
            record.antigen_name, identity, min_identity,
        )

    return StructureData(
        antigen_name=record.antigen_name,
        resseq=resseq,
        icode=icode,
        seq=struct_seq,
        coords_bb=coords_bb,
        coords_cb=coords_cb,
        rsa_chain=rsa_chain,
        rsa_context=rsa_context,
        label=label,
        seq_index=seq_index,
        context_chains=context_chains,
        antibody_chains=list(record.antibody_chains),
    )


def get_or_build(
    record: AntigenRecord,
    pdb_dir: str | Path,
    cache_dir: str | Path,
    exclude_antibody_chains: bool = True,
    rebuild: bool = False,
) -> StructureData:
    """Đọc cache nếu có, nếu không thì dựng và ghi cache."""
    cache_path = Path(cache_dir) / "struct" / f"{record.antigen_name}.npz"
    if cache_path.exists() and not rebuild:
        return StructureData.load(cache_path)
    data = build_structure_data(record, pdb_dir, exclude_antibody_chains)
    data.save(cache_path)
    return data
