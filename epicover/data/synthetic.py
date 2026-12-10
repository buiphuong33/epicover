"""Kháng nguyên tổng hợp, để chạy test và smoke test mà không cần tệp PDB.

Dùng cho CẤU TRÚC đường ống, KHÔNG dùng để đo hiệu năng. Nhãn ở đây là nhiễu có
cấu trúc, nên mọi con số AP/MCC chạy trên dữ liệu này là vô nghĩa.

Hai điều kiện mà dữ liệu giả phải thoả, nếu không các bài test sẽ báo hỏng oan:

1. **Backbone KHÔNG thẳng hàng.** Nếu N, CA, C thẳng hàng thì hệ quy chiếu cục bộ
   (`graph.local_frames`) và góc xoắn khung chính suy biến: `u2 = v2 - (v2.e1)e1`
   thành véctơ 0 và `arctan2(0, 0)` cho giá trị tuỳ ý. Ở đây N và C được đặt lệch
   khỏi trục CA-CA bằng hai véctơ không cùng phương, nên mọi hệ quy chiếu đều
   đủ điều kiện.
2. **Toạ độ float64.** Đặc trưng cạnh tính ở float32 chỉ bất biến với phép quay
   tới cỡ 1e-6, sát ngưỡng 1e-5 của bài test. Ở float64 là cỡ 1e-12.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .robep_io import AntigenRecord, RobepIndex
from .structure import AA_ALPHABET, StructureData

__all__ = [
    "random_rotation",
    "rotate_structure",
    "synthetic_structure",
    "synthetic_index",
]


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Một phép quay thật trong SO(3): trực giao VÀ `det = +1`.

    Cách dựng: QR trên ma trận Gauss, rồi đổi dấu MỘT cột nếu `det < 0`. Đổi dấu
    một cột làm `det` đổi dấu đúng một lần, nên kết quả luôn thuộc SO(3) ở mọi
    số chiều. Hàm tự khẳng định `det = +1` để bài test không bao giờ chạy trên
    một phản xạ.

    GHI CHÚ ĐÃ ĐO LẠI — cách thường bị gọi là sai:

        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        R *= np.sign(np.linalg.det(R))

    Dòng này THỰC RA ĐÚNG ở 3 chiều, trái với ghi chú cũ trong dự án. Đúng là
    `det(-R) = (-1)^3 det(R) = -det(R)`, nhưng khi `det(R) = -1` thì đổi dấu
    đưa nó về `+1`, tức một phép quay thật. Đo 2.000 lần: 0 lần cho `det < 0`
    (xem `tests/test_rotation_invariance.py::test_whole_matrix_sign_flip_is_valid_in_3d`).

    Nó chỉ sai ở SỐ CHIỀU CHẴN: với ma trận 4x4, `det(-R) = det(R)`, nên phép
    đổi dấu không sửa được gì — đo 500 lần thì 500 lần `det = -1`.

    Vì vậy nguyên nhân thật của các sai số 0,046 và 0,29 đã gặp trước đây KHÔNG
    phải phép sinh ma trận, mà là hai bẫy còn lại: backbone thẳng hàng làm góc
    xoắn suy biến, và `coords_bb_override` chỉ xoay một nửa dữ liệu
    (`coords_cb` không được xoay). Cả hai đều đã được đón bằng test.
    """
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] = -matrix[:, 0]      # MỘT cột, không phải cả ma trận
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1e-10), "không phải SO(3)"
    return np.ascontiguousarray(matrix, dtype=np.float64)


def rotate_structure(
    struct: StructureData, rotation: np.ndarray, translation: Optional[np.ndarray] = None
) -> StructureData:
    """Quay và dịch TOÀN BỘ toạ độ của một `StructureData`.

    Phải xoay cả `coords_bb` và `coords_cb`: vài kênh (`glycan_sequon`, hướng CB
    trong `surface_geometry`) đọc thẳng `struct.coords_cb`, nên nếu chỉ truyền
    `featurize(coords_bb_override=...)` thì dữ liệu bị xoay một nửa và bài test
    bất biến sẽ báo hỏng dù mô hình đúng.
    """
    import dataclasses

    translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    coords_bb = struct.coords_bb @ rot.T + translation
    coords_cb = struct.coords_cb @ rot.T + translation
    return dataclasses.replace(struct, coords_bb=coords_bb, coords_cb=coords_cb)


def _backbone_from_ca(ca: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Dựng N, CA, C, O và CB quanh một chuỗi CA, bảo đảm KHÔNG thẳng hàng."""
    n_res = len(ca)
    # trục dọc chuỗi, và hai trục vuông góc với nó -> N và C không cùng phương
    tangent = np.gradient(ca, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
    helper = rng.normal(size=(n_res, 3))
    perp1 = helper - (helper * tangent).sum(1, keepdims=True) * tangent
    perp1 /= np.linalg.norm(perp1, axis=1, keepdims=True) + 1e-12
    perp2 = np.cross(tangent, perp1)

    n_atom = ca - 1.46 * tangent + 0.52 * perp1
    c_atom = ca + 1.52 * tangent + 0.48 * perp2
    o_atom = c_atom + 1.23 * perp1
    coords_bb = np.stack([n_atom, ca, c_atom, o_atom], axis=1)
    coords_cb = ca + 1.53 * (0.6 * perp1 + 0.8 * perp2)
    return np.ascontiguousarray(coords_bb, np.float64), np.ascontiguousarray(coords_cb, np.float64)


def synthetic_structure(
    name: str = "0aaa_A",
    n_res: int = 60,
    seed: int = 0,
    unmapped: int = 3,
    positive_frac: float = 0.15,
) -> Tuple[AntigenRecord, StructureData]:
    """Một kháng nguyên giả: `AntigenRecord` + `StructureData` đã khớp nhau.

    Args:
        n_res: số residue.
        unmapped: bao nhiêu residue mang `label = -1` (nhãn không căn được).
        positive_frac: tỉ lệ residue dương, gom thành một mảng liền kề trong
            không gian để nhãn có cấu trúc hình học chứ không rải rác.
    """
    rng = np.random.default_rng(seed)

    # bước đi ngẫu nhiên có hướng -> chuỗi gập lại, mật độ láng giềng giống thật hơn
    steps = rng.normal(scale=1.0, size=(n_res, 3))
    steps += np.array([3.2, 0.0, 0.0])
    ca = np.cumsum(steps, axis=0)
    ca += 0.8 * np.stack(
        [np.sin(np.arange(n_res) / 3.0), np.cos(np.arange(n_res) / 3.0), np.zeros(n_res)], axis=1
    )
    coords_bb, coords_cb = _backbone_from_ca(ca, rng)

    seq = "".join(AA_ALPHABET[i] for i in rng.integers(0, 20, size=n_res))
    # resseq có một khoảng trống, như cấu trúc thật thiếu một vòng
    resseq = np.arange(1, n_res + 1, dtype=np.int64)
    resseq[n_res // 2:] += 7
    icode = np.full(n_res, " ", dtype="<U1")

    # RSA: phần lớn residue lộ hơn ngưỡng 0.20 để bộ lọc bề mặt không cắt sạch
    rsa_chain = np.clip(rng.beta(2.0, 2.0, size=n_res) * 1.1, 0.0, 1.5)
    rsa_context = np.clip(rsa_chain - rng.uniform(0.0, 0.25, size=n_res), 0.0, 1.5)

    # nhãn dương: một mảng liền kề quanh một residue tâm
    n_pos = max(int(round(positive_frac * n_res)), 3)
    center = int(rng.integers(0, n_res))
    order = np.argsort(np.linalg.norm(ca - ca[center], axis=1))
    label = np.zeros(n_res, dtype=np.int8)
    label[order[:n_pos]] = 1
    if unmapped > 0:
        label[rng.choice(n_res, size=min(unmapped, n_res), replace=False)] = -1

    seq_index = np.arange(n_res, dtype=np.int64)
    seq_index[label < 0] = -1

    ref_label = np.where(label < 0, 0, label).astype(np.int8)
    record = AntigenRecord(
        antigen_name=name,
        pdb_id=name.partition("_")[0],
        chain_id=name.partition("_")[2],
        sequence=seq,
        label=ref_label,
        antibody_chains=["H", "L"],
        epitope_resseq=sorted(int(r) for r in resseq[ref_label > 0]),
        cluster=f"cluster_{name}",
    )
    struct = StructureData(
        antigen_name=name,
        resseq=resseq,
        icode=icode,
        seq=seq,
        coords_bb=coords_bb,
        coords_cb=coords_cb,
        rsa_chain=rsa_chain,
        rsa_context=rsa_context,
        label=label,
        seq_index=seq_index,
        context_chains=[record.chain_id, "B"],
        antibody_chains=["H", "L"],
    )
    return record, struct


def synthetic_index(
    n_antigens: int = 8,
    n_res: int = 60,
    seed: int = 0,
    clusters_of: int = 2,
) -> Tuple[RobepIndex, Dict[str, StructureData]]:
    """`RobepIndex` giả + từ điển cấu trúc, truyền trực tiếp vào `EpitopeDataset`.

    `clusters_of` kháng nguyên liền nhau dùng chung một cụm, để kiểm được rằng
    `cluster_kfold` không để cụm nào bắc qua hai fold.
    """
    records: Dict[str, AntigenRecord] = {}
    structures: Dict[str, StructureData] = {}
    member_to_cluster: Dict[str, str] = {}
    cluster_to_members: Dict[str, List[str]] = {}

    for i in range(n_antigens):
        name = f"{1000 + i:04d}_A"
        record, struct = synthetic_structure(
            name=name, n_res=n_res, seed=seed * 1000 + i, unmapped=max(n_res // 20, 1)
        )
        cluster = f"cluster_{i // max(clusters_of, 1)}"
        record.cluster = cluster
        records[name] = record
        structures[name] = struct
        member_to_cluster[name] = cluster
        cluster_to_members.setdefault(cluster, []).append(name)

    names = sorted(records)
    cut = max(int(len(names) * 0.7), 1)
    index = RobepIndex(
        records=records,
        splits={"train": names[:cut], "test": names[cut:]},
        member_to_cluster=member_to_cluster,
        cluster_to_members=cluster_to_members,
    )
    return index, structures


def write_synthetic_embeddings(
    emb_dir: str,
    index: RobepIndex,
    dim: int = 32,
    seed: int = 0,
    signal: float = 0.0,
) -> None:
    """Ghi embedding giả `{emb_dir}/{antigen}.npy` cho smoke test.

    `signal > 0` trộn nhãn vào một chiều, chỉ để kiểm rằng vòng huấn luyện thật
    sự học được gì (loss giảm). Không phải phép đo hiệu năng.
    """
    from pathlib import Path

    rng = np.random.default_rng(seed)
    Path(emb_dir).mkdir(parents=True, exist_ok=True)
    for name, record in index.records.items():
        emb = rng.normal(size=(len(record.sequence), dim)).astype(np.float32)
        if signal > 0:
            emb[:, 0] += signal * record.label.astype(np.float32)
        np.save(Path(emb_dir) / f"{name}.npy", emb)
