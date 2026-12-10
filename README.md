# epicover

Mô hình dự đoán epitope tế bào B theo **công thức phần dư**: một bộ dự đoán chỉ
dùng trình tự được huấn luyện rồi **đóng băng**, và một nhánh hình học chỉ học
**phần dư** trên nó.

```
logit = f_seq(embedding).detach()  +  g(kênh hình học)
         └── đóng băng, giai đoạn 1 ──┘  └── học ở giai đoạn 2 ──┘
```

Gradient không có đường nào chảy vào `f_seq`, nên mọi cải thiện của ô `residual`
so với ô `seq_only` là do **thông tin mới**, không do huấn luyện thêm phần trình
tự. `g` không nhận embedding trình tự, chỉ nhận các kênh hình học.

Suy luận **chỉ dùng kháng nguyên**. Kháng thể chỉ xuất hiện ở phía nhãn, và các
chuỗi kháng thể bị loại khỏi mọi phép tính độ lộ.

Viết mới hoàn toàn, không dùng lại dòng mã nào của RoBep. RoBep là **baseline**,
không phải nền.

---

## Ba ô của bảng phân rã

| ô | đầu vào | câu hỏi nó trả lời |
|---|---|---|
| `seq_only` | chỉ embedding mô hình ngôn ngữ | mô hình ngôn ngữ một mình làm được tới đâu |
| `geom_only` | **bỏ hẳn embedding**; one-hot loại residue + RSA + hình học | cấu trúc một mình mang bao nhiêu tín hiệu |
| `residual` | `f_seq` đóng băng + nhánh hình học | cấu trúc có thông tin **bổ sung** hay chỉ **trùng lặp** |

Ba ô dùng **cùng một ngân sách huấn luyện**, và đó là ngân sách thật chứ không
phải quy ước: ô `residual` dùng lại **đúng mô hình** của ô `seq_only` trong cùng
fold, nên `g` nhận cùng số epoch, cùng dữ liệu, cùng tập val như hai ô kia.

Cách đọc kết quả:

- `geom_only` ≈ tỉ lệ dương → cấu trúc không mang tín hiệu dùng được.
- `geom_only` cao nhưng `residual` ≈ `seq_only` → cấu trúc có tín hiệu thật
  nhưng **trùng lặp** với những gì mô hình ngôn ngữ đã biết.
- `residual` > `seq_only` có ý nghĩa qua các fold → cấu trúc có thông tin **bổ sung**.

Ô `geom_only` là con số còn thiếu trong cả RoBep và PatchEpi, nên nó là ô nên
chạy trước.

---

## Cài đặt

```bash
git clone https://github.com/buiphuong33/epicover.git
cd epicover
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`esm` (ESM-C) hoặc `fair-esm` (ESM2) **không** nằm trong `requirements.txt`: cài
riêng tuỳ trọng số dùng, xem phần embedding bên dưới.

Kiểm nhanh rằng cài đúng, không cần dữ liệu gì:

```bash
pytest tests -q                 # 62 bài, vài giây
python scripts/smoke_test.py    # cả ba ô trên dữ liệu tổng hợp, ~30 giây CPU
```

## Trỏ tới dữ liệu

**Repo này không chứa dữ liệu.** Dữ liệu RoBep là của
[`YitaoXU/RoBep`](https://github.com/YitaoXU/RoBep), không phân phối lại ở đây.
Trỏ tới bản phuong đã có, bằng symlink hoặc bằng config:

```bash
mkdir -p data
ln -s /đường/dẫn/tới/RoBep/data data/robep        # 4 tệp dưới đây
ln -s /đường/dẫn/tới/các/tệp/pdb   data/pdb
```

```
data/robep/antigen_metadata.csv    antigen_chain, antibody_chains, epitopes, pdb_id, ...
data/robep/epitopes.csv            antigen_name, sequence, binary_label
data/robep/clusters.csv            representative, member, cluster_size
data/robep/data_splits.json        {"train": [[pdb, chain], ...], "test": [...]}
data/pdb/{pdb_id}.pdb              hoặc .cif / .pdb.gz / .cif.gz
```

Hoặc không symlink, truyền thẳng đường dẫn:

```bash
python scripts/run_decomposition.py --config configs/base.yaml \
    --set data.robep_dir='"/đường/dẫn/robep"' data.pdb_dir='"/đường/dẫn/pdb"'
```

### `data_splits.json` chỉ phủ 718 trong 756 kháng nguyên

Hai danh sách `train` và `test` của RoBep cộng lại là **718** kháng nguyên,
trong khi `epitopes.csv` có **756**. **38 kháng nguyên không nằm trong train lẫn
test.**

- `eval.split_mode: cluster_kfold` (mặc định) gộp cả hai danh sách rồi chia lại
  theo cụm, nên dùng **hết 756**.
- `eval.split_mode: official` dùng đúng hai danh sách đã công bố, nên **bỏ 38 cái**.

Cần biết điều này khi so số với bài báo: hai chế độ chạy trên hai tập dữ liệu
khác nhau, và số không so trực tiếp được.

---

## Chạy ba cấu hình

Thứ tự đúng, từ ít phụ thuộc nhất:

```bash
# 0. KIỂM PHÉP CĂN NHÃN TRƯỚC MỌI THỨ KHÁC (xem phần dưới)
python scripts/precompute_structures.py --config configs/base.yaml --limit 10

# 1. Ô chỉ hình học — chạy được NGAY, không cần embedding
python scripts/run_decomposition.py --config configs/geom_only.yaml --cells geom_only

# 2. Tiền tính embedding (lâu nhất, cần GPU)
python scripts/precompute_embeddings.py --config configs/base.yaml --backend esmc

# 3. Cả bảng: ba ô x 5 fold
python scripts/run_decomposition.py --config configs/base.yaml
```

Kết quả vào `runs/<run_name>_decomposition/`: `table.md`, `summary.json`,
`checkpoints/`, `run.log`.

Chạy một ô một fold, để thử nhanh:

```bash
python scripts/train.py --config configs/seq_only.yaml
python scripts/train.py --config configs/geom_only.yaml
python scripts/train.py --config configs/residual.yaml \
    --set model.f_seq_checkpoint='"runs/seq_only/checkpoint.pt"'
```

Ghi đè bất kỳ khoá nào bằng `--set a.b.c=<JSON>`, ví dụ
`--set train.max_epochs=2 eval.n_splits=2`. Chuỗi phải nằm trong hai lớp nháy:
`--set data.pdb_dir='"/tmp/pdb"'`.

### Embedding

Định dạng mà loader **chờ** — đừng đổi:

```
{data.emb_dir}/{antigen_name}.npy      dạng [L_trình_tự_công_bố, D], float32
```

Chỉ số theo **trình tự trong `epitopes.csv`**, không theo cấu trúc.
`load_embedding` tán xạ về residue của cấu trúc qua `struct.seq_index`. Ghi theo
chỉ số cấu trúc thì nhãn và embedding lệch nhau **mà không báo lỗi**.

`scripts/precompute_embeddings.py` hỗ trợ hai backend. Phần gọi mô hình **chưa
chạy thử** (container viết nó không tải được trọng số): chạy lần đầu với
`--limit 5` và sửa nếu tên hàm trong gói `esm` đã lệch.

```bash
# ESM2-650M, nhẹ, để thông đường ống trước
pip install fair-esm
python scripts/precompute_embeddings.py --config configs/base.yaml --backend esm2 \
    --emb-dir data/embeddings_esm2 --limit 5 --set data.embedding_dim=1280

# ESM-C
pip install esm
python scripts/precompute_embeddings.py --config configs/base.yaml --backend esmc
```

`data.embedding_dim` phải khớp số chiều của trọng số: ESM-C 6B là 2560, ESM2-650M
là 1280. Lệch thì loader báo lỗi ngay khi nạp tệp đầu tiên.

## Cần GPU gì

| việc | VRAM | thời gian (ước lượng, **chưa đo**) |
|---|---|---|
| `pytest`, `smoke_test.py` | không cần GPU | vài giây đến 30 giây |
| `precompute_structures.py` | không cần GPU | CPU, I/O là phần chậm |
| `precompute_embeddings.py`, ESM2-650M | ~6 GB | vài chục phút cho 756 chuỗi |
| `precompute_embeddings.py`, ESM-C 6B | ~24 GB fp16 cho chuỗi trung bình | vài giờ |
| `run_decomposition.py`, ba ô x 5 fold | ~8 GB | tuỳ `train.max_epochs` |

Mô hình học được rất nhỏ (`f_seq` là MLP 512 chiều, `g` là GNN 128 chiều). Phần
tốn VRAM là **tiền tính embedding**, không phải huấn luyện. Embedding đã tính
một lần thì huấn luyện chạy được trên GPU nhỏ.

Trình tự dài hơn `--max-length` được chia đoạn có gối và trung bình phần gối, nên
VRAM không tăng theo chuỗi dài nhất.

---

## Việc đầu tiên phải làm: kiểm phép căn nhãn

Nhãn trong `epitopes.csv` đánh theo **trình tự công bố**, còn mô hình chạy trên
**residue có trong cấu trúc**. Hai thứ đó phải căn với nhau, và nếu phép căn
lệch thì nhãn dịch đi vài residue, **không báo lỗi gì**, và mọi con số sau đó
vô nghĩa.

```bash
python scripts/precompute_structures.py --config configs/base.yaml --limit 10
```

Script này đo hai đường độc lập: tỉ lệ đồng nhất của phép căn BLOSUM62, và
Jaccard giữa residue dương sau khi căn với `epitope_resseq` đọc từ
`antigen_metadata.csv`. Hai đường không dùng chung dòng mã nào.

**Jaccard trung vị gần 1 thì phép căn đúng. Nếu nó thấp mà tỉ lệ đồng nhất lại
cao, nhãn bị DỊCH** — sửa `align_labels` trước mọi việc khác.

---

## Cấu trúc

```
epicover/
├── config.py                 mặc định + YAML (`_base_`) + ghi đè `a.b.c=<JSON>`
├── data/
│   ├── robep_io.py           4 tệp RoBep -> AntigenRecord; k-fold theo cụm
│   ├── structure.py          PDB/mmCIF, RSA chuỗi đơn và RSA phức hợp, căn nhãn
│   ├── graph.py              cạnh kNN/bán kính + đặc trưng cạnh bất biến
│   ├── components.py         tách thành phần liên thông của mặt nạ epitope
│   ├── dataset.py            featurize() -> Sample, Batch, collate
│   └── synthetic.py          kháng nguyên giả cho tests và smoke test
├── channels/                 11 kênh đặc trưng, mỗi kênh tự khai `status`
├── models/
│   ├── seq_model.py          f_seq (mlp | conv1d)
│   ├── geom_gnn.py           g: truyền thông điệp trên vô hướng bất biến
│   └── residual.py           ba chế độ seq_only | geom_only | residual
├── train/                    mất mát, vòng huấn luyện, runner bảng phân rã
└── eval/metrics.py           AP, AUPRC, MCC, F1, AUROC, bootstrap theo kháng nguyên

configs/{base,seq_only,geom_only,residual}.yaml
scripts/{precompute_structures,precompute_embeddings,train,run_decomposition,smoke_test}.py
tests/{test_rotation_invariance,test_splits,test_loader_shapes,test_components,test_stage2_frozen}.py
```

### Quyết định thiết kế đáng biết trước khi sửa

1. **`g` không nhận toạ độ thô và không cập nhật toạ độ.** Mọi hình học vào qua
   đặc trưng cạnh vô hướng: RBF khoảng cách (phủ tới 32 Å, **không** chặn ở
   10 Å), mã hoá hiệu `resseq` **thật**, và hình chiếu véctơ đơn vị vào hệ quy
   chiếu cục bộ N–CA–C. Bất biến quay **đúng theo cấu tạo**, không phải gần đúng.
   Không có InstanceNorm trên toạ độ.
2. **Không có đường tắt tới đầu ra.** Đầu ra của `g` chỉ đọc từ biểu diễn sau
   truyền thông điệp, nên không thể bỏ qua nhánh hình học. Đây là điểm đối lập
   trực tiếp với `cat([x, h])`.
3. **Nhãn căn bằng BLOSUM62 toàn cục**, không dò offset. Residue không căn được
   nhận `label = -1` và bị **loại khỏi mất mát** qua `label_mask`, chứ không bị
   coi là âm.
4. **`data.exclude_antibody_chains: true` là bắt buộc.** RSA tính trên phức hợp
   có kháng thể là **rò nhãn**: độ lộ khi có kháng thể mã hoá sẵn vị trí epitope.
   Tắt nó thì mã vẫn chạy nhưng ghi WARNING "RÒ NHÃN". Đây là chỗ kênh
   `multichain_context` dễ tự bắn vào chân nhất.
5. **Bootstrap lấy lại mẫu theo kháng nguyên, không theo residue**, cộng Wilcoxon
   theo cặp trên ΔAP từng kháng nguyên. Lấy mẫu theo residue cho khoảng tin cậy
   hẹp giả tạo, vì residue trong một kháng nguyên không độc lập.
6. **`pandas` đọc `binary_label` làm mất số 0 ở đầu.** `robep_io` đọc
   `dtype=str` rồi `zfill`. Mọi loader đọc tệp này đều gặp bẫy đó.
7. **Tên kháng nguyên không viết hoa thống nhất** giữa bốn tệp (`7WN2_A` trong
   metadata, `7wn2_A` trong epitopes). Mọi khoá đi qua `normalize_name()`. Dùng
   sai sẽ **im lặng mất dữ liệu**.

### Kênh đặc trưng

Mỗi kênh là một **nguồn thông tin**, không phải một cách xử lý. `g` chỉ thấy các
kênh bật trong `channels.enabled`. Kênh thiếu dữ liệu trả 0 và ghi WARNING một
lần, không bịa số.

| kênh | chiều | status | cần gì |
|---|---|---|---|
| `residue_onehot` | 21 | implemented | — |
| `rsa` | 2 | implemented | — |
| `backbone_dihedral` | 6 | implemented | — |
| `surface_geometry` | 10 | implemented | — |
| `hydrophobic_patch` | 3 | implemented | — |
| `multichain_context` | 4 | implemented | cấu trúc nhiều chuỗi |
| `glycan_sequon` | 4 | implemented | — |
| `electrostatics_coarse` | 3 | **implemented_coarse** | điện tích hình thức, **không** phải Poisson-Boltzmann |
| `conservation_msa` | 3 | needs_external | a3m trong `data.msa_dir` |
| `ensemble_flexibility` | 3 | needs_external | npz trong `data.ensemble_dir` |
| `surface_electrostatics_pb` | 1 | **skeleton** | pdb2pqr + apbs, chưa cài — luôn trả 0 |

Thêm kênh mới: xem docstring của `epicover/channels/base.py`.

---

## Còn là khung, chưa cài đầy

Ghi ở đây để khỏi ai đi tìm:

- **Nhãn dạng `components`.** `connected_epitope_components` chạy được và
  `Sample.component_id` mang id đúng (đã dịch theo đồ thị trong `collate`),
  nhưng **chưa có mất mát đi kèm**: mất mát huấn luyện vẫn là nhị phân theo từng
  residue. Dùng được cho thí nghiệm sau, chưa phải mục tiêu huấn luyện.
- **`surface_electrostatics_pb`** chỉ có khung, luôn trả 0.
- **`conservation_msa` và `ensemble_flexibility`** đã cài phần tính (entropy
  Shannon theo cột; RMSF có căn Kabsch) nhưng chưa có dữ liệu ngoài để chạy.
- **`scripts/precompute_embeddings.py`** chưa chạy thử với trọng số thật.
- **`model.g.orthogonality_weight`** đã cài nhưng mặc định 0, và chỉ có nghĩa
  khi bật `use_sequence_embedding`.

## Chưa có con số hiệu năng nào

**Repo này chưa đo hiệu năng trên dữ liệu thật.** Những gì đã kiểm, và chỉ những
thứ đó:

- `pytest tests -q` — 62 bài qua, trên dữ liệu tổng hợp.
- Bất biến quay: `max|Δlogit| < 1e-5` ở float64.
- Giai đoạn 2: 0 tham số `f_seq` nhận gradient; trọng số `f_seq` không đổi sau
  bước optimizer; logit khởi điểm đúng bằng `f_seq`.
- Không cụm nào bắc qua hai fold.
- `scripts/smoke_test.py` — ba ô dựng được, huấn luyện được, đo được trên nhãn
  **giả**. Các số nó in ra **không phải hiệu năng**, và không được đưa vào bài.

### Hai điều về chính các bài test bất biến

1. **Phải chạy float64.** Đặc trưng cạnh ở float32 chỉ bất biến tới khoảng
   2,6e-6, sát ngưỡng 1e-5; ở float64 là khoảng 7,3e-12.
2. **Backbone giả phải không thẳng hàng.** N, CA, C thẳng hàng làm hệ quy chiếu
   cục bộ và góc xoắn khung chính suy biến 0/0, và `arctan2(0, 0)` cho giá trị
   tuỳ ý. `test_synthetic_backbone_is_not_collinear` canh điều kiện này.
3. Phải xoay **cả `StructureData`**, không chỉ `coords_bb`: vài kênh đọc thẳng
   `struct.coords_cb`, nên xoay một nửa dữ liệu làm bài test báo hỏng oan. Dùng
   `epicover.data.synthetic.rotate_structure`.

Một ghi chú cũ của dự án nói `R *= sign(det(R))` cho phản xạ chứ không phải phép
quay. **Đo lại thì ghi chú đó sai ở 3 chiều**: khi `det(R) = -1`, đổi dấu đưa nó
về `+1`, tức một phép quay thật (2.000 lần thử, 0 lần `det < 0`). Nó chỉ sai ở
số chiều **chẵn**. `random_rotation` vẫn đổi dấu một cột, vì cách đó đúng ở mọi
số chiều, chứ không vì cách kia sai ở 3 chiều. Xem
`tests/test_rotation_invariance.py::test_whole_matrix_sign_flip_is_valid_in_3d`.

## Điều kiện dừng

Nếu `f_seq + g` với hai ba kênh mới vẫn **không** hơn `f_seq` một cách có ý
nghĩa qua 5 fold, thì kết luận đúng là "cấu trúc không giúp gì ở quy mô dữ liệu
hiện tại", và bài phải là bài về **dữ liệu** hoặc **định nghĩa nhãn**, không
phải về kiến trúc.
