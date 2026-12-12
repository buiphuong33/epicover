# Báo cáo epicover

Hồ sơ chạy của dự án: kiến trúc hiện tại, luồng huấn luyện, và nhật ký từng lần
chạy — ý tưởng nó kiểm, số nó ra, kết luận rút được.

**Cách dùng file này:** mỗi lần chạy xong một thí nghiệm, thêm một mục vào
[§5 Nhật ký](#5-nhật-ký-các-lần-chạy) theo mẫu có sẵn. Không sửa mục cũ — nếu một
kết luận cũ sai thì thêm mục mới nói rõ nó sai ở đâu, để vết tích còn lại.

Cập nhật lần cuối: 2026-12-10 (sau §5 Lần 7).

---

## 1. Câu hỏi của dự án

Cấu trúc 3D có mang thông tin **mới** so với embedding mô hình ngôn ngữ, hay chỉ
**trùng lặp**?

Trả lời bằng **công thức phần dư**:

```
logit = f_seq(embedding).detach()  +  g(kênh hình học)
         └── đóng băng, giai đoạn 1 ──┘  └── học ở giai đoạn 2 ──┘
```

`f_seq` đóng băng và `g` không nhận embedding, nên mọi cải thiện của `residual`
so với `seq_only` chỉ có thể đến từ hình học.

### Ba ô của bảng phân rã

| ô | đầu vào | câu hỏi |
|---|---|---|
| `seq_only` | chỉ embedding | mô hình ngôn ngữ một mình làm được tới đâu |
| `geom_only` | bỏ hẳn embedding; one-hot + RSA + hình học | cấu trúc một mình mang bao nhiêu tín hiệu |
| `residual` | `f_seq` đóng băng + nhánh hình học | cấu trúc **bổ sung** hay **trùng lặp** |

---

## 2. Kiến trúc hiện tại

> **Phần này mô tả kiến trúc mà CODE CÀI.** Tính tới 2026-12-10 **cả ba ô đã
> chạy** — xem §2.8 và nhật ký §5.

### 2.1 Tổng quan

```
                   ┌─────────────────────────────┐
  embedding ESM-C ─┤ f_seq   1.844.225 tham số   ├─→ seq_logits ─┐   ✓ §5 Lần 6
  [n, 2560]        │ MLP, KHÔNG thấy cấu trúc    │               │
                   └─────────────────────────────┘          .detach()
                                                                 ├─→ logit [n]
                   ┌─────────────────────────────┐               │
  node_feat [n,33] ┤ g       362.118 tham số     ├─→ g_logits ───┘   ✓ §5 Lần 1,3,6
  edge_attr [E,49] │ GNN bất biến, KHÔNG thấy    │
                   │ embedding                   │
                   └─────────────────────────────┘
```

| ô | tổng tham số | **học được** | f_seq | g | đã chạy? |
|---|---|---|---|---|---|
| `seq_only` | 1.844.225 | 1.844.225 | 1.844.225 | 0 | ✓ §5 Lần 6 |
| `geom_only` | 362.118 | 362.118 | 0 | 362.118 | ✓ §5 Lần 1, 3 |
| `residual` | 2.206.343 | **362.118** | 1.844.225 (đóng băng) | 362.118 | ✓ §5 Lần 6 |

Ở ô `residual`, nhánh đóng băng **lớn gấp 5 lần** nhánh đang học: chỉ 16% tham số
nhận gradient. Chủ ý — nhánh hình học phải cải thiện bằng **thông tin mới**, không
bằng dung lượng.

### 2.2 Đầu vào

**Đỉnh: 33 chiều.** Chỉ residue bề mặt (`surface_only: true`, `rsa_threshold: 0.20`).

| kênh | chiều | cột |
|---|---|---|
| `residue_onehot` | 21 | 0–21 |
| `rsa` | 2 | 21–23 |
| `surface_geometry` | 10 | 23–33 |

`node_dim` suy ra tự động từ `channels.enabled`, nên thêm kênh chỉ là thêm một
dòng config.

**Cạnh: 49 chiều.** Đồ thị kNN, k=16, một đồ thị / một kháng nguyên.

| thành phần | chiều | ghi chú |
|---|---|---|
| RBF khoảng cách CA–CA | 32 | phủ [0, 32 Å] — không chặn ở 10 Å như RoBep |
| mã hoá khoảng trình tự | 8 | hiệu **resseq gốc**, có dấu, thang log |
| hệ quy chiếu cục bộ | 9 | 3 chiếu vào hệ đích + 3 vào hệ nguồn + 3 cosin trục |

**Embedding: 2560 chiều** (ESM-C 6B), chỉ đi vào `f_seq`. Đã dùng từ §5 Lần 6
(trước đó chưa lần huấn luyện nào đọc tới nó).

### 2.3 Bất biến phép quay là đúng theo cấu tạo

`local_frames` dựng hệ quy chiếu riêng từng residue từ N, CA, C bằng Gram-Schmidt.
Hệ quay cùng phân tử, nên hình chiếu vào nó là **vô hướng**. Toạ độ tuyệt đối
không bao giờ vào mạng; không cập nhật toạ độ; không InstanceNorm trên toạ độ.

Không cần augmentation, không cần loss phụ. `tests/test_rotation_invariance.py`
kiểm bằng số.

### 2.4 `f_seq`

```
LayerNorm(2560) → Linear(2560→512) → [LayerNorm → Linear → GELU → Dropout] ×2 → Linear(512→1)
```

MLP theo **từng residue độc lập** — không thấy láng giềng, không thấy cấu trúc.
Block ẩn nối residual. Có tuỳ chọn `conv1d`, mặc định tắt.

### 2.5 `g`

```
LayerNorm(33) → Linear(33→128) → [InvariantMessageLayer] ×3 → head → 1
```

Mỗi lớp truyền thông điệp:

```python
pair    = cat([h[dst], h[src], edge_attr])        # 128+128+49 = 305
message = edge_mlp(pair) * sigmoid(gate(pair))    # có cổng
agg     = [scatter_sum(message), scatter_mean(message)]
h       = LayerNorm(h + node_mlp(cat([h, agg_sum, agg_mean])))
```

Gộp **cả sum và mean**: sum mang mật độ láng giềng (lồi/lõm), mean bất biến với bậc đỉnh.

Hai quyết định có chủ ý:

1. **Không có đường tắt** từ `node_feat` tới đầu ra. `head` chỉ đọc `h` sau 3 lượt
   truyền thông điệp. Có skip-connection thì mô hình học được chỉ bằng RSA + loại
   residue và bỏ qua hình học, làm ô `geom_only` mất ý nghĩa.
2. **`zero_init_output`** ở ô `residual`: lớp cuối khởi tạo 0, nên epoch 0 có
   `logit = f_seq` chính xác. Phần dư khởi điểm bằng 0. Ô `geom_only` tắt vì nó
   không phải phần dư.

### 2.6 Đóng băng `f_seq` — ba lớp chồng nhau

```python
for p in self.f_seq.parameters(): p.requires_grad_(False)  # 1. không gradient
self.f_seq.eval()

def train(self, mode=True):           # 2. model.train() KHÔNG đánh thức nó
    super().train(mode)
    if self.mode == "residual": self.f_seq.eval()

with torch.no_grad():                 # 3. không dựng graph
    seq_out = self.f_seq(...)
seq_logits = seq_out["logits"].detach()
```

Lớp 2 dễ bỏ sót nhất: không override `train()` thì `model.train()` bật lại dropout
của `f_seq` → đầu ra nhánh đóng băng **đổi giữa các epoch**, phép đo mất ý nghĩa
dù gradient vẫn không chảy vào. `tests/test_stage2_frozen.py` kiểm cả ba.

### 2.7 Loss

Focal loss có mask, `pos_weight: 8.0`, `gamma: 2.0`. Residue không căn được nhãn
nhận `label = -1` → **mask khỏi loss hoàn toàn**, không bị tính là âm.

### 2.8 Nhánh nào đã chạy, nhánh nào chưa

| | `f_seq` (embedding) | `g` (hình học) |
|---|---|---|
| code cài xong? | ✓ | ✓ |
| test phủ? | ✓ `test_stage2_frozen.py` | ✓ `test_rotation_invariance.py` |
| dữ liệu sẵn? | ✓ 756 tệp `.npy`, đã kiểm 718/718 (§4.3) | ✓ cache 756 cấu trúc |
| **đã huấn luyện?** | ✓ §5 Lần 6 | ✓ §5 Lần 1, 3, 6 |

Cơ chế khiến một run **không** đọc embedding — [loop.py:30]:

```python
def needs_embedding(cfg):
    if cfg["model"]["arch"] == "geom_only":
        return bool(cfg["model"]["g"].get("use_sequence_embedding", False))
    return True
```

Hai run `geom_only` (Lần 1, 3) có `arch = geom_only` và
`use_sequence_embedding = False` → trả `False` → `EpitopeDataset` **không mở một
tệp `.npy` nào**; script baseline (Lần 2) cũng truyền `need_embedding=False`. Đã
xác nhận bằng config đã lưu của từng run (`runs/*/config.yaml`). Đó là lý do
`geom_only` chỉ mất 17 phút (§3.4).

Run Lần 6 (`seq_only` + `residual`) có `arch` khác `geom_only` → trả `True` → đọc
embedding thật. RAM tăng từ 1,97GB lên 8,5GB.

---

## 3. Luồng huấn luyện

```
scripts/run_decomposition.py
  └─ load_config  (configs/*.yaml, _base_ merge, --set override)
  └─ load_robep_index  (4 tệp RoBep → RobepIndex)
  └─ fold_list  →  5 fold cluster_kfold
       └─ cho mỗi fold, theo THỨ TỰ seq_only → geom_only → residual:
            └─ split_train_val   (tách val theo CỤM)
            └─ train_model
                 └─ EpitopeDataset → featurize → collate → Batch
                 └─ warmup + cosine LR, grad clip, early stopping theo val AP
                 └─ best_threshold trên VAL
            └─ predict trên TEST, compute_metrics với ngưỡng từ val
  └─ aggregate_folds + bootstrap_ci (đơn vị = kháng nguyên)
  └─ paired_deltas  (residual − seq_only, AP theo từng kháng nguyên, Wilcoxon)
```

### 3.1 Chia dữ liệu

```
epitopes.csv                       756 kháng nguyên
  └─ data_splits.json liệt kê      718   (38 KHÔNG có mặt — xem §4.3)
       ├─ "train"                  574
       └─ "test"                   144
```

`cluster_kfold` dựng pool = hợp của train và test trong `data_splits.json` = **718**.

| fold | train | val | test | tổng |
|---|---|---|---|---|
| fold0–2 | 492 | 82 | 144 | 718 |
| fold3–4 | 492 | 83 | 143 | 718 |

Tỉ lệ **68,5% / 11,4% / 20%**. Hai tầng: test = 1/5 pool; val = 1/7 của 574 train
thô (`val_frac: 0.15` làm tròn thành 1/7 = 14,3% **của train**, tức 11,4% của tổng
— nếu báo tỉ lệ trong bài thì dùng 11,4%, không phải 15%).

**Chia theo CỤM, không theo kháng nguyên.** Đã kiểm, cả 5 fold:

```
train∩test = 0 cụm    train∩val = 0 cụm    val∩test = 0 cụm
```

Lý do: nhiều kháng nguyên là cùng protein ở cấu trúc PDB khác nhau. Chia ngẫu
nhiên theo kháng nguyên thì mô hình chỉ cần *nhớ* protein là đoán đúng → điểm bị
thổi phồng. Cụm lớn rải trước (greedy) để 5 fold cân nhau.

### 3.2 Ngân sách huấn luyện bằng nhau là thật

`residual` dùng lại **đúng checkpoint `seq_only` của cùng fold** làm `f_seq`. Nên
`g` nhận cùng số epoch, cùng dữ liệu, cùng tập val như hai ô kia. Vì vậy thứ tự ô
là **bắt buộc**: `seq_only` phải chạy trước `residual` trong cùng fold.

### 3.3 Ngưỡng không rò rỉ test

`best_threshold` chọn trên `y_val, p_val` ([loop.py:181]), rồi áp lên test
([runner.py:100]). MCC và F1 báo ra là số thật, không phải ngưỡng tối ưu hóa trên
chính tập đo.

### 3.4 Quy mô và tốc độ (đo trực tiếp)

fold0 train: 492 kháng nguyên, **58.719 đỉnh** (119/kháng nguyên), **1.061.888
cạnh** (18,1/đỉnh), 123 step (`batch_antigens: 4`).

```
chỉ nạp + featurize dữ liệu, 1 epoch :  3,36s  (79%)
nạp + forward + backward,    1 epoch :  4,26s
                        → phần GPU   :  0,89s  (21%)
```

**Job bị chặn ở CPU, không ở GPU.** 79% thời gian dùng để dựng lại cùng một thứ ở
mỗi epoch — kênh và đồ thị của một kháng nguyên không đổi giữa các epoch nhưng
`EpitopeDataset.__getitem__` gọi `featurize` mỗi lần, với `num_workers: 0` chạy đơn
luồng. Sửa: đặt `num_workers: 4` (máy có 24 core), hoặc cache `Sample` sau epoch 1
(~11MB).

---

## 4. Trạng thái dữ liệu

### 4.1 Đường dẫn

Repo không chứa dữ liệu. Trỏ sang RoBep bằng symlink:

```
data/robep      → /home/tahuuloc/Documents/tthu/RoBep/data/epitopes   (4 tệp metadata)
data/pdb        → /home/tahuuloc/Documents/tthu/RoBep/data/pdb_full   (712 tệp)
data/embeddings   756 tệp .npy, (L, 2560) float32, 1,8GB
cache             756 tệp cấu trúc, 15MB
```

**Embedding phải chuyển định dạng.** RoBep lưu `.h5` (key `embedding`), epicover
chờ `.npy`. Đã chuyển 756/756. `h5py` không nằm trong `requirements.txt`, phải cài
riêng.

### 4.2 Kiểm tra căn nhãn

`scripts/precompute_structures.py` trên toàn bộ 756: **dựng được 756/756, 0 lỗi**.

```
tỉ lệ đồng nhất BLOSUM62 : trung vị 1,0000   tối thiểu 1,0000   dưới 0,80: 0
residue không căn được   : trung vị 0,0000   lớn nhất 0,0000    trên 10%: 0
Jaccard vs epitope_resseq: trung vị 1,0000   dưới 0,90: 251 kháng nguyên
```

251/756 Jaccard < 0,90 nghe như báo động, nhưng **không phải nhãn bị dịch**:
`identity = 1.0` và `unmapped = 0.0` ở mọi ca, và lệch luôn **một chiều**
(`pos_aligned > pos_meta`, ví dụ 7upw_A: 177 vs 14), không bao giờ ngược. Nhãn bị
dịch sẽ cho số lượng xấp xỉ bằng nhau mà vị trí sai. Đây là thứ `epitopes.csv` ghi
rõ: **nhãn hợp qua các cấu trúc cùng cụm**.

Hệ quả thật: **tỉ lệ dương = 0,1334**, không phải 0,094 như comment trong
`configs/geom_only.yaml`. Dùng 0,094 làm mốc sẽ thổi phồng tỉ số 1,8× thành 2,6×.

### 4.3 Kiểm tra embedding

718/718 OK, 0 lỗi, **0 kháng nguyên có hàng toàn 0**, 0 cảnh báo từ loader. Mọi
residue bề mặt nhận véctơ embedding thật. Phép ánh xạ `seq_index` đúng.

### 4.4 38 kháng nguyên không bao giờ được dùng

`cluster_kfold` dựng pool từ `names("train") | names("test")` = 718, nên **cả hai
chế độ split đều bỏ 38 kháng nguyên** — không chỉ `official` như comment trong
`configs/base.yaml` ngụ ý.

Đã phân tích cả 38: **toàn bộ đều thuộc một PDB mà chuỗi khác đã được giữ lại**,
không PDB nào biến mất hoàn toàn. Theo độ giống trình tự với chuỗi được giữ
(`difflib`, `autojunk=False`):

| nhóm | số | ý nghĩa |
|---|---|---|
| > 0,9 | 20 | bản sao gần y nguyên cùng protein (6svl_C/F/N vs 6svl_J) |
| 0,86–0,87 | 3 | vẫn rất giống |
| < 0,5 | **15** | protein **khác thật** cùng phức hợp (7ec5_B vs 7ec5_C: 0,054) |

Nên 23/38 loại đi là đúng (trùng lặp), 15/38 là **dữ liệu thật bị mất**.

Lý do họ loại không có trong code: RoBep **chỉ đọc** `data_splits.json`
(`src/bce/utils/loading.py:114`), không có dòng nào sinh ra nó. File đi kèm bộ dữ
liệu, là split cố định của nhóm tác giả.

Nếu sửa pool thành `index.names()` thì lấy lại 15 kháng nguyên thật và kéo vào 23
bản sao — 23 cái đó cùng cụm với chuỗi đã có nên `cluster_kfold` nhét cùng fold,
không gây rò rỉ. Lợi ròng, nhưng **phải chạy lại toàn bộ** và mất khả năng so với
kết quả hiện có. Quyết trước khi chạy thêm ô, không phải giữa.

---

## 5. Nhật ký các lần chạy

> Mẫu cho mục mới: **Ý tưởng** → **Cấu hình** → **Kết quả** → **Kết luận**.

### Lần 1 — `geom_only`, 33 chiều, 5 fold

2026-12-10 20:24–20:41 (17 phút) · `runs/geom_only_decomposition/`

**Ý tưởng.** Cấu trúc một mình mang bao nhiêu tín hiệu? Đây là con số còn thiếu
trong cả RoBep và PatchEpi, và là ô nên chạy trước: nếu nó ≈ tỉ lệ dương thì khỏi
cần chạy `residual`.

**Cấu hình.** `configs/geom_only.yaml`, `arch=geom_only`,
`channels.enabled=[residue_onehot, rsa, surface_geometry]` (33 chiều),
`use_sequence_embedding=false` → **không đọc embedding**. 5 fold cluster_kfold,
`max_epochs: 40`, `patience: 10`.

**Kết quả.** Tỉ lệ dương 0,1334.

| | AP | AUROC | MCC | F1 |
|---|---|---|---|---|
| trung bình 5 fold | 0,2404 ± 0,0183 | 0,6799 ± 0,0362 | 0,1754 ± 0,0249 | 0,3111 ± 0,0097 |
| gộp + bootstrap | **0,2341 [0,2208, 0,2478]** | | 0,1832 [0,1658, 0,1987] | |

| fold | AP | tỉ lệ dương | AP/tỉ lệ | AUROC |
|---|---|---|---|---|
| 0 | 0,2678 | 0,1164 | 2,30× | 0,738 |
| 1 | 0,2289 | 0,1481 | 1,55× | 0,648 |
| 2 | 0,2428 | 0,1371 | 1,77× | 0,684 |
| 3 | 0,2433 | 0,1374 | 1,77× | 0,678 |
| 4 | 0,2192 | 0,1352 | 1,62× | 0,652 |

Hội tụ: epoch tốt nhất 14 / 30 / 28 / 34 / 23. Fold1 và fold3 chạm trần 40 epoch
nhưng val_ap đã phẳng ở các epoch cuối (fold3: đỉnh 0,2934 ở epoch 34, 5 epoch cuối
0,290–0,291), nên **trần không bóp kết quả**. Loss 0,348 → 0,236.

**Kết luận.** Cấu trúc một mình mang tín hiệu thật. AP gấp **1,8×** tỉ lệ dương,
cả 5 fold đều vượt (thấp nhất 1,55×), CI `[0,2208–0,2478]` cách xa 0,1334. Không
phải trường hợp "cấu trúc không mang tín hiệu dùng được" → đáng chạy tiếp.

### Lần 2 — baseline sklearn theo từng residue

2026-12-10 · `runs/baselines_sklearn/` · `scripts/baselines_sklearn.py`

**Ý tưởng.** Trong con số 0,2341 kia, bao nhiêu phần là thứ đoán được **tầm
thường** từ RSA và loại residue? Mốc để trừ. Dùng chính `fold_list`,
`split_train_val`, `best_threshold`, `compute_metrics` của dự án nên cùng fold,
cùng tập residue, cùng giao thức ngưỡng **theo cấu tạo**.

Hai họ mô hình, vì một mình logistic hồi quy thì baseline yếu giả tạo: `logreg`
(sàn tuyến tính) và `histgb` (sàn tốt nhất **không cần đồ thị**).

**Kết quả.** AP gộp, bootstrap theo kháng nguyên, tỉ lệ dương 0,1334:

| baseline | AP [CI 95%] | AUROC |
|---|---|---|
| ngẫu nhiên | 0,1334 | 0,500 |
| logreg / rsa | 0,1469 [0,1392–0,1563] | 0,537 |
| logreg / one-hot | 0,1493 [0,1412–0,1588] | 0,537 |
| logreg / rsa+one-hot | 0,1554 [0,1474–0,1649] | 0,550 |
| logreg / cả 33 | 0,1743 [0,1652–0,1838] | 0,590 |
| histgb / rsa | 0,1426 [0,1343–0,1514] | 0,527 |
| histgb / one-hot | 0,1485 [0,1405–0,1577] | 0,537 |
| histgb / rsa+one-hot | 0,1473 [0,1391–0,1563] | 0,534 |
| histgb / cả 33 | 0,1892 [0,1770–0,1986] | 0,607 |

Đóng góp biên của 10 chiều `surface_geometry`, **theo cặp từng kháng nguyên**:

```
logreg: all33 − rsa+onehot → TB +0,0052, trung vị −0,0028, thắng 343/718, p = 0,858
histgb: all33 − rsa+onehot → TB +0,0295, trung vị +0,0176, thắng 425/718, p = 5,3e-12
```

**Kết luận.**

1. **RSA gần như vô dụng** — AP 0,147 so với ngẫu nhiên 0,1334, AUROC 0,537. Với
   RSA là đặc trưng kinh điển của dự đoán epitope, đây là số nên đưa vào bài.
   One-hot cũng vậy (AUROC 0,537), và **cộng hai cái lại gần như không cộng thêm
   gì** (0,147–0,155). Mốc để trừ là **0,155**.
2. **Thông tin trong `surface_geometry` nằm hoàn toàn ở tương tác phi tuyến.**
   Tuyến tính cho p = 0,858 và trung vị âm; cây cho p = 5,3e-12. Không có hướng
   tuyến tính nào trong 10 chiều đó phân biệt được epitope.
3. Dấu hiệu cùng hướng: `histgb/rsa+onehot` (0,1473) **thấp hơn**
   `logreg/rsa+onehot` (0,1554) — mô hình mạnh hơn lại kém hơn trên tập đặc trưng
   gần như không có tín hiệu (overfit). Nhưng trên 33 chiều thì histgb vượt rõ.

→ **Không được dùng logistic hồi quy làm baseline duy nhất.** Nếu chỉ chạy logreg,
phép trừ ra +0,0189 gộp nhưng p = 0,86, và kết luận sai rằng kênh hình học vô dụng.

### Lần 3 — `geom_only` 23 chiều (bỏ `surface_geometry`)

2026-12-10 21:25–21:38 (13 phút) · `runs/geom23_no_surfgeom/`

**Ý tưởng.** Phép trừ `geom_only − (rsa+one-hot)` trộn **hai** thay đổi: thêm 10
chiều hình học, **và** đổi từ hồi quy từng residue sang GNN có đồ thị. Phải tách.
Ô này giữ nguyên mô hình, chỉ bỏ 10 chiều → đóng góp biên của kênh hình học
**cùng họ mô hình**.

**Cấu hình.** Y hệt Lần 1, chỉ khác `--set channels.enabled=["residue_onehot","rsa"]`.

**Kết quả.**

| | AP | AUROC | MCC |
|---|---|---|---|
| trung bình 5 fold | 0,2184 ± 0,0096 | 0,6520 ± 0,0324 | 0,1515 ± 0,0283 |
| gộp + bootstrap | **0,2164 [0,2031, 0,2299]** | | 0,1571 [0,1401, 0,1726] |

Từng fold: 0,2163 / 0,2189 / 0,2194 / 0,2322 / 0,2052.

**Kết luận.** Khoảng tin cậy **chồng lấn** với 33 chiều (`[0,2208–0,2478]` vs
`[0,2031–0,2299]`), nên không kết luận được từ số gộp → cần phép so theo cặp
(Lần 4).

### Lần 4 — so theo cặp: GNN 33 chiều vs GNN 23 chiều

2026-12-10 · `scratchpad/paired_gnn33_vs_gnn23.py` (nạp lại checkpoint, dự đoán lại)

**Ý tưởng.** Hai ô đo trên **đúng cùng tập residue**, nên phép kiểm đúng là theo
cặp, không phải so hai khoảng tin cậy độc lập. Script assert `y` và nhóm trùng khớp
giữa hai run trước khi so — nếu lệch thì phép so vô nghĩa.

**Kết quả.** Từng fold, 33 chiều thắng cả 5/5: +0,0515 / +0,0099 / +0,0234 /
+0,0111 / +0,0140.

```
AP theo cặp từng kháng nguyên, n = 718
  trung bình +0,0048      trung vị +0,0057
  thắng      373/718  (51,9%)
  Wilcoxon   p = 0,249
  CI 95%     [−0,0078, +0,0165]      ← CHỨA 0
```

**Kết luận.** **Mười chiều `surface_geometry` không làm gì bên trong GNN.** 51,9%
là gần như tung đồng xu.

Vì sao AP gộp tăng (+0,0177) mà theo cặp không: **AP gộp** trộn chung residue của
718 kháng nguyên nên thưởng cả việc xếp hạng **giữa các kháng nguyên**; **AP từng
kháng nguyên** chỉ đo xếp hạng **trong một** kháng nguyên. `surface_geometry` giúp
cái thứ nhất, không giúp cái thứ hai — mà cái thứ hai mới là bài toán thật khi
dùng. Đây cũng là chuẩn dự án tự chọn (`bootstrap_unit: antigen`, và
`paired_deltas` dùng AP theo kháng nguyên).

### Lần 5 — so theo cặp: GNN 33 chiều vs histgb 33 chiều

2026-12-10 21:41 · `scratchpad/paired_gnn_vs_sklearn.py`

**Ý tưởng.** Câu hỏi bắt buộc tiếp theo: đóng góp của **đồ thị** có cũng chỉ là
hiệu ứng xếp hạng giữa các kháng nguyên? Nếu có, thì phát biểu "cấu trúc mang tín
hiệu dùng được" phải viết yếu đi đáng kể. Cùng đặc trưng (33 chiều), chỉ khác có
đồ thị hay không.

**Kết quả.**

| fold | GNN 33 | histgb 33 |
|---|---|---|
| 0 | 0,2678 | 0,1813 |
| 1 | 0,2289 | 0,1893 |
| 2 | 0,2428 | 0,1895 |
| 3 | 0,2433 | 0,2043 |
| 4 | 0,2192 | 0,1814 |

Gộp: GNN AP 0,2341 AUROC 0,6733; histgb AP 0,1877 AUROC 0,6088.

```
AP theo cặp từng kháng nguyên, n = 718
  trung bình +0,0549      trung vị +0,0268
  thắng      432/718  (60,2%)
  Wilcoxon   p = 8,7e-15
  CI 95%     [+0,0436, +0,0663]      ← KHÔNG chứa 0
```

**Kết luận.** Đồ thị đóng góp thật và rất chắc, kể cả trong từng kháng nguyên.
Đây là đóng góp đo được chắc chắn nhất tới giờ.

### Lần 6 — `seq_only` + `residual`, 5 fold — LẦN ĐẦU DÙNG ESM-C

2026-12-10 22:36–22:46 (10 phút) · `runs/seq_residual/`

**Ý tưởng.** Câu hỏi gốc của dự án: cấu trúc **bổ sung** hay **trùng lặp** với mô
hình ngôn ngữ? Lần đầu nhánh `f_seq` được huấn luyện.

**Cấu hình.** `configs/base.yaml`, `--cells seq_only residual`,
`--set data.num_workers=4`. Hai ô **một lệnh**, vì `residual` dùng lại đúng
checkpoint `seq_only` của cùng fold làm `f_seq` đóng băng → ngân sách của `g`
bằng hai ô kia. `channels` 33 chiều, khớp Lần 1 nên so được với 0,2341.

`num_workers=4` không đổi kết quả (`featurize` tất định, thứ tự shuffle do
generator ở tiến trình chính), chỉ đổi tốc độ: 10 phút cho 10 ô.

**Kết quả.**

| ô | AP (5 fold) | AP gộp [CI] | MCC gộp | AUROC |
|---|---|---|---|---|
| `seq_only` | 0,2704 ± 0,0137 | 0,2606 [0,2432, 0,2795] | 0,1901 | 0,6851 |
| `residual` | 0,2731 ± 0,0119 | 0,2663 [0,2487, 0,2861] | 0,2009 | 0,6905 |

| fold | `seq_only` | `residual` | hiệu |
|---|---|---|---|
| 0 | 0,2763 | 0,2770 | +0,0007 |
| 1 | 0,2604 | 0,2684 | +0,0080 |
| 2 | 0,2912 | 0,2912 | **0,0000** |
| 3 | 0,2673 | 0,2694 | +0,0021 |
| 4 | 0,2571 | 0,2594 | +0,0023 |

`residual` đổi cán cân precision/recall: precision 0,2568 → **0,2761**, recall
0,4146 → **0,3860**. Nhánh hình học làm mô hình **sắc hơn, không rộng hơn**.

**`zero_init_output` hoạt động đúng thiết kế** — val_ap epoch 1 của `residual`
trùng `seq_only`: fold0 0,2968 vs 0,2967; fold3 0,3074 vs 0,3074; fold4 0,2666 vs
0,2664. Phần dư thật sự khởi điểm từ 0.

Trên val, `g` đóng góp ở 4/5 fold: fold1 0,3141 → **0,3415**, fold3 0,3074 →
0,3175, fold4 0,2666 → 0,2771, fold0 0,2968 → 0,2983. Fold2: 0,2337 → 0,2337.

**Kết luận.** Xem Lần 7 — hiệu AP gộp không đọc được một mình.

### Lần 7 — phân bố hiệu `residual − seq_only`

2026-12-10 · `scratchpad/paired_resid.py`

**Ý tưởng.** Dòng `paired_deltas` của runner in `thắng 319/718, p = 2,47e-03` —
319/718 là **44,4%, dưới một nửa**, mà p lại có ý nghĩa. Wilcoxon **bỏ ca hòa**,
nên phải biết số ca hòa mới đọc được p. Và fold2 cho AP trùng khít 4 chữ số giữa
hai ô, cần biết vì sao.

**Kết quả.**

```
718 kháng nguyên:  thắng 319   thua 261   HÒA 138  (19,2%)
                   trung bình +0,00334   trung vị +0,00000

Chỉ 580 kháng nguyên mà g thay đổi được kết quả:
   thắng 319/580 = 55,0%
   trung bình +0,00414   trung vị +0,00152
   Wilcoxon p = 2,47e-03
   CI 95% [+0,00106, +0,00731]      ← không chứa 0
```

| fold | hòa | thắng | thua | hiệu TB | ‖Δdự đoán‖ max |
|---|---|---|---|---|---|
| 0 | 2 | 82 | 60 | +0,00187 | 0,1007 |
| 1 | 0 | 82 | 62 | +0,00955 | 0,1471 |
| **2** | **136** | 2 | 6 | +0,00002 | **0,0075** |
| 3 | 0 | 79 | 64 | +0,00388 | 0,2171 |
| 4 | 0 | 74 | 69 | +0,00137 | 0,1944 |

**Fold2 là ngoại lệ thật.** `g` thay đổi dự đoán tối đa 0,0075 so với 0,10–0,22 ở
bốn fold kia; chuẩn trọng số lớp cuối |w| = 0,0144 so với 0,05–0,11. `g` **không**
bằng 0 nhưng nhỏ tới mức không đổi được thứ tự xếp hạng — mà AP chỉ phụ thuộc thứ
tự. Early stopping chọn checkpoint `g` còn sát 0 vì `g` không cải thiện val trong
fold đó. Hệ quả: fold2 gần như không góp thông tin, hiệu lực thật đến từ 4 fold.

**Kết luận TẠI THỜI ĐIỂM ĐÓ.** "Trùng lặp, với một phần bổ sung nhỏ" — **đã bị
bác bỏ** bởi §5 Lần 9–13. Xem §6.9.

### Lần 8 — chẩn đoán fold2: FOLD CHẾT, cơ chế xác định

2026-12-10 · `scratchpad/diag_fold2.py`, `rerun_fold2_diag.py`, `paired_4fold.py`

**Ý tưởng.** 136/144 kháng nguyên của fold2 hòa tuyệt đối với `seq_only`. Giả
thuyết: `g` không rời khởi tạo zero-init, tức fold **chết** chứ không phải fold
không có tín hiệu.

**Kết quả 1 — `g` sụp về HẰNG SỐ.**

| fold | std(g_logits) | khoảng g | std(g)/std(seq) | std(seq_logits) | corr(g,y) |
|---|---|---|---|---|---|
| 0 | 0,0824 | −0,100 … +0,408 | 0,061 | 1,354 | −0,013 |
| 1 | 0,1687 | −0,475 … +0,594 | 0,313 | 0,538 | 0,113 |
| **2** | **0,000274** | **−0,0301 … −0,0285** | **0,0001** | **2,640** | 0,0008 |
| 3 | 0,2134 | −0,891 … +0,203 | 0,156 | 1,371 | 0,071 |
| 4 | 0,2301 | −0,794 … +0,708 | 0,140 | 1,644 | 0,028 |

fold2 xuất ra −0,0289 ± 0,0003 cho **mọi** residue. Cộng hằng số vào mọi logit ⇒
thứ tự xếp hạng bất biến ⇒ AP y nguyên; ngưỡng chọn trên val hấp thụ hằng số ⇒
MCC/F1 cũng y nguyên. Giải thích **chính xác** 136 ca hòa.

**Kết quả 2 — KHÔNG phải `patience`/`max_epochs`.** Chạy lại đúng fold2 ô
`residual`, tắt early stopping, 120 epoch (gấp 6 ngân sách gốc), giữ nguyên mọi
siêu tham số:

```
ep    loss   val_ap   |grad head|  |grad body|  |w head|  std(g_val)
  1  0.0111  0.2337     3.36e-02     5.95e-05   0.00258   0.000752
 40  0.0118  0.2337     8.90e-03     1.11e-04   0.02780   0.000008
120  0.0114  0.2337     7.32e-03     1.79e-04   0.05160   0.000026
```

`val_ap` đứng **đúng 0,2337 suốt 120 epoch**. `|w head|` leo tới 0,0516 (ngang
fold0) nhưng `std(g)` **giảm** 30 lần — trọng số head lớn lên mà đầu ra càng hằng
số hơn. `|grad body|` nhỏ hơn `|grad head|` **100 lần** từ đầu đến cuối.

**Cơ chế, ba bước.**
1. fold2 có `std(seq_logits) = 2,64`, cao nhất 5 fold → `f_seq` tự tin nhất.
2. Focal loss `(1−p)^γ`, `gamma=2`, dập gradient ở residue đã phân loại tốt →
   `loss = 0,0111`, thấp hơn `geom_only` trên **cùng fold** 20 lần (0,2288).
3. `zero_init_output` buộc mọi gradient tới phần thân `g` chảy qua
   `head.3.weight = 0`. Gradient đã bị dập nên `head.3` lớn lên quá chậm để mở
   đường → phần thân không học phân biệt residue → `head(h)` ra hằng số.

**KHÔNG phải thuộc tính dữ liệu:** `geom_only` trên đúng fold2, đúng dữ liệu, đúng
kiến trúc `g` → học bình thường, test AP **0,2428** (§5 Lần 1).

**Kết quả 3 — loại fold2 KHÔNG đổi kết luận.**

| | 5 fold | 4 fold (loại fold2) |
|---|---|---|
| tỉ lệ dương | 0,1334 | 0,1326 |
| `seq_only` AP | 0,2606 [0,2432–0,2795] | 0,2573 [0,2399–0,2773] |
| `residual` AP | 0,2663 [0,2487–0,2861] | 0,2652 [0,2464–0,2857] |
| **hiệu AP gộp** | **+0,0057** | **+0,0079** |
| ca hòa | 138 | **2** |
| thắng / không hòa | 319/580 = 55,0% | 317/572 = 55,4% |
| hiệu TB theo cặp | +0,00414 | +0,00419 |
| trung vị | +0,00152 | +0,00164 |
| Wilcoxon p | 2,47e-03 | 2,54e-03 |
| CI 95% | [+0,00106, +0,00731] | [+0,00102, +0,00727] |

Phép kiểm theo cặp **gần như không đổi một chữ số**, vì fold2 đóng góp toàn ca hòa
mà Wilcoxon vốn đã bỏ. Fold chết **không làm lệch** phép kiểm theo cặp; nó chỉ làm
loãng AP gộp.

**Kết luận.** Fold2 là fold chết do lỗi tối ưu hoá có chẩn đoán, không phải do dữ
liệu. **Con số trung thực hơn cho AP gộp là +0,0079** (4 fold mà `g` thật sự
huấn luyện). Nên báo 4 fold làm số chính, nêu rõ lý do loại, và ghi kèm số 5 fold
để thấy kết luận bất biến — cách này chặn được phản biện "bỏ fold không thuận lợi".

**Không tồn tại cách sửa giữ nguyên giao thức cho riêng fold2**: nguyên nhân là
tương tác loss × khởi tạo, nên mọi cách sửa (bỏ `zero_init_output`, giảm `gamma`,
nâng `lr` riêng cho `g`) đổi luật cho cả ô và đòi chạy lại cả 5 fold.

### Lần 9 — probe ESM-C → logit `geom_only`: ĐẢO NGƯỢC KẾT LUẬN CHÍNH

2026-12-10 · `scratchpad/probe_esmc_to_geom.py` · không huấn luyện mô hình mới

**Ý tưởng.** Mọi phép đo trùng lặp tới giờ đi qua ô `residual`, tức đi qua bộ tối
ưu giai đoạn 2 — mà §5 Lần 8 vừa chứng minh bộ tối ưu đó **thiên lệch chống `g`**
(focal loss dập gradient khi `f_seq` tự tin; cơ chế này áp cho **mọi** fold ở mức
khác nhau, `std(seq_logits)` 0,54–2,64, không riêng fold2).

Phép đo thay thế, **không phụ thuộc tối ưu giai đoạn 2**: hồi quy ridge từ
embedding ESM-C 2560 chiều của một residue ra **chính `g_logits`** mà `geom_only`
tính cho residue đó. ESM-C có chứa sẵn hàm mà `geom_only` học được không?

**Giao thức.** Fit trên `train_sub` (492), chọn α trên `val_sub` (82) từ grid
1e1…1e6, báo trên `test` (144). Dùng `fold_list`/`split_train_val` của dự án nên
cùng fold theo cấu tạo. Giải bằng phương trình chuẩn (`XᵗX` 2560×2560) để thử mọi
α gần như miễn phí. Model `geom_only` dựng từ config gốc (`seq_dim = 0`) còn loader
từ config đã bật cờ embedding — `Batch` mang embedding mà `g` vẫn bỏ qua, không có
đường nào cho embedding lọt vào `g`.

**Kết quả.**

| fold | α | R² test | Spearman gộp | Spearman **trong từng kháng nguyên** (trung vị) |
|---|---|---|---|---|
| 0 | 1e4 | +0,4327 | 0,6499 | 0,4027 |
| 1 | 1e2 | +0,2642 | 0,4830 | 0,2361 |
| 2 | 1e4 | +0,3973 | 0,5763 | 0,3100 |
| 3 | 1e3 | +0,3226 | 0,4588 | 0,2615 |
| 4 | 1e3 | +0,2990 | 0,5492 | 0,2733 |

```
R²                                  0.3432 ± 0.0699
Spearman gộp                        0.5434 ± 0.0762
Spearman trong từng kháng nguyên    0.2967 ± 0.0649
ĐỐI CHỨNG hoán vị:  R² −0.0004 ± 0.0004   Spearman −0.0039 ± 0.0109
```

Đối chứng âm về đúng 0 → mọi thứ trên 0 là tín hiệu thật, không phải artefact của
số chiều.

**Kết luận: phát biểu "~94% tín hiệu hình học đã nằm trong ESM-C" PHẢI RÚT LẠI.**

R² = 0,34 nghĩa là **66% phương sai đầu ra của `geom_only` không giải thích được
từ ESM-C**; Spearman xếp hạng trong từng kháng nguyên — đúng bài toán thật — chỉ
**0,2967**. Đây là trùng lặp **một phần, ở đầu thấp của dải**.

Con số 94% được suy ra bằng `+0,0057 / +0,1007`, phép chia **ngầm giả định giai
đoạn 2 đã trích xuất hết những gì trích xuất được**. Probe cho thấy giả định đó
sai. Ba số giờ nhất quán theo cách khác:

| | |
|---|---|
| `geom_only` một mình | 0,2404 ± 0,0183 — hình học có tín hiệu thật |
| ESM-C giải thích `geom_only` | R² 0,34, Spearman nội bộ 0,30 — **không** trùng lặp phần lớn |
| `residual` thêm được | +0,0027 ± 0,0032 — gần như không gì |

Hai số đầu nói "còn thông tin để lấy", số thứ ba nói "không lấy được". Khoảng cách
giữa chúng là **thất bại tối ưu hoá**, không phải trùng lặp.

**Hai giới hạn, cắt ngược chiều nhau.**
- **Ridge là tuyến tính.** R² = 0,34 chỉ chứng minh thông tin **không giải mã được
  bằng hàm tuyến tính**, không chứng minh nó **không có** trong ESM-C. Suy luận
  chỉ chắc một chiều: R² cao là bằng chứng mạnh cho trùng lặp; R² thấp là bằng
  chứng **yếu hơn** cho không-trùng-lặp. Cần thêm probe MLP để khoá.
- **Target trên train là in-sample** (model fold đó đã huấn luyện trên chính các
  kháng nguyên đó), nên R² bị **đẩy lên**. R² thật có thể còn thấp hơn 0,34.

---

## 6. Kết luận tổng hợp

### 6.1 KẾT QUẢ CAO NHẤT hiện tại

**`seqSmooth + geom(53 hoặc 39 chiều)`**: làm trơn `seq` 1 bước địa tuyến **trước**,
rồi gộp logit nhánh hình học. Mốc nền là `seq_only` huấn luyện bằng **BCE** (đối
chứng (A), §6.2). Tỉ lệ dương 0,1348 ± 0,0115. `runs/best_pipeline/`.

| biến thể | AP | AUPRC | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| **`+geom53_bce`** | **0,3330 ± 0,0238** | 0,3327 ± 0,0239 | **0,7479 ± 0,0336** | **0,3716 ± 0,0137** | **0,2602 ± 0,0262** |
| **`+geom39_bce`** | 0,3308 ± 0,0207 | 0,3306 ± 0,0208 | 0,7448 ± 0,0341 | 0,3680 ± 0,0156 | 0,2539 ± 0,0272 |
| `+geom33_bce` | 0,3185 ± 0,0214 | 0,3183 ± 0,0214 | 0,7357 ± 0,0344 | 0,3528 ± 0,0215 | 0,2397 ± 0,0215 |
| `+geom33_focal` | 0,3173 ± 0,0165 | 0,3170 ± 0,0165 | 0,7336 ± 0,0330 | 0,3566 ± 0,0090 | 0,2409 ± 0,0151 |
| `seqSmooth` | 0,2978 ± 0,0093 | 0,2976 ± 0,0093 | 0,7099 ± 0,0306 | 0,3143 ± 0,0521 | 0,2175 ± 0,0294 |
| `seq_bce` (nền) | 0,2755 ± 0,0125 | 0,2751 ± 0,0126 | 0,6905 ± 0,0305 | 0,3210 ± 0,0122 | 0,1990 ± 0,0170 |

```
seq_bce (ESM-C, BCE)                      0.2755
+ làm trơn 1 bước địa tuyến                0.2978   +0.0223
+ gộp logit hình học 33 chiều              0.3185   +0.0207
+ kênh giàu hơn (backbone_dihedral…)       0.3330   +0.0145
                                          ──────────────────
                                          tổng +0.0575 ± 0.0213  (+20,9%)
```

5/5 fold dương (+0,0549 / +0,0290 / +0,0815 / +0,0750 / +0,0469). AP = **2,47×** mức
ngẫu nhiên. Theo cặp vs `seqSmooth`: `+geom53` thắng 61,6%, TB +0,02818, **p = 3,5e-14**.

**`geom53` so với `geom39` không phân biệt được** (chênh +0,0022, nhỏ hơn std cả hai).
**Khuyến nghị dùng `geom39`**: cùng kết quả với 14 chiều ít hơn, và `backbone_dihedral`
có cơ sở riêng rõ ràng (p = 3,9e-04) còn 4 kênh kia không.

**Chỉ hai bước đầu không huấn luyện gì** (mỗi bước một trọng số vô hướng chọn trên
val). Bước thứ ba **cần huấn luyện lại** `g` với 39/53 chiều đầu vào.

> **Hai lần sửa số:** bản đầu báo +0,0458 với mốc `seq_only` focal; đối chứng (A) cho
> thấy BCE nâng nền lên 0,2755 → +0,0418; rồi kênh mới đưa lên **+0,0575**.

### 6.2 Ba đối chứng — tất cả đã qua

**(A) `seq_only` + BCE** (huấn luyện thật, 5 fold): AP 0,2755 ± 0,0125 so với focal
0,2704 ± 0,0137 → **+0,0051**. BCE giúp `f_seq` ít hơn hẳn mức giúp `g` (+0,0235) —
hợp lý vì `f_seq` là MLP per-residue, không có phần thân bị `zero_init` chặn gradient.
Hệ quả: mốc nền nhích lên, con số của dự án giảm từ +0,0458 xuống +0,0418.

**(B) `geom_only` + hoán vị `node_feat`** (huấn luyện thật, 5 fold):

```
geom_only thật      AP 0.2404 ± 0.0183   AUROC 0.6799   MCC 0.1754
geom_only hoán vị   AP 0.2099 ± 0.0079   AUROC 0.6321   MCC 0.1122
ngẫu nhiên              0.1348
```

Phá liên kết đặc trưng-đỉnh ↔ vị trí mà **vẫn giữ 71%** tín hiệu trên ngẫu nhiên
(0,0751/0,1056). Vì `edge_attr` không bị động tới, 71% đó đến từ hình học ở **cạnh**.
Đây là phép đo **thứ ba** cùng kết luận "tín hiệu ở CẠNH, không ở ĐỈNH", cùng với
`surface_geometry` p = 0,25 và đồ thị p = 8,7e-15.

**(C) Gộp hình học ĐÃ PHÁ — đối chứng cho phát biểu về gộp logit:**

```
seqSmooth            0.2978 ± 0.0093
seqSmooth+geom       0.3173 ± 0.0165   +0.0195 ± 0.0105   thắng 56.3%  p=1.41e-04
seqSmooth+geomPerm   0.3033 ± 0.0123   +0.0055 ± 0.0050   thắng 53.6%  p=0.521
```

Gộp một mô hình thứ hai **đã bị phá** cho +0,0055, **không có ý nghĩa** (p = 0,52),
theo cặp còn trung bình **âm**. **Phản biện "chỉ là đa dạng ensemble" bị chặn.**
Chi tiết: fold4 val chọn trọng số **0,00** cho `geomPerm` — giao thức val tự loại
mô hình vô dụng.

**Thứ tự quan trọng:** làm trơn TRƯỚC rồi gộp cho F1 **0,3636**, trong khi mọi biến
thể gộp-trước-làm-trơn-sau kẹt ở F1 ~0,35. Đây là biến thể **duy nhất** nâng cả
quyết định sau ngưỡng, không chỉ xếp hạng.

Lưu ý: AUPRC lệch AP 0,0003 ở mọi phương pháp — **không phải hai bằng chứng độc
lập**, đừng báo cả hai như hai xác nhận.

### 6.3 Phân rã: làm trơn và hình học BỔ SUNG nhau

Đối chứng then chốt — hình học có phải chỉ là làm trơn?

```
seq                    0.2704 ± 0.0137
seq + làm trơn         0.2955 ± 0.0220    +0.0251   (CHỈ làm trơn)
fused (seq+geom)       0.3018 ± 0.0242    +0.0314   (CHỈ hình học)
seqSmooth + geom       0.3162 ± 0.0260    +0.0458   (cả hai)
```

Trùng lặp thì gộp cả hai chỉ cho ≈ +0,0314. Thực tế **+0,0458**:
- **hình học thêm +0,0207 lên trên `seq` ĐÃ làm trơn** → không phải chỉ là làm trơn;
- làm trơn thêm +0,0144 lên trên `fused` → không phải chỉ là hình học;
- chồng lấn ~19% (0,0251 + 0,0314 = 0,0565 vs 0,0458 thực tế).

Đây là bằng chứng **mạnh nhất** cho tính bổ sung của cấu trúc trong cả dự án.

### 6.4 Hai kết quả ÂM về bối cảnh lân cận

**1. Không phép biến đổi bối cảnh phức tạp nào thắng trung bình 1 bước.** 13 biến
thể `fused+*` nằm trong 0,3060–0,3142 — biên độ 0,008, nhỏ hơn std 0,027:

```
fused+mean1   0.3142   ← đơn giản nhất, A_norm @ p
fused+kern4   0.3140   nhân Gauss trên khoảng cách địa tuyến
fused+maxnb   0.3137   max lân cận
fused+diff0.5 0.3134   lan truyền 10 bước (label propagation)
fused+multi   0.3124   hồi quy logistic 5 đặc trưng
fused+kern12  0.3060
```

Lan truyền, nhân Gauss địa tuyến, max lân cận, kết hợp nhiều đặc trưng — **không
cái nào hơn một dòng code**. Đừng đầu tư thêm vào hướng này.

**2. Chọn nhiều phương án trên val 82 kháng nguyên gây overfit val THẬT.**
`seq+multi` (logreg 6 tham số chọn trên val) = 0,2904, **kém** `seq+mean1` = 0,2955.
Rủi ro đã nêu trước khi chạy và đã xảy ra. Khi báo họ biến thể này, con số đáng tin
là **nhóm** ("làm trơn giúp ~+0,025"), không phải biến thể quán quân cụ thể.

F1 của nhóm `seq+*` rất bất ổn (`seq+mean3`: 0,3010 ± **0,0776**) — ngưỡng chọn trên
val không ổn định khi làm trơn mạnh trên điểm thuần per-residue.

Tham số chọn từng fold (để thấy độ ổn định):

```
fold   w_geom   b(seq+mean1)   w2(seqSmooth+geom)
0      0.70     0.65           0.55
1      0.30     0.55           0.25
2      0.75     0.60           0.70
3      0.60     0.60           0.45
4      0.75     0.75           0.60
```

`b` ổn định (0,55–0,75). `w_geom`/`w2` nhảy mạnh ở fold1 — cùng fold mà mọi phương
pháp cải thiện ít nhất (+0,0247).

### 6.5 Bảng phân rã ba ô

Số chính là **mean ± std qua 5 fold** (std mẫu, `ddof=1`), CI bootstrap theo kháng
nguyên ghi kèm. Tỉ lệ dương **0,1348 ± 0,0115** — nó cũng biến thiên giữa các fold
(0,1164 ở fold0 đến 0,1481 ở fold1), nên mốc ngẫu nhiên không phải hằng số.

| ô | AP (mean ± std) | AP gộp [CI] | AUROC | MCC |
|---|---|---|---|---|
| ngẫu nhiên | 0,1348 ± 0,0115 | 0,1334 | 0,500 | — |
| `geom_only` 33 chiều | 0,2404 ± 0,0183 | 0,2341 [0,2208, 0,2478] | 0,6799 ± 0,0362 | 0,1754 ± 0,0249 |
| `geom_only` 23 chiều | 0,2184 ± 0,0096 | 0,2164 [0,2031, 0,2299] | 0,6520 ± 0,0324 | 0,1515 ± 0,0283 |
| `seq_only` | 0,2704 ± 0,0137 | 0,2606 [0,2432, 0,2795] | 0,6851 ± 0,0268 | 0,1932 ± 0,0241 |
| `residual` | 0,2731 ± 0,0119 | 0,2663 [0,2487, 0,2861] | 0,6905 ± 0,0232 | 0,2020 ± 0,0189 |

Hiệu `residual − seq_only` tính theo từng fold: **0,0027 ± 0,0032** (5 fold) /
**0,0033 ± 0,0032** (4 fold, loại fold2). **Độ lệch chuẩn lớn hơn trung bình**, và
hiệu bị fold1 chi phối (+0,0081 so với +0,0008…+0,0023 ở ba fold kia).

> **CẢNH BÁO — phát biểu cũ đã bị rút lại.** Bản trước của mục này viết "~94% tín
> hiệu hình học đã nằm sẵn trong mô hình ngôn ngữ", suy từ `+0,0057 / +0,1007`.
> **Phép chia đó không đứng được**: nó ngầm giả định giai đoạn 2 đã trích xuất hết
> những gì trích xuất được, mà §5 Lần 8 (fold chết) và §5 Lần 9 (probe R² = 0,34)
> chứng minh giả định đó sai. Xem §6.9.

### 6.6 Mọi hiệu ứng, cùng một thước đo

Tất cả theo **AP từng kháng nguyên, so theo cặp, Wilcoxon** — chuẩn của chính dự án:

| so sánh | câu hỏi | hiệu TB | thắng | p |
|---|---|---|---|---|
| GNN33 − histgb33 | **đồ thị**, cùng đặc trưng | **+0,0549** | 60,2% | **8,7e-15** |
| histgb33 − histgb23 | kênh hình học, **không** đồ thị | +0,0295 | 59,2% | **5,3e-12** |
| GNN33 − GNN23 | kênh hình học, **có** đồ thị | +0,0048 | 51,9% | 0,25 |
| **residual − seq_only** | **cấu trúc thêm vào ESM-C** | **+0,0041** | 55,0%\* | **2,5e-03** |

\* trên 580 kháng nguyên `g` thay đổi được kết quả; 138 ca hòa, 136 trong đó từ fold2.

Chú ý: đóng góp của cấu trúc lên trên ESM-C (+0,0041) **cùng độ lớn với thứ đã bị
kết luận là không đáng kể** (`surface_geometry`, +0,0048), chỉ khác là lần này có ý
nghĩa thống kê. Có thật, nhưng nhỏ.

Theo họ mô hình, không có ESM-C:

```
ngẫu nhiên                      0,1334
rsa + one-hot        (histgb)   0,1473    +0,014
+ surface_geometry   (histgb)   0,1877    +0,040
+ đồ thị             (GNN)      0,2341    +0,046
```

### 6.7 Ba phát biểu đứng được

1. **RSA và loại residue gần như vô dụng.** AP 0,1492 ± 0,0132 (chỉ RSA) so với
   ngẫu nhiên 0,1348 ± 0,0115; AUROC 0,5373 ± 0,0094. Cộng với one-hot thành
   0,1574 ± 0,0096 — gần như không cộng thêm gì. RSA là đặc trưng kinh điển của
   bài toán này, nên đây là con số đáng công bố.
2. **Ngữ cảnh không gian qua đồ thị bất biến là nơi có tín hiệu hình học.**
   +0,0549 AP mỗi kháng nguyên, 60,2% kháng nguyên, p = 8,7e-15. Đây là hiệu ứng
   đo được chắc chắn nhất của dự án.
3. **Mười chiều `surface_geometry` ở đỉnh là dư thừa khi đã có đồ thị** (p = 0,25,
   thắng 51,9%). Chúng *có* giá trị khi không có đồ thị (p = 5,3e-12), nên thông
   tin là thật — nhưng GNN đã lấy được nó từ 49 chiều đặc trưng cạnh.
   **Trùng lặp, không vô dụng.**

### 6.8 Phát biểu ĐÃ RÚT LẠI

**"Cấu trúc trùng lặp ~94% với mô hình ngôn ngữ"** — rút lại 2026-12-10 sau §5
Lần 9. Lý do: con số suy từ `+0,0057 / +0,1007`, ngầm giả định giai đoạn 2 đã
trích xuất hết. Probe ridge cho R² = 0,3432 ± 0,0699 và Spearman trong từng kháng
nguyên 0,2967 ± 0,0649 → ESM-C **không** chứa phần lớn hàm mà `geom_only` tính.
Khoảng cách giữa "còn thông tin để lấy" và "`residual` không lấy được" là **thất
bại tối ưu hoá**, không phải trùng lặp.

Phát biểu sai khác, vẫn nên tránh: *"hình học bề mặt đóng góp +0,04"* → đúng là
hình học đóng góp qua **cạnh đồ thị**; mô tả tử hình học ở mức đỉnh trùng lặp với nó.

### 6.9 Câu hỏi gốc: ĐÃ TRẢ LỜI — cấu trúc BỔ SUNG

Trạng thái "đang mở" ở bản trước đã được đóng bởi §5 Lần 10–13. **Năm đường độc
lập cùng chỉ một hướng:**

| bằng chứng | con số | nói gì |
|---|---|---|
| probe ridge ESM-C → `geom_only` | R² 0,3432 ± 0,0699 | ESM-C không chứa 2/3 hàm đó |
| tương quan sai số hai mô hình | 0,1356 (trung vị/kháng nguyên) | hai mô hình sai ở **chỗ khác nhau** |
| oracle chọn `geom_only` | **43,6%** kháng nguyên | mỗi mô hình mạnh ở nhóm kháng nguyên riêng |
| `residual` đổi focal → **BCE** | +0,0262 ± 0,0092 | sửa loss thì lấy được **gấp 10 lần** |
| **gộp logit có trọng số** | **+0,0314 ± 0,0133** | lấy được nhiều nhất, **không huấn luyện gì** |

**Thông tin hình học luôn ở đó.** Bản gốc chỉ lấy được 1/12 của nó
(+0,0027 ± 0,0032) vì focal loss bỏ đói gradient của `g`, không phải vì thông tin
không tồn tại.

Thang đo đầy đủ của mọi cách lấy đã thử:

```
residual, focal (bản gốc)              +0.0027 ± 0.0032
residual, bỏ zero_init                 +0.0042 ± 0.0048
residual, BCE                          +0.0262 ± 0.0092
gộp logit có trọng số (không học)      +0.0314 ± 0.0133
oracle (giới hạn trên)                 +0.0591
```

Phát hiện có giá trị công bố: **cách gộp đơn giản nhất lại hiệu quả nhất.** Tổng có
trọng số của hai logit, trọng số chọn trên val, không thêm một tham số học nào, cho
AP gộp 0,2927 [0,2760–0,3118] so với `seq_only` 0,2606 — và nâng cả AUROC
0,671 → 0,715, MCC 0,190 → 0,230. Theo cặp: thắng 59,8%, p = 3,1e-11.

Lưu ý kỹ thuật: gộp theo **hạng** thì KÉM hơn (0,2474), và `max_rank` còn **hại**
(0,2238, thắng 40,9%). Chuẩn hoá hạng trong từng kháng nguyên phá thông tin so sánh
**giữa** các kháng nguyên, mà AP gộp lại thưởng đúng thông tin đó. Phải gộp ở thang
**logit**.

### 6.10 Quét dung lượng của `g` — KHÔNG cấu hình nào vượt mốc

25 lần huấn luyện thật (5 cấu hình × 5 fold), tất cả dùng **BCE**.
`runs/depth_sweep/`.

| cấu hình | tham số | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| **`L3_H128`** | **362K** | **0,2451 ± 0,0233** | **0,6865 ± 0,0437** | **0,3201 ± 0,0195** | **0,1867 ± 0,0383** |
| `L6_H128` | 703K | 0,2406 ± 0,0170 | 0,6809 ± 0,0428 | 0,3196 ± 0,0203 | 0,1848 ± 0,0406 |
| `L3_H256` | 1,40M | 0,2397 ± 0,0156 | 0,6806 ± 0,0381 | 0,3153 ± 0,0148 | 0,1830 ± 0,0373 |
| `L10_H128` | 1,16M | 0,2393 ± 0,0145 | 0,6802 ± 0,0339 | 0,3072 ± 0,0116 | 0,1736 ± 0,0169 |
| `L6_H256` | 2,72M | 0,2345 ± 0,0149 | 0,6711 ± 0,0431 | 0,3080 ± 0,0203 | 0,1696 ± 0,0458 |

```
hiệu AP so với L3_H128:  L6_H128 −0.0045 ± 0.0077   L3_H256 −0.0053 ± 0.0097
                         L10_H128 −0.0058 ± 0.0151  L6_H256 −0.0106 ± 0.0129
```

**Giảm theo SỐ THAM SỐ, không theo hình dạng.** `L10_H128` (1,16M, sâu) cho 0,2393
và `L3_H256` (1,40M, rộng) cho 0,2397 — chênh 0,0004, cùng một đường cong.

**Không phải oversmoothing**: `std(g_logits)` dao động 1,8–2,4 không theo quy luật
giảm (oversmoothing sẽ co về 0 như fold2, 0,00027). Đường cong `L6`: loss train
1,386 → 0,65 trong khi val_ap chững rồi tụt → **overfit**. `L6_H256` có 47 tham số
cho mỗi residue huấn luyện.

**Giới hạn của kết luận:** ba cấu hình giữa có std **lớn hơn hoặc xấp xỉ** trung
bình (`L6_H128` −0,0045 ± 0,0077). Phát biểu đứng được: **không cấu hình nào vượt
mốc, cấu hình to nhất kém rõ nhất** — không phải "mỗi bước tăng dung lượng hại một
lượng xác định".

Ngoại lệ nhất quán duy nhất: **fold4 hưởng lợi từ dung lượng lớn** ở cả 4 cấu hình
(+0,0060 / +0,0175 / +0,0119 / +0,0087). fold4 là fold khó nhất. Không có lời giải
thích chắc chắn.

**Giả thuyết bị phủ định:** tôi lập luận "làm trơn ngoài vẫn giúp dù `g` có 3 lớp →
trường tiếp nhận quá nhỏ → tăng lớp sẽ giúp". Sai. Lời giải thích đúng: làm trơn bù
cho **`f_seq`** (MLP per-residue, không có ngữ cảnh không gian), không bù cho `g` —
làm trơn `seq_bce` cho +0,0223, gần hết mức tăng.

**Năm phép đo độc lập cùng kết luận "dung lượng không phải thứ đang thiếu":**
`surface_geometry` p = 0,25 · `geom23` vs `geom33` CI chồng lấn · hoán vị
`node_feat` giữ 71% · quét 5 cấu hình không cái nào vượt 362K · BCE +0,0047 (đổi
**bộ tối ưu**, không đổi dung lượng).

### 6.11 Thử 5 kênh đã cài mà CHƯA BAO GIỜ BẬT — 1 thắng, 4 bằng 0

30 lần huấn luyện (6 cấu hình × 5 fold), `geom_only` + BCE, `runs/channel_test/`.
Mốc `base33` dùng lại checkpoint `L3_H128` từ quét độ sâu.

| cấu hình | chiều | AP | hiệu AP | theo cặp |
|---|---|---|---|---|
| **`+backbone_dihedral`** | 39 | **0,2692 ± 0,0232** | **+0,0241 ± 0,0092** | 55,8%, **p = 3,9e-04** |
| `+all5` | 53 | 0,2666 ± 0,0184 | +0,0215 ± 0,0120 | 57,7%, **p = 3,7e-05** |
| `+glycan_sequon` | 37 | 0,2479 ± 0,0223 | +0,0028 ± 0,0121 | 48,6%, p = 0,451 |
| `base33` | 33 | 0,2451 ± 0,0233 | — | — |
| `+hydrophobic_patch` | 36 | 0,2451 ± 0,0208 | **−0,0000 ± 0,0053** | 50,7%, p = 0,935 |
| `+multichain_context` | 37 | 0,2449 ± 0,0168 | −0,0002 ± 0,0189 | 52,1%, p = 0,806 |
| `+electrostatics_coarse` | 36 | 0,2448 ± 0,0247 | −0,0003 ± 0,0063 | 51,5%, p = 0,691 |

**Bốn kênh cho ĐÚNG số 0**, không phải hiệu ứng nhỏ: −0,0000 / −0,0002 / −0,0003 /
+0,0028 với p = 0,69–0,94.

Lý do: `residue_onehot` 21 chiều đã mã hoá đủ loại residue, và điện tích hình thức
cùng chỉ số Kyte-Doolittle là **hàm xác định của loại residue** — biến đổi đơn ánh
của thông tin đã có. Phần "mới" duy nhất là trung bình trong 10/16 Å, mà GNN 3 lớp
làm đúng việc đó.

`backbone_dihedral` mang **cấu trúc bậc hai** (φ/ψ/ω cho biết xoắn α / phiến β /
vòng lặp) — thứ duy nhất trong 5 kênh không phải hàm của (loại residue, khoảng cách
CA, hướng tương đối giữa các residue).

**Sống sót sau khi gộp với ESM-C: ~51%.** +0,0241 khi `geom_only` chạy một mình →
+0,0123 sau gộp (0,3308 − 0,3185, §6.1). Cấu trúc bậc hai **một phần** trùng lặp với
ESM-C — mô hình ngôn ngữ protein dự đoán cấu trúc bậc hai rất tốt — nhưng không
trùng hoàn toàn (p = 6,2e-08). Hiệu ứng co lại này áp cho **mọi** cải thiện của
nhánh hình học: BCE giúp `geom_only` +0,0047 khi riêng, chỉ +0,0012 sau gộp.

**4 kênh "vô ích" không vô hại:** `+all5` có AP không hơn `+backbone_dihedral`
(chênh trong sai số) nhưng **MCC/F1 cao hơn** và p theo cặp mạnh hơn, cả khi thử
riêng và sau khi gộp. Không có lời giải thích chắc chắn.

### 6.11b Cấu trúc bậc hai TƯỜNG MINH (DSSP) — không tái tạo được φ/ψ/ω

20 fold, `geom_only` + BCE, `runs/dssp_test/`. Kênh mới `secondary_structure`
(`epicover/channels/dssp.py`, 10 chiều) qua `pydssp` — **không cần `mkdssp`/sudo**.

**Giả thuyết kiểm:** `backbone_dihedral` giúp *vì* nó mã hoá cấu trúc bậc hai. Nếu
đúng, nhãn cấu trúc bậc hai trực tiếp phải giúp ít nhất bằng.

| cấu hình | chiều | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| **`+dihedral`** | 39 | **0,2692 ± 0,0232** | **0,7019 ± 0,0413** | 0,3199 ± 0,0218 | 0,1953 ± 0,0301 |
| `+dihedral+ss` | 49 | 0,2609 ± 0,0281 | 0,6906 ± 0,0463 | 0,3152 ± 0,0130 | 0,1829 ± 0,0375 |
| `+ss` | 43 | 0,2543 ± 0,0211 | 0,6961 ± 0,0353 | **0,3297 ± 0,0181** | **0,2001 ± 0,0345** |
| `base33` | 33 | 0,2451 ± 0,0233 | 0,6865 ± 0,0437 | 0,3201 ± 0,0195 | 0,1867 ± 0,0383 |

```
+ss          − base33     +0.0093 ± 0.0151   ← std > mean, không đáng tin
+dihedral    − base33     +0.0241 ± 0.0092
+ss          − +dihedral  −0.0148 ± 0.0084   ← 5/5 fold ÂM
+dihedral+ss − +dihedral  −0.0083 ± 0.0169   theo cặp −0.0145, p = 0.028  ← HẠI
```

**GIẢ THUYẾT PHỦ ĐỊNH.** Cấu trúc bậc hai tường minh kém `+dihedral` ở 5/5 fold, và
thêm nó vào `+dihedral` **làm xấu có ý nghĩa** (p = 0,028). Nên φ/ψ/ω mang thông tin
mà nhãn 3 lớp + đặc trưng H-bond **không chứa**.

Khả năng còn lại, chưa tách được: **độ phân giải liên tục trong không gian
Ramachandran** (62% residue bề mặt bị gộp vào một lớp `coil`, mà vòng lặp loại khác
nhau có φ/ψ rất khác), và **ω** (cis-proline, biến dạng peptide — không liên quan
cấu trúc bậc hai).

**Giới hạn:** `pydssp` chỉ cho **3 lớp**, không phải 8. Kênh bù bằng đặc trưng từ bản
đồ liên kết hydro (i→i+3/i+4/i+5 phân biệt G/H/I; tầm xa phân biệt E/B), nhưng chúng
**rất thưa trên bề mặt** (`hb_i+4` trung bình 0,005). Và log có cảnh báo chia-cho-0
trong `pydssp` do thủ thuật đẩy residue thiếu backbone ra `[1e4,0,0]` cho cả 4 nguyên
tử (chúng trùng nhau). `nan_to_num` chặn NaN lọt ra, nhưng NaN có thể lan qua bản đồ
H-bond trước đó. **Chưa kiểm định lượng.** Lỗi này nếu có thì làm kênh *tệ hơn* thực
tế, nên kết luận "SS không thay thế được φ/ψ/ω" có thể cần xem lại.

### 6.11c Bối cảnh bậc bốn (dRSA) — ĐÃ CÓ SẴN, và rỗng

`runs/quat_probe/`. Giả thuyết: residue lộ trên chuỗi đơn nhưng bị **chôn** trong
oligomer thì kháng thể không chạm tới; thông tin này không có trong trình tự đơn
(ESM-C không biết) và không có trong cấu trúc đơn chuỗi.

**Kênh này đã tồn tại và đã được đo.** `structure.py:286-287` tính sẵn
`rsa_chain` (monomer) và `rsa_context` (assembly, đã loại kháng thể); kênh
`multichain_context` ([builtin.py:183](epicover/channels/builtin.py#L183)) phơi ra
`delta = rsa_own − rsa_ctx` — **chính xác dRSA**. §6.11 đo nó: **−0,0002 ± 0,0189,
p = 0,806.**

Đặc trưng dữ liệu (718 kháng nguyên, không huấn luyện gì):

```
≥ 2 chuỗi kháng nguyên:  481/718 = 67.0%   (cụm 4 chuỗi: 24.7%, tới 55 chuỗi)
dRSA trên nhóm đa chuỗi: trung vị 0.0000  p75 0.0000  p95 0.3358  max 0.9193
% residue bề mặt dRSA > 0.20: 8.84%
tỉ lệ dương nhóm dRSA>0.20: 0.0498 vs chung 0.1334  (tỉ số 0.37)
bộ dự đoán dùng DUY NHẤT −dRSA: AP 0.1485 ± 0.0104  AUROC 0.5515 ± 0.0105
R² (33 chiều node_feat → dRSA): 0.1670 ± 0.0193
```

**Nghịch lý chưa giải:** dRSA *có* tín hiệu (tỉ số 0,37), *chưa* nằm trong đặc trưng
đỉnh (R² = 0,167), **nhưng thêm vào không giúp** (p = 0,806). Khả năng: GNN tự suy
được dRSA từ 49 chiều cạnh + 3 lớp truyền thông điệp (R² đo từ *đỉnh* thôi), hoặc
8,84% residue quá ít để dịch một metric xếp hạng toàn cục.

### 6.11d Cổng học được chọn nhánh theo kháng nguyên — KHÔNG KHẢ THI

`runs/gate/`. Thay trọng số gộp cố định bằng cổng học, tự quyết định mỗi kháng nguyên
tin nhánh nào. Giao thức: **stacking out-of-fold** — mỗi kháng nguyên nằm trong đúng
một test fold nên dự đoán của model fold đó là trung thực; với fold `j`, học cổng trên
574 kháng nguyên ngoài test của `j`, đánh giá trên 144 của `j`. 17 đặc trưng mức kháng
nguyên, không dùng nhãn.

```
R² out-of-fold (17 đặc trưng → w* oracle):  −0.2199 ± 0.0754   ← ÂM ở cả 5 fold

                AP                 hiệu vs fixed
oracle     0.3409 ± 0.0116        +0.0101 ± 0.0136   (trần, dùng nhãn test)
fixed      0.3308 ± 0.0207        —
gate_reg   0.3179 ± 0.0179        −0.0129 ± 0.0077   theo cặp 46.7%, p = 0.039
gate_shuf  0.3158 ± 0.0196        −0.0150 ± 0.0075   ← ĐỐI CHỨNG xáo trộn
gate_clf   0.2976 ± 0.0249        −0.0332 ± 0.0119
```

**`gate_reg` và `gate_shuf` gần như bằng nhau** → cổng không học được gì, chỉ thêm
nhiễu vào trọng số, và nhiễu đó hại. R² âm nghĩa là 17 đặc trưng dự đoán `w*` kém hơn
đoán giá trị trung bình.

Vì sao: `w*` oracle có **20,8% bằng đúng 0 và 20,6% bằng đúng 1**, std 0,396 trên
thang [0,1] — dấu hiệu **nhiễu lấy mẫu**, không phải tín hiệu. Với ~17 residue dương
mỗi kháng nguyên, AP một kháng nguyên quá nhiễu nên `argmax` bị đẩy ra biên.

**Và trần trên của họ phương pháp này chỉ +0,0101 ± 0,0136** — std lớn hơn trung
bình, fold2 còn âm. Con số "+0,0591" ở §6.6 là oracle **chọn một trong hai mô hình**
trên `seq_only` thô; trên nền `seqSmooth+geom39` đã mạnh hơn thì trần co lại gần hết.
**Đường ống hiện tại đã gần sát trần của chính họ phương pháp này.**

### 6.12 Tiêu chí sàng kênh mới — ĐÃ SỬA sau §6.11

**Tiêu chí cũ SAI:** *"kênh phải mang thông tin không suy ra được từ khoảng cách cặp
đôi và hướng backbone"*. Áp tiêu chí này, tôi dự đoán `backbone_dihedral` **không
giúp** (nó *là* hướng backbone) và `electrostatics_coarse` **khả năng cao nhất** (hoá
học, không suy ra từ khoảng cách CA). **Cả hai ngược hoàn toàn.**

**Tiêu chí đúng hơn:** kênh phải mang thông tin không suy ra được từ **loại residue**
*và* **hình học CA**. Tiêu chí cũ chỉ nhắc nửa sau, nên bỏ sót rằng
`residue_onehot` 21 chiều đã phủ mọi thứ là hàm của loại residue.

Và phải phân biệt **hướng nội tại từng residue** (φ/ψ/ω — cấu trúc bậc hai, mô hình
CHƯA có) với **hướng tương đối giữa hai residue** (hình chiếu hệ quy chiếu ở cạnh —
mô hình ĐÃ có). Tôi lẫn hai thứ này.

- **Đã kiểm, ĐẠT:** `backbone_dihedral` (+0,0241 riêng, +0,0123 sau gộp).
- **Đã kiểm, KHÔNG đạt:** `electrostatics_coarse`, `hydrophobic_patch`,
  `multichain_context`, `glycan_sequon` — tất cả p > 0,45.
- **Chưa kiểm, cần dữ liệu ngoài:** bảo tồn MSA, điện thế Poisson–Boltzmann, độ linh
  động ensemble. **Không công cụ nào có sẵn trên máy** (`apbs`, `pdb2pqr`, `msms`,
  `freesasa`, `hhblits`, `jackhmmer` đều chưa cài); MSA còn cần CSDL UniRef 50–100 GB.
- **Đã kiểm, KHÔNG đạt:** `secondary_structure` (DSSP) — xem §6.13.

### 6.13 DSSP — giả thuyết "φ/ψ/ω giúp vì mã hoá cấu trúc bậc hai" bị PHỦ ĐỊNH

Kênh mới `epicover/channels/dssp.py` (10 chiều), 10 lần huấn luyện,
`runs/dssp_test/`. Dùng `pydssp` (pip, không cần sudo/`mkdssp`).

**Giới hạn công cụ:** `pydssp.assign` chỉ cho **3 lớp** (`-`/`H`/`E`), không phải 8.
Ba lớp gộp mất H vs G vs I (xoắn α/3₁₀/π) và E vs B (phiến có cặp / cầu đơn). Nên
kênh lấy thêm trực tiếp từ **bản đồ liên kết hydro** — nguyên liệu thô của DSSP —
để phục hồi phần bị mất: liên kết i→i+3/i+4/i+5 (phân biệt G/H/I), liên kết tầm xa
|i−j| > 5 (phân biệt E/B với xoắn), tổng cho/nhận. Đây là **xấp xỉ 8 lớp**, không
phải 8 lớp thật. `mkdssp` cần sudo, chưa cài.

| cấu hình | chiều | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| **`+dihedral`** | 39 | **0,2692 ± 0,0232** | **0,7019 ± 0,0413** | 0,3199 ± 0,0218 | 0,1953 ± 0,0301 |
| `+dihedral+ss` | 49 | 0,2609 ± 0,0281 | 0,6906 ± 0,0463 | 0,3152 ± 0,0130 | 0,1829 ± 0,0375 |
| `+ss` | 43 | 0,2543 ± 0,0211 | 0,6961 ± 0,0353 | **0,3297 ± 0,0181** | **0,2001 ± 0,0345** |
| `base33` | 33 | 0,2451 ± 0,0233 | 0,6865 ± 0,0437 | 0,3201 ± 0,0195 | 0,1867 ± 0,0383 |

```
+ss          − base33      +0.0093 ± 0.0151   thắng 54.3%  p=0.011
+dihedral    − base33      +0.0241 ± 0.0092   thắng 55.8%  p=3.9e-04
+ss          − +dihedral   −0.0148 ± 0.0084   thắng 44.8%  p=0.103   (5/5 fold âm)
+dihedral+ss − +dihedral   −0.0083 ± 0.0169   thắng 46.4%  p=0.028   LÀM XẤU
```

**Ba kết luận.**
1. **SS tường minh KÉM HƠN φ/ψ/ω** — thua 5/5 fold, −0,0148 ± 0,0084 (std < nửa TB).
2. **Thêm SS vào φ/ψ/ω LÀM XẤU** — theo cặp p = 0,028. Khớp §6.10: mô hình đã ở ranh
   overfit nên thêm chiều vô ích thì hại.
3. **Giả thuyết cơ chế bị phủ định.** Nếu φ/ψ/ω giúp *vì* nó mã hoá cấu trúc bậc hai
   thì nhãn SS trực tiếp phải giúp ít nhất bằng. Nó cho +0,0093 ± 0,0151 (std > TB).
   **φ/ψ/ω mang thông tin mà nhãn 3 lớp + H-bond không chứa** — khả năng là **độ phân
   giải liên tục**: 62% residue bề mặt bị gộp vào một lớp `coil` trong khi φ/ψ của
   chúng trải khắp không gian Ramachandran.

Ngoại lệ: `+ss` có **MCC và F1 cao nhất bảng**, hơn cả `+dihedral`. Lại đúng kiểu
phân ly AP-vs-MCC/F1 đã gặp ở `+all5` (§6.11). Không có lời giải thích.

**Quyết định: giữ `geom39` (`base33 + backbone_dihedral`), bỏ `secondary_structure`.**

**Ghi nhận về khả năng dự đoán:** 0/3 lần tôi dự đoán đúng cơ chế của một kênh
(`electrostatics_coarse` "khả năng cao nhất" → −0,0003; `backbone_dihedral` "không
giúp" → +0,0241; "SS ≥ φ/ψ/ω nếu giả thuyết đúng" → kém hơn 5/5 fold). **Tiêu chí
§6.12 là điều kiện CẦN, không phải ĐỦ**: `secondary_structure` thoả cả hai điều kiện
(không suy ra được từ loại residue, không từ hình học CA) nhưng vẫn không đóng góp.
Kết luận: **không có tiêu chí tiên nghiệm nào dùng được ở đây — phải đo.**

---

## 6b. Hướng VÙNG — trạng thái

Chuyển từ dự đoán per-residue sang **dự đoán vùng** làm đầu ra. Vùng là bài toán
khác mà AP không đo được, nên nó không bị kết quả per-residue ràng buộc.

> **Tiền đề ban đầu của hướng này SAI.** Hướng vùng được đề xuất với lý do "bảng
> phân rã cho thấy không còn chỗ tăng AP bằng kiến trúc". §6.9 cho thấy **còn chỗ
> tăng và nó lớn**: gộp logit +0,0314, BCE +0,0262, oracle +0,0591. Hướng vùng vẫn
> có giá trị như một **dạng đầu ra khác**, nhưng không phải vì AP đã cạn.

### 6b.1 Giai đoạn 1 — nhãn và thước đo

Mã mới: `data/geodesic.py`, `eval/region_metrics.py`, `regions/footprint.py`,
`regions/infer.py`, `models/region_head.py`, `configs/region.yaml`.
Test mới: `tests/test_geodesic.py` (10 bài), `tests/test_region_metrics.py` (15 bài).
Tổng suite **87/87 pass**.

**Thống kê nhãn vùng (718 kháng nguyên, `component_distance=8`, `min_size=5`):**

| số thành phần | kháng nguyên | % |
|---|---|---|
| 0 | 55 | 7,7% |
| 1 | 458 | **63,8%** |
| 2 | 158 | 22,0% |
| 3+ | 47 | 6,5% |

Trung bình 1,304 ± 0,799. **>1 thành phần: chỉ 28,6%.**

Ba vấn đề của nhãn vùng:
1. **Suy biến gần về per-residue ở 71,5% kháng nguyên** (≤1 vùng).
2. **`min_component_size=5` ném đi 21,96% residue dương** (2663/12124), ảnh hưởng
   547/718 kháng nguyên. Nhãn vùng và nhãn per-residue **không cùng bài toán**.
3. Kích thước epitope thật: trung vị **9 residue** (p25 6, p75 12) — nhỏ hơn hẳn
   mục tiêu dấu chân Fv.

### 6b.2 Phép kiểm tiền đề hình học — KHÔNG ĐỨNG

936 epitope thật so với 2785 mảng bề mặt **liên thông ngẫu nhiên cùng số residue**:

| đại lượng | epitope thật | đối chứng | AUC phân biệt |
|---|---|---|---|
| SASA (Å²) | 1312 ± 859 | 1250 ± 851 | 0,538 |
| **đường kính địa tuyến (Å)** | **28,17 ± 13,68** | 22,56 ± 11,13 | **0,636** |
| độ phẳng RMS (Å) | 1,40 ± 0,84 | 1,54 ± 0,88 | 0,446 |
| lệch khỏi dấu chân tròn | 0,40 ± 0,09 | 0,41 ± 0,08 | 0,468 |

**Không đại lượng hình dạng nào phân biệt được epitope với mảng bề mặt bất kỳ.**
Tốt nhất 0,636. Và dấu **ngược giả thuyết**: epitope thật **trải dài hơn** đối
chứng (28,2 so với 22,6 Å), không gọn hơn — "dấu chân compact" không đúng.

Hai ngưỡng tài liệu đều lệch dữ liệu: SASA 700–900 Å² nằm quanh **p10–p25** của
epitope thật (trung vị 1118); cắt đường kính ở 28 Å **loại hơn 40%** epitope thật
(p75 = 34,2, p95 = 55,5). `FootprintConfig` đặt theo dữ liệu, không theo tài liệu.

### 6b.3 Giai đoạn 2 — ba bộ trích, 5 fold, 663 kháng nguyên

| | n vùng | phủ/residue | rAP@25 | f1@25 | IoU ghép |
|---|---|---|---|---|---|
| (a) dấu chân | 48,3 | 3,03 | 0,1229 | 0,0883 | **0,6103** |
| (b) cầu Euclid kiểu RoBep | 127,8 | **29,04** | 0,0302 | 0,0279 | 0,4245 |
| (c) địa tuyến trần | 38,9 | 2,63 | **0,1376** | **0,1094** | 0,5983 |

```
f1@25  (a)−(b)  thắng 99.7%  TB +0.0604  p=9.4e-110
f1@25  (a)−(c)  thắng  0.5%  TB −0.0215  p=3.5e-107   ← (a) THUA
IoU    (a)−(c)  thắng 53.2%  TB +0.0152  p=1.9e-03
```

**Hai trục hoạt động, một trục không.** Địa tuyến + NMS thắng kiểu RoBep áp đảo
(phủ/residue 29,0 → 2,6; f1@25 ×3,9). **Ràng buộc dấu chân Fv làm XẤU đi** — khớp
đúng §6b.2: ràng buộc dựa trên prior AUC 0,636 không thể giúp.

### 6b.4 Giai đoạn 2b — yếu tố mạnh nhất là LỌC HẠT GIỐNG

| biến thể | n vùng | prec@25 | rec@25 | f1@25 | rAP@25 |
|---|---|---|---|---|---|
| P0 gốc / seq | 38,9 | 0,061 | 0,994 | 0,1094 | 0,1376 |
| seed80 / fused | 13,0 | 0,137 | 0,865 | 0,2207 | **0,1759** |
| seed90+top3 / fused | 2,9 | **0,245** | 0,522 | **0,3180** | 0,1653 |

```
f1@25 vs P0:  seed80/seq thắng 91.7% TB +0.1030 p=1.0e-86
              seed90top3/seq thắng 61.5% TB +0.2080 p=1.2e-51
```

Xếp hạng toàn bộ yếu tố đã đo:

```
f1@25:
  cầu Euclid, không NMS            0.0279
  + địa tuyến + NMS                0.1094   (×3.9)
  + ràng buộc dấu chân Fv          0.0883   (XẤU ĐI)
  + lọc hạt giống theo điểm        0.3180   (×2.9 nữa)
```

Có **đánh đổi thật**: lọc mạnh thì precision lên, recall xuống 0,994 → 0,522 và IoU
0,598 → 0,471. Hai chế độ trả lời hai câu khác nhau, không chọn một con số.

Logit đã gộp giúp **rAP** (+0,013, bộ xếp hạng tốt hơn) nhưng không giúp **f1** (tập
vùng do hạt giống quyết định, không do điểm).

### 6b.5 Giai đoạn 3 — trường ái lực học được: KHÔNG hơn Giai đoạn 2b

`models/region_head.py` (37.794 tham số) cắm lên `h` của GeomGNN: `z` 32 chiều
L2-normalised (ái lực vùng) và `c` (điểm tâm dấu chân). Hai mất mát mới trong
`train/losses.py`: InfoNCE **trong từng kháng nguyên** trên nhãn thành phần, cộng
BCE cho điểm tâm. Trọng số **cố định**, không GradNorm.

**Lần chạy đầu dùng `z_threshold = 0.5` đặt tuỳ ý → chỉ 1,0 vùng/kháng nguyên,
recall 0,186, rAP@25 0,0579.** Hiệu chuẩn lại trên val (8 giá trị `z_threshold` ×
3 `center_quantile`, chọn theo rAP val, báo test một lần) cho `z_threshold` thật
cần **0,2–0,3**; `random_z` cần **1,1** mới mọc được vùng nào.

Sau hiệu chuẩn:

| | n vùng | prec@25 | rec@25 | f1@25 | IoU ghép |
|---|---|---|---|---|---|
| GĐ3 learned | 2,4 | 0,2115 | 0,3704 | 0,2611 | 0,4284 |
| GĐ3 random_z | 1,5 | 0,2336 | 0,2476 | 0,2452 | 0,3901 |
| **GĐ2b seed90+top3+fused** | 2,9 | — | **0,5216** | **0,3180** | **0,4706** |

**Ablation `z` học được so với `z` ngẫu nhiên, theo cặp:**

```
f1@25   thắng 51.4%  TB +0.0399  p=0.135      ← KHÔNG có ý nghĩa
f1@50   thắng 60.4%  TB +0.0761  p=0.029      ← có ý nghĩa
IoU     thắng 63.9%  TB +0.0674  p=1.1e-05    ← có ý nghĩa
```

Phần học **có** đóng góp, nhưng ở chất lượng ghép (IoU, f1@50), không ở khả năng
tìm vùng (f1@25). **Và nó không thắng baseline hình học:** ở cùng cỡ 2–3 vùng,
GĐ2b hơn ở cả ba cột (f1@25 0,318 vs 0,261; recall 0,52 vs 0,37; IoU 0,47 vs 0,43).

### 6b.0 Vùng làm ĐẶC TRƯNG BỔ TRỢ cho per-residue — bị đối chứng đánh bại

Ba cách dùng thông tin vùng, phân biệt rõ:

| cách | kết quả |
|---|---|
| vùng làm **nhãn phụ** khi huấn luyện (multi-task, GĐ3) | không hiệu ứng, −0,0046 ± 0,0183 |
| vùng làm **đầu ra** (GĐ2b/GĐ3) | thang riêng, xem §6b.3–6b.6 |
| vùng làm **đặc trưng bổ trợ**, vẫn xuất xác suất residue | **bị làm trơn đánh bại** |

Vùng sinh từ hình học + điểm của chính mô hình (**không dùng nhãn**, hợp lệ ở suy
luận): mọc theo địa tuyến từ mọi residue, cắt ở 9 residue, NMS. Đặc trưng cho
residue `i`: `rmax`/`rmean`/`rtop` = điểm của các vùng chứa `i`. Kết hợp ở thang
logit, trọng số chọn trên val.

**Đối chứng:** `smooth_k1`/`smooth_k2` = trung bình điểm trên láng giềng địa tuyến
1/2 bước, **không dùng vùng**.

| biến thể | AP | AUROC | F1 | MCC |
|---|---|---|---|---|
| `base` (fused_logit) | 0,3018 ± 0,0242 | 0,7217 ± 0,0359 | 0,3541 ± 0,0139 | 0,2323 ± 0,0297 |
| `rmax` = `rtop` | 0,3084 ± 0,0240 | 0,7307 ± 0,0386 | 0,3486 ± 0,0230 | 0,2360 ± 0,0317 |
| `rmean` | 0,3073 ± 0,0271 | 0,7316 ± 0,0397 | 0,3542 ± 0,0176 | 0,2403 ± 0,0318 |
| **`smooth_k1`** | **0,3142 ± 0,0276** | 0,7315 ± 0,0403 | 0,3535 ± 0,0174 | 0,2407 ± 0,0322 |
| `smooth_k2` | 0,3101 ± 0,0288 | 0,7306 ± 0,0412 | **0,3560 ± 0,0163** | **0,2414 ± 0,0283** |

```
hiệu AP theo fold:
  rmax       +0.0066 ± 0.0057
  rmean      +0.0055 ± 0.0053
  smooth_k1  +0.0124 ± 0.0058   | +0.0165 +0.0044 +0.0167 +0.0080 +0.0162
```

**Kết luận: "thông tin vùng" không thêm gì ngoài ngữ cảnh lân cận.** Trọng số val
không bao giờ về 0 (`b` = 0,40–0,75), nên vùng *có* tín hiệu — nhưng làm trơn 1 bước
cho **gấp đôi** mức tăng bằng một dòng code. Phát biểu đúng là "ngữ cảnh lân cận
giúp", không phải "vùng giúp".

**Hai thước đo không đồng ý, phải nói rõ:** theo cặp từng kháng nguyên, `rmean`
(+0,02719, thắng **60,3%**, p=4,4e-19) và `smooth_k1` (+0,02767, thắng **58,0%**,
p=7,0e-19) gần như bằng nhau — `rmean` thắng ở *nhiều kháng nguyên hơn*. "Làm trơn
hơn vùng" đứng ở AP, **không đứng** ở tỉ lệ thắng theo kháng nguyên.

**F1 gần như không đổi ở mọi biến thể** (0,3486–0,3560 vs nền 0,3541). Mọi cải
thiện nằm ở **xếp hạng** (AP/AUROC/MCC), không ở quyết định sau ngưỡng.

### 6b.6 Nghiệm thu — ba phương pháp, cùng 582 kháng nguyên, theo cặp

`runs/region_final/per_antigen.json`. Không hiệu chuẩn thêm; mỗi bên dùng đúng tham
số đã chọn trên val.

| phương pháp | n vùng | prec@25 | rec@25 | f1@25 | rAP@25 | IoU ghép |
|---|---|---|---|---|---|---|
| GĐ3 learned | 2,4 | 0,2115 | 0,3704 | 0,2611 | 0,0943 | 0,4284 |
| **GĐ2b seed90+top3** | 2,9 | **0,2446** | 0,5216 | **0,3180** | 0,1653 | 0,4706 |
| GĐ2b seed80 | 13,0 | 0,1369 | **0,8648** | 0,2207 | **0,1759** | **0,5337** |

```
GĐ3 vs seed90top3   f1@25  thắng 40.4%  TB −0.0741  p=9.6e-05
                    f1@50  thắng 36.7%  TB −0.1300  p=1.9e-07
                    IoU    thắng 40.2%  TB −0.0537  p=2.0e-04
GĐ3 vs seed80       f1@25  thắng 48.2%  TB +0.0514  p=2.4e-04   (xem cảnh báo)
                    f1@50  thắng 31.9%  TB −0.0300  p=2.5e-03
                    IoU    thắng 28.4%  TB −0.1312  p=3.9e-23
```

**Cảnh báo đọc số:** `f1@25` so với `seed80` có trung bình **dương** (+0,0514) nhưng
tỉ lệ thắng chỉ **48,2%** — dưới một nửa. Hiệu ứng do một nhóm nhỏ kháng nguyên
thắng lớn kéo lên, không phải cải thiện phổ quát. **Không được phát biểu "GĐ3 hơn
seed80 ở f1@25".** Đây đúng loại lẫn lộn mà bản sửa `paired_deltas` nhắm vào.

**Kết luận: ràng buộc hình học cộng lọc hạt giống đã làm hết việc.** GĐ3 thua
seed90+top3 ở cả ba metric (p từ 1e-4 tới 1e-7). Brief dặn không cứu bằng tuning
nếu GĐ3 không hơn — đã hiệu chuẩn **một lần** đúng giao thức val→test rồi dừng.

**Giới hạn đã biết, không dùng để bào chữa:** `train_model` chọn checkpoint theo
**AP mức residue**, không theo metric mức vùng. Với mô hình vùng lẽ ra phải chọn
theo `f1@25`/`rAP@25` trên val. Một phần khoảng cách có thể do tiêu chí này. Sửa
đúng phải đổi `train_model`, đang được 4 run khác dùng chung.

---

## 7. Việc còn tồn

### Việc tiếp theo nên làm

**Cache đặc trưng + nhồi dataset lên VRAM.** Toàn bộ dataset chỉ **1,13 GB fp32**
(embedding 0,817 + `edge_attr` 0,283 + còn lại) trên GPU 24,4 GB — **4,6% VRAM**.
Hiện 79% thời gian là CPU dựng lại cùng một thứ mỗi epoch (§3.4), và GPU
utilization đo được **0%** giữa các batch. Nhồi hết lên VRAM sẽ nhanh **5–10×**.

Đáng làm vì mục đích dự án là **thêm kênh rồi chạy lại** (§6.12), mỗi kênh mới là
một lần chạy 3 ô × 5 fold.

Bắt buộc kèm hai điều, nếu không thì đừng làm:
- **Kiểm tra tương đương bit-for-bit** `node_feat`/`edge_attr`/`y`/`label_mask`
  giữa đường cũ và đường mới trên toàn bộ 718 kháng nguyên.
- **Khóa cache theo hash** của phần config ảnh hưởng đặc trưng (`channels.enabled`,
  `graph.*`, `data.rsa_threshold`, `surface_only`) — đổi config mà đọc cache cũ là
  lỗi âm thầm tệ nhất có thể.

**Thử kênh mới theo tiêu chí §6.12.** Ưu tiên `conservation_msa` và
`surface_electrostatics_pb` vì chúng không suy ra được từ khoảng cách cặp đôi.

### Nên quyết

1. **Giữ hay bỏ `surface_geometry`** — p = 0,25 trong GNN (§5 Lần 4). Giữ thì
   không sai, nhưng bảng ablation trong bài phải báo đúng là nó không đóng góp.
2. **38 kháng nguyên bị loại** (§4.4) — nếu sửa pool thì sửa **trước** một vòng
   chạy mới, không phải giữa.

### Lỗi cần sửa trong code

**`paired_deltas` in hai mẫu số khác nhau trong cùng một dòng** —
[runner.py:199](epicover/train/runner.py#L199) in `thắng 319/718` (44,4%, dưới một
nửa) kèm `p = 2,47e-03`, nhưng Wilcoxon **bỏ ca hòa** nên p tính trên 580 kháng
nguyên, ở đó tỉ lệ thắng là **55,0%**. Đọc nguyên dòng đó sẽ hiểu sai hoàn toàn.
Nên in thêm số ca hòa và tỉ lệ thắng trên tập không hòa.

### Lỗi comment cần sửa

- `configs/geom_only.yaml`: mốc tỉ lệ dương ghi **0,094**, thật là **0,1334**.
  Không sửa thì lần sau báo 2,6× thay vì 1,8×.
- `configs/base.yaml:57`: comment nói chỉ `official` bỏ 38 kháng nguyên, nhưng
  `cluster_kfold` bỏ đúng 38 cái đó (§4.4).

### Hở mà code tự ghi ra

- `labels.mode: components` tính được nhưng **chưa có mất mát đi kèm**.
- `surface_electrostatics_pb` là khung, **luôn trả 0**.

---

## 8. Cạm bẫy đã gặp — đừng lặp lại

**`difflib.SequenceMatcher` mặc định bật `autojunk`.** Với chuỗi dài hơn 200, nó vô
hiệu hóa mọi ký tự xuất hiện >1% — với trình tự protein 20 chữ cái thì là **toàn
bộ**, và tỉ lệ giống tụt về ~0 giả tạo. `5xez_B` hiện 0,000 trong khi thật ra giống
`5xez_A` **94,8%**. Luôn truyền `autojunk=False` cho trình tự sinh học. Lỗi này đã
làm bảng §4.4 sai một lần: xếp 19/38 là "protein khác" trong khi đúng là 15.

**`cmd > log 2>&1; echo "exit=$?"` lấy mã thoát của `echo`, luôn bằng 0.** Đã báo
"exit 0" cho một job thật ra crash ở fold1. Xác nhận bằng **nội dung** log
(`grep -c Traceback`, dòng kết quả cuối), không bằng mã thoát nối sai.

**Trùng tên biến trong vòng lặp.** Bản đầu của `scripts/baselines_sklearn.py` dùng
lại tên `store` cho dict tích lũy, ghi đè kho đặc trưng đã gom → fold1 không tìm
thấy kháng nguyên nào. Đã sửa thành `acc`.

**AP gộp và AP theo kháng nguyên có thể cho kết luận trái ngược** (§Lần 4). Báo cả
hai, cộng Wilcoxon theo cặp.

**`Jaccard` thấp không đồng nghĩa nhãn bị dịch.** Phải xem thêm chiều lệch và số
lượng: một chiều `pos_aligned > pos_meta` là dấu hiệu **nhãn hợp theo cụm**; dịch
nhãn cho số lượng xấp xỉ bằng nhau mà vị trí sai (§4.2).

---

## 9. Hạ tầng chạy

Máy: 30GB RAM, 24 core, NVIDIA RTX PRO 4000 Blackwell 24GB, `torch 2.15.0+cu132`.

Mọi job chạy trong systemd scope có giới hạn RAM cứng, để job tràn thì **chỉ job bị
kill**, máy không treo:

```bash
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=2G -p CPUQuota=1200% \
  .venv/bin/python -u scripts/run_decomposition.py ...
```

RAM thực dùng của `geom_only`: **1,97GB**, phẳng suốt 5 fold, không rò rỉ.

Kiểm nhanh không cần dữ liệu: `pytest tests -q` (62 bài, vài giây — đã pass),
`python scripts/smoke_test.py` (3 ô trên dữ liệu tổng hợp, ~30s).

[loop.py:181]: epicover/train/loop.py#L181
[runner.py:100]: epicover/train/runner.py#L100

---

## §10. Kiểm trên tập blind test ngoài của epitope3D (49 kháng nguyên)

Yêu cầu: *"chạy test mô hình tốt nhất hiện tại trên tập 45 blind test của epitope3D"*.
Tập thật có **49** mục trong `blind45.csv` (không phải 45), cộng một tập con
`blind45_fair.csv` gồm **23** mục mà epitope3D tự lọc rò rỉ.

### 10.1 Giao thức — không nhìn tập blind để chọn bất cứ thứ gì

- Dùng lại nguyên 5 model fold đã có: `runs/controls/seq_bce_{fold}.pt` +
  `runs/channel_test/+backbone_dihedral_{fold}.pt`. **Không huấn luyện lại gì.**
- `b_smooth`, `w_geom` và ngưỡng chọn trên **val của fold trong tập train của tôi**,
  rồi áp nguyên xi lên blind45. Giá trị chọn: `b` 0,45–0,75, `w` 0,45–0,75 —
  trùng với bảng nội bộ, nên không có chuyện tune theo blind45.
- Báo mean ± std trên 5 model fold.

**Hai cạm bẫy rò rỉ đã xử lý trước khi đo:**

1. **Rò rỉ nhãn qua SASA bối cảnh.** Cấu trúc blind45 nhiều chuỗi (`1dhk`: A,B;
   `5gsr`: C,D,Q) mà không có nhãn nào nói chuỗi nào là kháng thể. Nếu
   `antibody_chains` rỗng thì `rsa_context` được tính KHI CÒN đối tác bám → epitope
   bị che và thông tin đó lọt vào đặc trưng. Đã grep xác nhận **chỉ
   `multichain_context` đọc `ctx.rsa_context`**; `geom39 = [residue_onehot, rsa,
   surface_geometry, backbone_dihedral]` không chạm vào nó (`rsa` dùng
   `ctx.rsa_chain`). Nên **geom39 an toàn, geom53 thì KHÔNG** — đây là lý do thứ hai
   để chọn geom39. Thêm một lớp an toàn: `antibody_chains` đặt = **mọi chuỗi khác
   chuỗi đích** (32/49 kháng nguyên có chuỗi khác), nên chúng bị loại trước khi tính SASA.
2. **Rò rỉ đồng dạng với tập train của tôi.** Không dùng `blind45_vs_train.json` của
   epitope3D vì tập train của họ khác tập train của tôi. Tự đo identity từng kháng
   nguyên blind45 với **718 kháng nguyên train của tôi** (`difflib`, **`autojunk=False`** —
   xem §8 về bẫy này):

   | ngưỡng identity | số kháng nguyên |
   |---|---|
   | ≥ 0,9 | 18/49 |
   | ≥ 0,7 | 27/49 |
   | ≥ 0,5 | 34/49 |
   | < 0,3 (**thật sự blind**) | **10/49** |

   Trung vị 0,754; tệ nhất `3rkc_A` identity **0,997** với `4plj_A` trong train của tôi.
   Tập `fair` 23 mục sạch hơn hẳn: trung vị 0,334.

   **Vì vậy con số trên cả 49 là số bị nhiễm, không được đọc như hiệu năng blind.**

49/49 kháng nguyên có cấu trúc và embedding ESM-C, 49/49 chạy được, không bỏ cái nào.
Tỉ lệ dương blind45 0,1006 so với test nội bộ 0,1164.

### 10.2 Kết quả

Đối chứng — test nội bộ của tôi, cùng lần chạy:

| biến thể | AP | AUROC | F1 | MCC |
|---|---|---|---|---|
| seq_bce | 0,2755 ± 0,0125 | 0,6905 ± 0,0305 | 0,3210 ± 0,0122 | 0,1990 ± 0,0170 |
| seqSmooth | 0,2978 ± 0,0093 | 0,7099 ± 0,0306 | 0,3143 ± 0,0521 | 0,2175 ± 0,0294 |
| **seqSmooth+geom39** | **0,3308 ± 0,0207** | **0,7448 ± 0,0341** | **0,3680 ± 0,0156** | **0,2539 ± 0,0272** |

blind45, bốn tập con, tỉ lệ dương gần như không đổi (0,091–0,101) nên AP so sánh được:

| tập con | n | biến thể | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|---|
| tất cả | 49 | seq_bce | 0,2966 ± 0,0167 | 0,7331 ± 0,0186 | 0,3257 ± 0,0163 | 0,2443 ± 0,0186 |
| | | **seqSmooth** | **0,3244 ± 0,0203** | 0,7444 ± 0,0151 | **0,3423 ± 0,0212** | **0,2700 ± 0,0284** |
| | | seqSmooth+geom39 | 0,2872 ± 0,0247 | 0,7424 ± 0,0121 | 0,3033 ± 0,0248 | 0,2201 ± 0,0231 |
| fair (epitope3D) | 23 | seq_bce | 0,2088 ± 0,0312 | 0,6603 ± 0,0349 | 0,2500 ± 0,0494 | 0,1543 ± 0,0493 |
| | | **seqSmooth** | **0,2290 ± 0,0345** | **0,6820 ± 0,0304** | 0,2510 ± 0,0524 | **0,1802 ± 0,0371** |
| | | seqSmooth+geom39 | 0,1833 ± 0,0207 | 0,6620 ± 0,0269 | 0,2361 ± 0,0209 | 0,1292 ± 0,0283 |
| identity < 0,5 | 15 | seq_bce | 0,1441 ± 0,0248 | 0,6152 ± 0,0367 | 0,1921 ± 0,0521 | 0,0959 ± 0,0502 |
| | | **seqSmooth** | **0,1612 ± 0,0233** | **0,6347 ± 0,0343** | 0,2027 ± 0,0695 | **0,1357 ± 0,0527** |
| | | seqSmooth+geom39 | 0,1463 ± 0,0150 | 0,6249 ± 0,0245 | 0,1997 ± 0,0262 | 0,0938 ± 0,0361 |
| **identity < 0,3** | **10** | seq_bce | 0,1294 ± 0,0172 | 0,5904 ± 0,0373 | 0,1680 ± 0,0437 | 0,0642 ± 0,0420 |
| | | **seqSmooth** | **0,1496 ± 0,0184** | **0,6006 ± 0,0399** | 0,1736 ± 0,0579 | **0,1026 ± 0,0345** |
| | | seqSmooth+geom39 | 0,1188 ± 0,0163 | 0,5798 ± 0,0308 | 0,1683 ± 0,0348 | 0,0514 ± 0,0472 |

### 10.3 Ba kết luận, hai trong số đó là tin xấu

**(a) Phần lớn con số 0,33 nội bộ là nhớ đồng dạng, không phải khái quát hoá.**
AP tụt đơn điệu theo độ sạch của tập con: 0,2872 (49, nhiễm) → 0,1833 (fair 23) →
0,1463 (<0,5) → **0,1188 (<0,3)**. Với tỉ lệ dương 0,0924, AP 0,1188 chỉ bằng
**1,29× ngẫu nhiên**, AUROC 0,5798 — gần như không phân biệt được. Nội bộ là 2,47×
ngẫu nhiên. Chia cụm theo cluster chặn được rò rỉ *trong* bộ RoBep nhưng không chặn
được việc toàn bộ RoBep thiên về một số họ protein mà blind45 cũng có.

**(b) Nhánh hình học KHÔNG chuyển được — nó làm hại trên blind45.**
`+geom39` cho **−0,0371 ± 0,0198** AP trên cả 49, **5/5 fold âm**, và âm ở **mọi**
tập con (fair −0,0457; <0,5 −0,0149; <0,3 −0,0308). Nội bộ nó cho **+0,0330**.
Đây là đảo dấu hoàn toàn. `w_geom` chọn trên val nội bộ (0,45–0,75) là quá nặng cho
dữ liệu ngoài phân phối — nói cách khác `g(geometry)` học đặc thù theo bộ RoBep.
Không được quảng cáo "+0,0575 nhờ hình học" như một kết quả khái quát; §6 giờ phải
đọc kèm mục này.

**(c) Bước làm trơn thì CHUYỂN ĐƯỢC, và là phần duy nhất chuyển được.**
`seqSmooth` thắng `seq_bce` ở **cả bốn** tập con (+0,0278 / +0,0202 / +0,0171 /
+0,0202 AP), và trên blind45 nó là biến thể **tốt nhất**, không phải biến thể hình
học. Hợp lý: làm trơn chỉ khai thác một tính chất của nhãn (epitope liền khối, §
mở đầu `smoother.py`: 12,75× tỉ số láng giềng), đúng với mọi kháng nguyên, không có
tham số nào học từ bộ RoBep ngoài một hằng số trộn.

Nên mô hình đem đi dùng thật là **seq_bce + làm trơn đo địa tuyến**, không phải
`seqSmooth+geom39`. Và con số nên công bố là **AP 0,1496 ± 0,0184 / AUROC 0,6006 ±
0,0399** trên 10 kháng nguyên identity < 0,3, chứ không phải 0,3308.

Dữ liệu: `data/blind45/` (4 tệp chỉ mục + `leak_vs_my_train.json`),
`data/blind45_pdb/`. Kết quả: `runs/blind45/summary.json`. Nhật ký: `logs/blind45c.log`.

---

## §11. Huấn luyện lại từ đầu trên tập train của epitope3D, đo trên blind45

Yêu cầu: *"bây giờ bạn train và chạy eval model trên dataset của Epitope3D luôn đi"*.
Mục đích: tách "mô hình yếu" khỏi "tập train lệch" — nếu con số blind45 ở §10 thấp vì
bộ RoBep không khớp phân phối epitope3D, thì huấn luyện trên chính tập train của
epitope3D phải cứu được.

### 11.1 Dữ liệu và chỉ mục

`train_setup/epitopes.csv` 309 kháng nguyên, `data_splits.json` train **260** / test 49
(= blind45), giao nhau 0. Toàn bộ 260 có cấu trúc và embedding ESM-C, nhãn khớp độ
dài chuỗi, 80 391 residue, tỉ lệ dương 0,0745.

Dựng `data/e3d/` (4 tệp chỉ mục). Hai điểm phải tự làm:

- **epitope3D không cung cấp cụm.** Tự phân cụm **liên kết đơn ở identity 0,30**
  (`difflib`, `autojunk=False`) → **146 cụm** từ 260 kháng nguyên (97 cụm một thành
  viên, cụm lớn nhất 15). Dùng cụm này cho `cluster_kfold` 5 fold.
- **`data_splits.json` đặt `test: []`.** `fold_list` lấy `pool = train ∪ test`
  ([runner.py:62](epicover/train/runner.py#L62)), nên để blind45 vào đây là rò rỉ
  trực tiếp. blind45 nằm ở chỉ mục riêng `data/blind45/`.

Hai lỗi dữ liệu đã sửa, cả hai cùng một gốc là **chữ hoa/thường**: `load_robep_index`
chuyển tên chuỗi thành chữ hoa, còn `6jxr.pdb1` đánh tên chuỗi **chữ thường**
(`abdefgmn`) → `KeyError: 6jxr_F không có chuỗi F`, và tệp embedding tên `6jxr_f.npy`
→ `FileNotFoundError`. Đã chuyển hoa cột chuỗi của riêng tệp đó (kiểm trước: 2/260
tệp có chuỗi chữ thường, chỉ `5zdh` đụng độ khi chuyển hoa nhưng `5zdh_A`/`5zdh_B`
đã có chuỗi hoa thật nên không cần chuyển). Sau khi sửa: **260/260 nạp được**.

### 11.2 Tập train epitope3D SẠCH hơn tập train của tôi

Tự đo identity blind45 với 260 kháng nguyên này:

| ngưỡng | vs train epitope3D (260) | vs train của tôi (718) |
|---|---|---|
| ≥ 0,9 | 3/49 | 18/49 |
| ≥ 0,5 | 8/49 | 34/49 |
| **< 0,3** | **30/49** | **10/49** |
| trung vị | **0,292** | 0,754 |

Nên tập train epitope3D nhỏ hơn (260 so với 718) nhưng ít trùng blind45 hơn nhiều.

### 11.3 Kết quả (5 fold, mean ± std)

| tập | n | biến thể | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|---|
| test nội bộ (fold giữ lại của 260) | ~52 | seq_bce | 0,1575 ± 0,0285 | 0,6151 ± 0,0416 | 0,1453 ± 0,0933 | 0,0680 ± 0,0442 |
| | | seqSmooth | 0,1676 ± 0,0325 | 0,6283 ± 0,0476 | 0,1766 ± 0,0956 | 0,0928 ± 0,0591 |
| | | **seqSmooth+geom39** | **0,1773 ± 0,0445** | **0,6525 ± 0,0438** | 0,1768 ± 0,0742 | **0,1072 ± 0,0405** |
| blind45 tất cả | 49 | seq_bce | 0,1655 ± 0,0191 | 0,6320 ± 0,0242 | 0,1612 ± 0,1062 | 0,0862 ± 0,0629 |
| | | seqSmooth | 0,1681 ± 0,0212 | **0,6370 ± 0,0218** | 0,1848 ± 0,1012 | 0,0999 ± 0,0669 |
| | | **seqSmooth+geom39** | **0,1696 ± 0,0190** | 0,6325 ± 0,0187 | **0,1986 ± 0,0526** | **0,1181 ± 0,0378** |
| blind45 fair | 23 | seqSmooth | 0,1702 ± 0,0277 | 0,6317 ± 0,0238 | 0,1660 ± 0,1037 | 0,0869 ± 0,0740 |
| blind45 identity < 0,3 (vs e3d) | 30 | seqSmooth | 0,1507 ± 0,0178 | 0,6385 ± 0,0212 | 0,1682 ± 0,0993 | 0,0920 ± 0,0716 |
| | | **seqSmooth+geom39** | **0,1600 ± 0,0230** | 0,6374 ± 0,0224 | 0,1755 ± 0,0636 | **0,1137 ± 0,0463** |

### 11.4 Khe hở nội bộ↔blind ĐÓNG HẲN — xác nhận §10.3(a)

Huấn luyện trên RoBep: test nội bộ 0,3308 → blind45 thật sự blind 0,1496. **Khe 0,18.**
Huấn luyện trên epitope3D: test nội bộ 0,1773 → blind45 tất cả 0,1696 → `<0,3` 0,1600.
**Khe gần như bằng 0.**

Đây là bằng chứng độc lập mạnh cho §10.3(a): khe 0,18 kia không phải "chuyển miền
RoBep→epitope3D", mà là **rò rỉ đồng dạng trong chính cách chia fold của tôi**. Khi
tập train được phân cụm 0,30 và blind test thật sự tách, số nội bộ và số blind trùng
nhau — như một giao thức đúng phải cho.

### 11.5 Hình học: không còn làm hại, nhưng cũng không chứng minh được có lợi

Trên blind45 `<0,3`: `+geom39` cho **+0,0093 ± 0,0224**, 4/5 fold dương. Trên
`<0,5`: +0,0051 ± 0,0176. Trên `fair`: −0,0034 ± 0,0146. So với §10 (huấn luyện trên
RoBep) nơi nó cho **−0,0371 ± 0,0198, 5/5 fold âm** — dấu đã hết âm.

Đọc đúng: khi `g(geometry)` được huấn luyện trên tập đã phân cụm chặt và đo trên tập
thật sự tách, nó **không còn đặc thù hoá** như ở §10. Nhưng độ lệch (±0,0224) lớn hơn
hiệu (+0,0093), nên **không kết luận được hình học giúp**. Chỉ kết luận được: cái dấu
âm ở §10 là hậu quả của giao thức, không phải tính chất của hình học.

Chú ý MCC: `+geom39` là biến thể tốt nhất về MCC ở mọi tập con blind45 (0,1181 /
0,1137), còn `seqSmooth` tốt nhất về AUROC. Không có biến thể nào thắng mọi chỉ số.

### 11.6 Đối đầu công bằng — và nó cho thấy 718 kháng nguyên KHÔNG hơn 260

Hai bảng trên không so trực tiếp được: tập con `<0,3` của §10 là 10 kháng nguyên
(sạch với train của tôi), của §11 là 30 (sạch với train epitope3D) — **khác tập**.
Đã kiểm: 30 kháng nguyên "sạch với epitope3D" đó **không** sạch với train RoBep
(trung vị identity 0,669; 12/30 ≥ 0,9). Nên đo model RoBep trên 30 đó (AP 0,3042) là
con số nhiễm, không dùng được.

Tập duy nhất cho phép đối đầu: **10 kháng nguyên sạch với CẢ HAI** tập train —
`1dhk_A, 2j0o_A, 2xjy_A, 3hx4_A, 4we2_A, 5ngi_A, 5ngi_B, 5vx4_A, 6ey5_A, 6ey5_B`
(tỉ lệ dương 0,0924):

| huấn luyện trên | biến thể tốt nhất | AP | AUROC | MCC |
|---|---|---|---|---|
| RoBep, 718 kháng nguyên | seqSmooth | **0,1496 ± 0,0184** | 0,6006 ± 0,0399 | 0,1026 ± 0,0345 |
| epitope3D, 260 kháng nguyên | seq_bce | **0,1420 ± 0,0207** | **0,6204 ± 0,0345** | 0,0538 ± 0,0508 |

**Hai lần huấn luyện cho cùng một kết quả thật: AP ≈ 0,14–0,15, AUROC ≈ 0,60–0,62,
tức ~1,5–1,6× ngẫu nhiên.** Gấp 2,8 lần dữ liệu (718 so với 260) không nâng được gì
trên kháng nguyên thật sự mới. Toàn bộ chênh lệch 0,33 so với 0,15 là đồng dạng.

Trên 10 kháng nguyên này hình học lại âm (−0,0191 ± 0,0174) và làm trơn cũng âm nhẹ
(−0,0104), nhưng n = 10 nên không đọc được gì ngoài "không cứu được".

### 11.7 Kết luận

Năng lực thật của đường ống hiện tại trên kháng nguyên mới là **AP ≈ 0,145, AUROC ≈
0,61**. Chặn trên không nằm ở dữ liệu (thêm 458 kháng nguyên không giúp) cũng không
ở hình học (±0,02, đổi dấu theo giao thức). Nó nằm ở chỗ ESM-C per-residue + một
bước làm trơn đơn giản chỉ đủ phân biệt yếu. Muốn tiến thì phải đổi bản chất tín
hiệu, không phải thêm kênh hay thêm dữ liệu cùng loại.

Dữ liệu: `data/e3d/`, `data/e3d_pdb/`. Checkpoint: `runs/e3d/*.pt`.
Kết quả: `runs/e3d/summary.json`, `runs/e3d/clean10.json`.
Nhật ký: `logs/prep_e3d.log`, `logs/e3d_train.log`, `logs/e3d_eval10.log`,
`logs/blind45d.log`.

---

## §12. Vì sao AUPRC chỉ ~0,16? Bốn nguyên nhân, một giả thuyết của tôi bị bác bỏ

Chẩn đoán trên blind45 49 kháng nguyên, 5 708 residue. Lưu ý mục (1)–(3) đo bằng
**model fold0** (b_smooth 0,8), nên con số gộp 0,1920 là của fold tốt nhất, không
phải trung bình 5 fold 0,1681.

### 12.1 Sàn của AUPRC là tỉ lệ dương, không phải 0

| | AP | so với ngẫu nhiên |
|---|---|---|
| điểm ngẫu nhiên | 0,1010 | 1,00× |
| **RSA một mình** | 0,1050 | **1,04×** |
| mô hình (fold0) | 0,1920 | 1,91× |

Tỉ lệ dương blind45 là **0,1006**, nên AP của một bộ dự đoán hoàn toàn vô dụng đã là
0,10. AUPRC **không so sánh được giữa các bộ dữ liệu có tỉ lệ dương khác nhau** —
0,17 trên bài 10% dương không tương đương 0,17 trên bài 50% dương. Một phần cảm giác
"thấp" chỉ là mức sàn.

Nhưng độ nâng thật chỉ 1,7–1,9×, nên vẫn là yếu. Điểm đáng chú ý: **RSA một mình chỉ
1,04×** — nghĩa là độ lộ bề mặt gần như vô dụng trên blind45, và toàn bộ 1,9× kia là
ESM-C đóng góp.

### 12.2 Giả thuyết "AP gộp bị trừng phạt vì lệch hiệu chuẩn giữa kháng nguyên" — SAI

Tôi đã nghi điều này (báo lại nhiều lần ở §6), nên đo: chuẩn hoá điểm **trong từng**
kháng nguyên rồi gộp lại.

| | AP gộp |
|---|---|
| điểm thô | **0,1920** |
| z-score trong kháng nguyên | 0,1411 |
| hạng phân vị trong kháng nguyên | 0,1488 |

Chuẩn hoá làm **GIẢM** AP gộp, không tăng. Nên lệch hiệu chuẩn giữa các kháng nguyên
đang **giúp**: mô hình biết kháng nguyên nào nhiều epitope hơn nói chung, và thông tin
đó có ích. Giả thuyết của tôi bị bác bỏ ở đúng chiều ngược lại.

### 12.3 Nhìn theo TỪNG kháng nguyên thì con số khá hơn nhiều

| | giá trị |
|---|---|
| AP từng kháng nguyên, trung bình | **0,3023** |
| AP từng kháng nguyên, trung vị | 0,2153 |
| tứ phân vị | [0,1331, 0,4624] |
| AP / tỉ lệ dương của chính kháng nguyên đó | TB **2,12×**, trung vị **1,63×** |
| số kháng nguyên tốt hơn ngẫu nhiên của chính nó | **40/48** |
| số tệ hơn | 8/48 |

AP trung bình từng kháng nguyên (0,3023) cao gần gấp đôi AP gộp (0,1920). Lý do: tỉ lệ
dương **trung bình từng kháng nguyên là 0,1479** trong khi gộp chỉ 0,1006 — kháng
nguyên ngắn có tỉ lệ dương cao hơn, và độ dài trung vị chỉ **90 residue**
(min 26, max 591). Gộp lại thì các kháng nguyên dài, ít dương chi phối mẫu số.

Hệ quả về độ tin cậy: kháng nguyên trung vị chỉ có ~10 residue dương. AP trên mẫu
cỡ đó cực nhiễu, và 1 trong 49 kháng nguyên không có residue dương nào (bị loại khỏi
thống kê từng kháng nguyên, còn 48).

### 12.4 Con số đã báo cáo chưa tổ hợp 5 fold — tổ hợp cho thêm miễn phí

`0,1696 ± 0,0190` là **trung bình 5 model đo riêng lẻ**, không phải một mô hình tổ
hợp. Gộp dự đoán 5 fold (trung bình xác suất):

| tập | biến thể | cách | AP | AUROC | F1 | MCC |
|---|---|---|---|---|---|---|
| tất cả 49 | seqSmooth | riêng lẻ | 0,1681 | 0,6370 | 0,1848 | 0,0999 |
| | | **tổ hợp** | **0,1869** | **0,6555** | **0,2201** | **0,1412** |
| | seqSmooth+geom39 | riêng lẻ | 0,1696 | 0,6325 | 0,1986 | 0,1181 |
| | | **tổ hợp** | 0,1820 | 0,6546 | **0,2513** | **0,1641** |
| identity<0,3 (30) | seqSmooth | riêng lẻ | 0,1507 | 0,6385 | 0,1682 | 0,0920 |
| | | **tổ hợp** | **0,1765** | **0,6599** | 0,1915 | 0,1212 |
| | seqSmooth+geom39 | riêng lẻ | 0,1600 | 0,6374 | 0,1755 | 0,1137 |
| | | **tổ hợp** | 0,1672 | 0,6590 | **0,2277** | **0,1552** |

Trung bình **xác suất** hơn trung bình **logit** ở mọi ô. Trên tập `<0,3`, tổ hợp
nâng `seqSmooth` từ AP 0,1507 → **0,1765** (+0,0258) và MCC 0,0920 → 0,1212. Đây là
lợi ích thật, không tốn gì thêm, và đáng thay vào con số công bố — nhưng nó **không
có thanh sai số** vì chỉ còn một mô hình duy nhất, nên muốn báo mean ± std thì phải
chia lại fold ở mức ngoài.

MCC: `+geom39` tổ hợp tốt nhất (0,1641 / 0,1552); AP thì `seqSmooth` tổ hợp tốt nhất.
Vẫn không có biến thể nào thắng mọi chỉ số (xem §11.5).

### 12.5 Trả lời gọn

AUPRC 0,16 thấp vì bốn lý do cộng lại, theo mức độ:
1. **Sàn là 0,10** — không phải 0. Độ nâng thật là 1,7–1,9×.
2. **Gộp theo residue trừng phạt**: AP từng kháng nguyên trung bình 0,3023, gấp gần
   đôi AP gộp 0,1920, vì kháng nguyên dài ít dương chi phối.
3. **Mô hình thật sự yếu** trên kháng nguyên mới: 1,63× trung vị, 8/48 kháng nguyên
   tệ hơn ngẫu nhiên.
4. **Chưa tổ hợp fold** — mất ~0,026 AP so với tổ hợp.

Không phải vì lệch hiệu chuẩn giữa kháng nguyên (§12.2 bác bỏ), cũng không phải vì
đặc trưng hình học thiếu (RSA một mình chỉ 1,04×, tức bề mặt không mang mấy tín hiệu).

Nhật ký: `logs/why_auprc.log`, `logs/ens5.log`. Kết quả: `runs/e3d/ensemble.json`.

---

## §13. Nghiệm thu nhãn epitope3D — nguồn gốc và căn chỉnh

Câu hỏi: *"nhãn epitope của tập epitope3d bạn đang lấy ở đâu và có khớp đúng với chuỗi không"*.
Nhãn này **tôi không tự sinh**, nó có sẵn ở `RoBep/data/epitope3d/` do công việc trước
dựng, nên phải nghiệm thu độc lập trước khi tin mọi con số ở §10–§12.

### 13.1 Chuỗi nguồn gốc

```
epitope3d_dataset_180_Train.csv      ) CSV GỐC của epitope3D
epitope3d_dataset_20_Test.csv        ) dạng: PDB ID, "487_LEU_A, 483_ILE_A, …"
epitope3d_dataset_45_Blind_Test.csv  ) tức SỐ RESIDUE TÁC GIẢ + TÊN RESIDUE + CHUỖI
            │
            │  (bước này do người khác làm, là chỗ cần nghiệm thu)
            ▼
train_setup/epitopes.csv, blind45.csv   dạng: antigen_name, sequence, binary_label
                                         binary_label là xâu '0101…' căn theo `sequence`
            │
            │  epicover: căn chỉnh toàn cục BLOSUM62 giữa chuỗi CẤU TRÚC và `sequence`
            │  (align_labels, structure.py:241) → nhãn trên từng residue của cấu trúc
            ▼
                                  s.y  mà mô hình học
```

Pool 260 kháng nguyên tôi huấn luyện = **231 từ train180 + 29 từ test20**, và
**0 trùng blind45**. Không có cái nào ngoài CSV gốc.

### 13.2 Hai phép kiểm độc lập

Vì CSV gốc cho cả **tên** residue, có thể kiểm hai tầng mà không cần tin ai.

**(a) Chú thích gốc có khớp tệp PDB không** — tra số residue trong tệp PDB, so tên:

| | khớp tên | lệch tên |
|---|---|---|
| blind45 | 912 | **0** |
| train180 | 4 459 | **0** |
| test20 | 597 | **0** |

**(b) Tự dẫn lại nhãn từ CSV gốc rồi so với nhãn dự án thật sự dùng** (tức sau cả
bước người khác làm *và* bước BLOSUM62 của epicover):

| tập | số kháng nguyên | Jaccard TB | trùng khít (J=1) |
|---|---|---|---|
| blind45 | 49 | **1,0000** | **49/49** |
| train180 | 221 | **1,0000** | **221/221** |
| test20 | 29 | **1,0000** | **29/29** |
| 9 ca lệch đếm residue, so lại theo `resseq+icode` | 9 | **1,0000** | **9/9** |

Tổng residue dương: tự dẫn 912 so với dự án 912 (blind45); 4 319 so với 4 319
(train180); 597 so với 597 (test20). **Không một residue nào lệch.**

9 ca "lệch đếm residue" (`1kdb_A`, `1ltd_A`, `2uzx_B`, `2va5_A`, `2w2d_A`, `2w2d_B`,
`2wrg_H`, `3fcs_A`, `6qw3_A`) là do bộ phân tích của **tôi** giữ thêm một residue đầu
chuỗi mà epicover lọc bỏ (thiếu nguyên tử khung). So lại theo số residue thật thì cả
9 trùng khít, nên đây là khác biệt của bộ phân tích tạm, không phải lỗi nhãn.

### 13.3 Hai sai sót trong NGUỒN epitope3D (không phải lỗi căn chỉnh)

- **`1ezx_A` liệt residue `374_HOH`** — tức một phân tử **nước** được ghi là residue
  epitope. Đây là lỗi của bộ dữ liệu gốc. 1 trong 11 residue dương của kháng nguyên đó bị mất.
- **`5jaa_C` liệt `87_MSE`** — selenomethionine, residue biến đổi nằm ở `HETATM`, bị
  bỏ qua. 1 trong 23 residue dương bị mất.

Tổng cộng 2 residue dương bị mất trên **5 828** residue dương, tức 0,03%. Không ảnh
hưởng kết luận nào.

### 13.4 Kết luận

Nhãn khớp đúng với chuỗi. Chuỗi biến đổi từ CSV gốc epitope3D sang `s.y` mà mô hình
học là **chính xác tuyệt đối trên 308/309 kháng nguyên** (cái còn lại lệch 1 residue
dương vì nguồn ghi `HOH`). Nên con số AP ≈ 0,145–0,18 ở §11–§12 **không phải** do
nhãn lệch khung; nó là năng lực thật của mô hình.

Điểm đáng ghi: epicover không dùng `binary_label` theo chỉ số trực tiếp mà căn
BLOSUM62 giữa chuỗi cấu trúc và `sequence` rồi mới chuyển nhãn, nên nó chịu được
chuỗi cấu trúc thiếu đoạn giữa — và chính vì vậy phép kiểm trên mới trùng khít chứ
không lệch dần theo các khoảng trống.

Script: `scratchpad/verify_labels.py`. Nhật ký: `logs/verify_labels.log`.

### 13.5 Đối chiếu với nguồn chính thức: repo EpiGraph (`sj584/EpiGraph`)

Người dùng chỉ ra nguồn gốc: <https://github.com/sj584/EpiGraph>, thư mục `csv files/`.
`csv files/README` của repo ghi rõ: *"These annotations can be found in epitope3d —
https://biosig.lab.uq.edu.au/epitope3d/data"*, và *"We used
epitope3d_dataset_180_Train.csv and epitope3d_dataset_20_Test.csv as training set and
used epitope3d_dataset_45_Blind_Test.csv as independent test set"*.

**Giao thức của tôi trùng giao thức EpiGraph**: tôi dùng 231 (train180) + 29 (test20)
= 260 làm tập huấn luyện, blind45 làm tập test độc lập (§11.1). Không phải tôi suy
diễn ra, nhưng kết quả là giống.

Ba CSV lệch **kích thước tệp** so với bản cục bộ (49341 vs 49219 byte, …). Nguyên nhân
là **định dạng, không phải nội dung**:

| | tiêu đề | dạng token |
|---|---|---|
| EpiGraph (gốc) | `PDB,Epitope` | `A:LEU:487` (chuỗi:tên:số) |
| bản cục bộ | `PDB ID,Epitope List (residueid_residuename_chain)` | `487_LEU_A` (số_tên_chuỗi) |

So nội dung dưới dạng tập hợp `(chuỗi, tên, số)`:

| tệp | số PDB | residue dương EpiGraph | cục bộ | số PDB lệch |
|---|---|---|---|---|
| train180 | 180 / 180 | 4 509 | 4 511 | **2** |
| test20 | 20 / 20 | 597 | 598 | **1** |
| **blind45** | **45 / 45** | **912** | **912** | **0** |

**blind45 trùng khít hoàn toàn** — nên mọi con số blind test ở §10–§12 không bị ảnh hưởng.

Ba residue lệch đều là **bản cục bộ có THÊM**, EpiGraph không có:

| | residue thêm | là gì |
|---|---|---|
| `5JAA` | C MSE 87 | selenomethionine (`HETATM`) |
| `4MHI` | A SER 125B | residue có mã chèn (insertion code) |
| `1EZX` | A HOH 374 | **nước** |

Tức bản gốc EpiGraph **đã lọc sẵn** đúng hai thứ tôi đã nêu là sai sót nguồn ở §13.3
(MSE và HOH), cộng một residue mã chèn. Bản cục bộ là **tập cha**, giữ lại cả rác.

**Tác động lên kết quả của tôi: bằng không.** Đã kiểm từng cái:

- `4mhi_A` **không có trong `epitopes.csv` dẫn xuất**, nên không nằm trong pool 260.
- `5jaa_C`: residue `87` **không tồn tại trong cấu trúc** mà epicover nạp (bị lọc ở
  bước đọc PDB vì là `HETATM`), nên chưa bao giờ được gán nhãn. Kháng nguyên đó có 22
  residue dương, không có cái thứ 23.
- `1ezx_A`: residue `374` cũng không tồn tại trong cấu trúc. 10 residue dương, không có nước.

Nên cả ba khác biệt đều bị lọc trước khi tới nhãn. Kết luận §13.4 giữ nguyên, và giờ
được chốt thêm một tầng: nhãn khớp **cả với nguồn chính thức EpiGraph**, không chỉ với
bản dẫn xuất cục bộ.

Bản tải về: `scratchpad/epigraph_dl/`.

---

## §14. So sánh trực tiếp với EpiGraph trên blind45

### 14.1 Đã chạy được gì, bị chặn ở đâu

Clone `sj584/EpiGraph`. `evaluate.py` cần `epitope3d_test_data.pkl` — **không có trong
repo**. Tải thư mục Google Drive mà README trỏ tới: nó chỉ chứa
`Github_Dataset/epitope3d_epi_chain_PDB/*.pdb`, **không có tệp `.pkl`**.

Tái sinh `.pkl` cần: `torch_geometric`, `fair-esm`, ESM-2 650M (~2,5 GB) + ESM-IF1,
và **DSSP nhị phân** (`sudo apt-get install dssp`) — máy không có `mkdssp`/`dssp` và
việc cài cần sudo. Nên không chạy được `evaluate.py` nguyên bản.

Thay vào đó lấy số công bố từ chính bài báo: Choi & Kim, *Scientific Reports* 2024,
doi 10.1038/s41598-024-78506-z (bản PMC11554790, tải XML qua NCBI EFetch).

### 14.2 Giao thức của họ, đối chiếu với của tôi

| | EpiGraph | của tôi |
|---|---|---|
| tập huấn luyện | "epitope3D 200 antigens" (= train180 + test20) | 260 chuỗi từ đúng 200 PDB đó |
| tập test | blind45 | blind45 |
| lọc bề mặt | **RSA ≥ 0,15** (Sander, qua DSSP) | **RSA ≥ 0,20** (Tien, Shrake-Rupley) |
| số fold | 10 | 5 |
| dự đoán cuối | **trung bình 10 fold** | trung bình 5 fold |
| nhãn | heavy atom trong 4 Å của kháng thể | như vậy |

Hai bộ lọc bề mặt **không giống nhau nhưng cho tỉ lệ dương gần như bằng nhau**, nên
AUPRC so sánh được. Đã đo trên blind45 (12 126 residue có nhãn, 912 dương, tỉ lệ 0,0752):

| bộ lọc | giữ residue | giữ dương | tỉ lệ dương |
|---|---|---|---|
| tất cả | 12 126 (100%) | 912 (100%) | 0,0752 |
| **của tôi: Tien ≥ 0,20** | 5 708 (47,1%) | 574 (**62,9%**) | **0,1006** |
| **EpiGraph: Sander ≥ 0,15** | 6 950 (57,3%) | 686 (**75,2%**) | **0,0987** |

Lưu ý một nhầm lẫn của tôi đã sửa: tôi tưởng mẫu số Sander nhỏ hơn Tien nhiều nên
ngưỡng 0,15 Sander ≈ 0,12 Tien. Đo thật thì hệ số đổi trung bình theo thành phần
residue chỉ là **1,015** — gần như triệt tiêu. Khác biệt thực nằm ở ngưỡng 0,20 so với
0,15, và bộ lọc của tôi **chặt hơn**: nó loại bỏ **37,1%** residue epitope thật trước
khi đo, EpiGraph loại 24,8%. Chính bài báo cũng nêu điểm này là hạn chế: *"some portion
of residues labeled epitopes was found to be buried"*.

### 14.3 Bảng so sánh

EpiGraph, Bảng 1 (blind45, surface RSA 0,15) và Bảng 3 (cùng tập, phần loại trừ dần):

| phương pháp | AUC-ROC | AUC-PR | F1 | MCC | BACC |
|---|---|---|---|---|---|
| epitope3D | 0,49 | – | 0,02 | −0,02 | 0,49 |
| SEPPA 3 | 0,52 | – | 0,14 | 0,02 | 0,52 |
| BepiPred-2.0 | 0,54 | – | 0,15 | 0,04 | 0,55 |
| GraphBepi | 0,64 | – | 0,28 | 0,16 | 0,62 |
| BepiPred-3.0 | 0,71 | – | 0,19 | 0,08 | 0,57 |
| DiscoTope-3.0 | 0,71 | – | 0,20 | 0,09 | 0,57 |
| **EpiGraph** | **0,73** | **0,23** | **0,29** | **0,19** | 0,62 |
| — chỉ one-hot | 0,53 | 0,12 | | | |
| — chỉ ESM-2 | 0,70 | 0,18 | | | |
| — chỉ ESM-IF | 0,70 | **0,21** | | | |
| — MLP, bỏ đồ thị | 0,69 | 0,20 | | | |

Của tôi (huấn luyện trên cùng 200 PDB, tổ hợp 5 fold, blind45 cả 49):

| | AUROC | AP/AUPRC | F1 | MCC |
|---|---|---|---|---|
| seqSmooth | 0,6555 | **0,1869** | 0,2201 | 0,1412 |
| seqSmooth+geom39 | 0,6546 | 0,1820 | **0,2513** | **0,1641** |

**EpiGraph hơn rõ ở mọi chỉ số**: AUC-PR 0,23 so với 0,187; AUROC 0,73 so với 0,655;
F1 0,29 so với 0,251; MCC 0,19 so với 0,164.

### 14.4 Hai điều bảng loại-trừ của họ nói thẳng về dự án này

**(a) AUPRC của tôi ngang với "chỉ ESM-2" của họ, nhưng AUROC thì kém hơn.**
AUC-PR 0,187 so với 0,18 — bằng nhau. Nhưng AUROC 0,655 so với **0,70**. Nghĩa là
khối ESM-C + làm trơn của tôi khai thác được chừng đó tín hiệu ngôn ngữ-trình tự như
ESM-2 của họ, nhưng xếp hạng toàn cục kém hơn. (ESM-C 2560 chiều so với ESM-2 650M
1280 chiều — mô hình nền to hơn không bù được.)

**(b) Tín hiệu cấu trúc của họ đến từ ESM-IF, không từ đặc trưng hình học thủ công.**
Chỉ ESM-IF: AUC-PR **0,21**, cao hơn chỉ ESM-2 (0,18). Gộp hai cái: 0,23. ESM-IF1 là
mô hình **gập ngược** (inverse folding) đã tiền huấn luyện — một biểu diễn cấu trúc
học được, không phải đặc trưng tay. Bài báo viết rõ: *"structural features from ESM-IF1
contributed more than evolutionary features from ESM-2"*.

Đây chính là câu trả lời cho câu hỏi tôi để mở ở §11.7 (*"phải đổi bản chất tín hiệu"*).
Toàn bộ nhánh hình học của tôi — 32 RBF khoảng cách CA–CA, 8 log phân tách trình tự,
9 chiếu khung cục bộ, φ/ψ/ω, SASA, 5 kênh hoá học — cho **±0,02 AP và đổi dấu theo
giao thức** (§10.3b, §11.5). Cùng loại thông tin đó, khi đi qua một mô hình nền đã học
trên hàng triệu cấu trúc, cho **+0,03 AUC-PR và cao hơn cả nhánh trình tự**. Vấn đề
không phải hình học vô dụng, mà là **cách tôi mã hoá nó quá nghèo**.

Phụ: đồ thị của họ đóng góp ít — MLP không đồ thị đạt 0,20, GAT 8 lớp đạt 0,23, tức
+0,03. Khớp với kết luận §6 của tôi rằng nâng cấp đồ thị không giúp; chỗ ăn điểm là
đặc trưng đầu vào.

### 14.5 Bài báo tự nêu ba hạn chế, cả ba khớp phát hiện độc lập của tôi

- *"annotation procedures did not consider symmetry information properly, only one of
  many equivalent residues in different chains is labeled as an epitope"* — vấn đề
  nhãn ở kháng nguyên đa phân tử đối xứng.
- *"annotation on the negative class biases to label potential epitopes as
  non-epitopes"*, họ đề nghị học PU (positive-unlabeled) — đúng hướng tôi đã thử ở
  §6.12 và kết luận nhãn hợp-cụm là **tín hiệu**, không phải nhiễu.
- *"some portion of residues labeled epitopes was found to be buried"* — tôi đo được
  con số cụ thể: bộ lọc Tien ≥ 0,20 của tôi loại **37,1%** residue epitope thật.

### 14.6 Việc nên làm tiếp

Hạ ngưỡng lọc bề mặt từ 0,20 xuống ~0,15 là thay đổi một dòng cấu hình nhưng phải
huấn luyện lại, và nó mở thêm 12,3% residue epitope cho mô hình nhìn thấy. Việc lớn
hơn và theo bằng chứng trên là đáng hơn: **thay nhánh hình học thủ công bằng embedding
ESM-IF1**.

Nguồn: [Choi & Kim, Sci Rep 2024](https://www.nature.com/articles/s41598-024-78506-z)
(doi 10.1038/s41598-024-78506-z), [repo sj584/EpiGraph](https://github.com/sj584/EpiGraph).
Nhật ký: `logs/filter_compare.log`, `logs/epigraph_protocol.log`.

---

## §15. Làm hai việc §14.6 đề ra: hạ ngưỡng bề mặt, và thay hình học thủ công bằng ESM-IF1

### 15.1 Việc 1 — hạ ngưỡng lọc bề mặt 0,20 → 0,15

Huấn luyện lại cả `seq_bce` và `geom39` trên 260 với `data.rsa_threshold = 0.15`
(`runs/e3d_rsa015/`). AP gần như không đổi, **nhưng đóng góp của hình học trở nên
nhất quán**:

| tập con blind45 | hình học thêm vào AP, ngưỡng **0,20** | ngưỡng **0,15** |
|---|---|---|
| fair (23) | −0,0034 ± 0,0146 | +0,0114 ± 0,0137 |
| identity < 0,5 (41) | +0,0051 ± 0,0176 | **+0,0196 ± 0,0066** (5/5 fold) |
| identity < 0,3 (30) | +0,0093 ± 0,0224 | **+0,0243 ± 0,0129** (5/5 fold) |

Lần đầu hiệu lớn hơn độ lệch. Giải thích hợp lý: ngưỡng 0,20 cắt mất đúng dải
residue sát ranh giới bề mặt — chỗ mà đặc trưng hình học phân biệt được; hạ xuống
0,15 trả chúng lại. Nhưng độ lớn vẫn chỉ ~0,02.

### 15.2 Việc 2 — embedding ESM-IF1

**Hạ tầng.** `fair-esm` 2.0.0 ghim `biotite==0.40.0`; cài bản đó **hạ numpy xuống
2.0.0 và làm vỡ ABI phần mở rộng biên dịch của chính biotite** (`numpy.core.multiarray
failed to import`). Đã khôi phục `numpy==2.5.5` + `biotite==2.0.0` và kiểm lại toàn bộ
torch/scipy/sklearn/pandas nguyên trạng. Thay vào đó vá **một** tên hàm
(`filter_backbone` → `filter_peptide_backbone`, biotite 2.x đổi tên) và viết shim
`torch_scatter` (không có wheel dựng sẵn cho torch 2.15+cu132), chỉ cài lại hai hàm
`scatter_add`/`scatter` bằng API lõi của torch — đã nghiệm thu khớp vòng lặp thô.
`get_encoder_output` của họ gọi `batch_converter` **không truyền `device`** nên tensor
nằm ở CPU trong khi model ở GPU; đã viết lại hàm đó. Shim và bản vá ở `scratchpad/shim/`.

**Sinh embedding.** ESM-IF1 (`esm_if1_gvp4_t16_142M_UR50`, 141,7M tham số) cho **512
chiều/residue**. Toạ độ lấy từ `StructureData.coords_bb[:, :3, :]` (N, CA, C) của chính
dự án, **chỉ chuỗi kháng nguyên** (`exclude_antibody_chains=True` — kháng thể vẫn chỉ
để sinh nhãn). ESM-IF xuất theo residue *cấu trúc* còn `load_embedding` đánh chỉ số theo
*chuỗi công bố*, nên phải tán xạ qua `seq_index`: **309/309 kháng nguyên, độ phủ trung
bình 0,9999, thấp nhất 0,9909**, 0 thất bại. Thêm bản ghép `ESM-C ⊕ ESM-IF` = 3 072 chiều.

### 15.3 Kết quả — blind45, tất cả 49 kháng nguyên, tỉ lệ dương 0,0980

| biến thể | AP (tổ hợp 5) | AP (từng fold, mean ± std) | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| esmc | 0,1666 | 0,1578 ± 0,0182 | 0,6218 ± 0,0229 | 0,1943 | 0,0980 |
| esmcSmooth *(tốt nhất trước đây)* | 0,1768 | 0,1614 ± 0,0209 | 0,6292 ± 0,0207 | 0,2203 | 0,1166 |
| geom39Smooth | 0,1447 | 0,1471 ± 0,0083 | 0,6213 ± 0,0145 | 0,1737 | 0,0880 |
| esmcSmooth+geom39 | 0,1803 | 0,1710 ± 0,0197 | 0,6416 ± 0,0165 | 0,1834 | 0,1136 |
| **esmif** | 0,1972 | 0,1802 ± 0,0100 | 0,6541 ± 0,0180 | 0,2124 | 0,1174 |
| **esmifSmooth** | 0,2170 | 0,1984 ± 0,0074 | 0,6766 ± 0,0164 | 0,2402 | 0,1473 |
| concatSmooth (3 072 chiều) | 0,1999 | 0,1801 ± 0,0264 | 0,6675 ± 0,0314 | 0,2078 | 0,1276 |
| **esmcSmooth+esmif** | **0,2320** | **0,2094 ± 0,0122** | **0,6876 ± 0,0156** | **0,2480 ± 0,0090** | **0,1616 ± 0,0161** |

Trên tập khó nhất, identity < 0,3 với train (30 kháng nguyên, tỉ lệ dương 0,0872) nó
còn **cao hơn**: tổ hợp AP **0,2500**, AUROC **0,7243**, F1 0,2642, MCC 0,1856; từng
fold AP 0,2279 ± 0,0102, AUROC 0,7008 ± 0,0251, MCC 0,1772 ± 0,0100.

### 15.4 So với EpiGraph

| | AUC-PR | AUROC | F1 | MCC |
|---|---|---|---|---|
| EpiGraph (công bố) | **0,23** | **0,73** | **0,29** | **0,19** |
| — chỉ ESM-2 | 0,18 | 0,70 | | |
| — chỉ ESM-IF | 0,21 | 0,70 | | |
| **của tôi: esmcSmooth+esmif** | **0,2313** | 0,7090 | 0,2617 | 0,1654 |
| của tôi: esmifSmooth | 0,2162 | 0,6943 | 0,2542 | 0,1533 |
| của tôi trước đó (esmcSmooth) | 0,1753 | 0,6536 | 0,2449 | 0,1409 |

**AUC-PR đã bằng EpiGraph** (0,2313 so với 0,23). AUROC còn kém (0,709 so với 0,73),
F1 và MCC vẫn kém rõ (0,26/0,17 so với 0,29/0,19) — hai chỉ số này phụ thuộc ngưỡng,
và ngưỡng của tôi chọn trên val theo MCC chứ không phải hằng số 0,1481 như họ.

Và bảng loại-trừ của họ **tái lập được**: `esmif` một mình (0,1972 / 0,2162 khi làm
trơn) thắng `esmc` một mình (0,1666 / 0,1768) ở **mọi** tập con — đúng chiều
ESM-IF 0,21 > ESM-2 0,18 của họ.

### 15.5 Hai điều đáng ghi

**(a) ESM-IF ăn hình học thủ công áp đảo.** Trên cùng mốc `esmcSmooth`:

| thêm vào | AP (tổ hợp) | theo fold |
|---|---|---|
| `+geom39` (39 chiều tay làm) | +0,0035 | +0,0096 |
| **`+esmif` (512 chiều học được)** | **+0,0552** | **+0,0480** |

Gấp ~5–16 lần. Kết luận §11.7 (*"phải đổi bản chất tín hiệu"*) được xác nhận bằng số:
thông tin cấu trúc **có** ở đó, vấn đề đúng là tôi mã hoá nó quá nghèo — RBF khoảng
cách, chiếu khung cục bộ, φ/ψ/ω, SASA, 5 kênh hoá học đều không bằng một mô hình gập
ngược đã học trên hàng triệu cấu trúc.

**(b) Ghép đặc trưng KÉM hơn gộp logit — ngược phát hiện của họ.**
`concatSmooth` (3 072 chiều) chỉ 0,1999, còn `esmcSmooth+esmif` (gộp logit) đạt 0,2320.
Bài báo thì nói ghép là tốt nhất. Chênh lệch này hợp lý: `f_seq` của tôi là MLP nhỏ
huấn luyện trên **260** kháng nguyên, 3 072 chiều đầu vào thì quá khớp; họ dùng GAT
8 lớp, 10 fold, lr 1e-5. **Không kết luận "ghép dở"** — chỉ kết luận ghép dở *với dung
lượng và lượng dữ liệu của tôi*. Gộp logit lại có lợi thế là mỗi nhánh được chọn trọng
số trên val riêng.

### 15.6 Trạng thái hiện tại

Mô hình tốt nhất: **ESM-C → MLP → làm trơn 8 Å, gộp logit với (ESM-IF → MLP → làm
trơn)**, ngưỡng bề mặt RSA 0,15, trọng số gộp chọn trên val từng fold. Nhánh hình học
thủ công **bị loại** — nó kém `esmif` ở mọi tập con. Con số blind test:
**AP 0,2094 ± 0,0122 / AUROC 0,6876 ± 0,0156** trên cả 49, và
**AP 0,2279 ± 0,0102 / AUROC 0,7008 ± 0,0251** trên 30 kháng nguyên thật sự blind.
So với mốc đầu dự án (AP 0,145) là gấp 1,44 lần, và so với mức ngẫu nhiên 0,098 là 2,3 lần.

Checkpoint: `runs/esmif/*.pt`, `runs/e3d_rsa015/*.pt`.
Embedding: `data/embeddings_esmif/` (512), `data/embeddings_concat/` (3 072).
Kết quả: `runs/esmif/summary.json`. Nhật ký: `logs/e3d_rsa015.log`,
`logs/make_esmif.log`, `logs/esmif_train2.log`.

---

## §16. Nhánh ESM-IF trên bộ RoBep (718 kháng nguyên)

Sinh embedding ESM-IF1 cho toàn bộ 756 bản ghi RoBep (phủ cả 718 trong pool 5 fold),
độ phủ chuỗi công bố trung bình 0,9999, thấp nhất 0,9855, 0 thất bại.
Giữ **ngưỡng bề mặt 0,20** (= `base.yaml`) để dùng lại được mọi mốc đã đo và để chênh
lệch quy được cho ESM-IF chứ không cho ngưỡng. Dùng lại `runs/controls/seq_bce_*`,
`runs/channel_test/+backbone_dihedral_*` (geom39), `runs/channel_test/+all5_*` (geom53).

### 16.1 Kết quả — 5 fold cluster k-fold, mean ± std

| biến thể | AP | AUROC | F1 | MCC |
|---|---|---|---|---|
| **esmcSmooth+esmif+geom39** | **0,3508 ± 0,0296** | **0,7583 ± 0,0232** | **0,3884 ± 0,0135** | **0,2796 ± 0,0179** |
| esmcSmooth+esmif | 0,3431 ± 0,0279 | 0,7491 ± 0,0212 | 0,3781 ± 0,0152 | 0,2705 ± 0,0210 |
| esmcSmooth+geom53 *(tốt nhất trước đây)* | 0,3315 ± 0,0227 | 0,7474 ± 0,0342 | 0,3693 ± 0,0150 | 0,2577 ± 0,0276 |
| esmcSmooth+geom39 | 0,3301 ± 0,0203 | 0,7442 ± 0,0343 | 0,3660 ± 0,0165 | 0,2506 ± 0,0281 |
| esmifSmooth | 0,3019 ± 0,0329 | 0,7222 ± 0,0168 | 0,3516 ± 0,0215 | 0,2335 ± 0,0256 |
| esmcSmooth | 0,2978 ± 0,0093 | 0,7099 ± 0,0306 | 0,3143 ± 0,0521 | 0,2175 ± 0,0294 |
| esmc | 0,2755 ± 0,0125 | 0,6905 ± 0,0305 | 0,3210 ± 0,0122 | 0,1990 ± 0,0170 |
| esmif | 0,2733 ± 0,0185 | 0,7012 ± 0,0130 | 0,3300 ± 0,0143 | 0,2035 ± 0,0133 |
| geom53Smooth | 0,2682 ± 0,0184 | 0,7105 ± 0,0412 | 0,3369 ± 0,0232 | 0,2134 ± 0,0418 |

Hiệu AP so với `esmcSmooth`, và so theo cặp **từng kháng nguyên** (n = 718):

| | hiệu AP theo fold | thắng | p (Wilcoxon) |
|---|---|---|---|
| **+esmif+geom39** | **+0,0530 ± 0,0289** (5/5) | **62,8%** | **6,9e-19** |
| +esmif | +0,0453 ± 0,0268 (5/5) | 61,0% | 1,1e-16 |
| +geom53 | +0,0336 ± 0,0200 (5/5) | 60,3% | 1,0e-12 |
| +geom39 | +0,0323 ± 0,0160 (5/5) | 58,3% | 5,6e-08 |

**Mốc tốt nhất của dự án trên RoBep đổi: 0,3330 → 0,3508 ± 0,0296**, và nó là cấu hình
**ba nhánh** (ESM-C + ESM-IF + hình học thủ công).

### 16.2 Khác biệt quan trọng so với epitope3D (§15) — và lời giải thích

| | trên epitope3D / blind45 | trên RoBep |
|---|---|---|
| `esmif` một mình vs `esmc` một mình | **0,1972 vs 0,1666** — ESM-IF thắng rõ | **0,2733 vs 0,2755** — bằng nhau |
| `esmifSmooth` vs `esmcSmooth`, so cặp | ESM-IF thắng | **p = 0,97** — không khác gì |
| hình học thủ công thêm vào trên `+esmif` | bị loại hẳn | **còn +0,0077**, nên ba nhánh thắng |

Hai bộ dữ liệu cho hai câu trả lời khác nhau về việc *ESM-IF có hơn ESM-C hay không*.
Giả thuyết khớp mọi số đã đo: **test nội bộ RoBep còn rò rỉ đồng dạng** (§10.3a, §11.4
đo được khe 0,33 → 0,15). Rò rỉ đồng dạng thưởng cho nhánh **trình tự**, vì mô hình đã
thấy protein gần giống. Trên tập thật sự tách thì nhánh **cấu trúc** mới trội. Nên:

- Con số **0,3508** là con số *trên giao thức RoBep*, và nó vẫn mang phần rò rỉ đã nêu
  ở §10 — **không đọc nó như năng lực blind**.
- Con số đáng tin về năng lực là của §15: **AP 0,2094 ± 0,0122** trên blind45 49 kháng
  nguyên, **0,2279 ± 0,0102** trên 30 kháng nguyên thật sự blind.
- Hai nhánh ESM-C và ESM-IF **bổ trợ** nhau ở cả hai bộ (+0,0453 trên RoBep dù một
  mình chúng bằng nhau), nên việc gộp là đúng bất kể bộ nào.

### 16.3 Một điểm vẫn giữ nguyên

Hình học thủ công trên RoBep vẫn chỉ đóng góp nhỏ và **chồng lấn phần lớn với ESM-IF**:
riêng nó `+geom53` cho +0,0336, riêng `+esmif` cho +0,0453, nhưng gộp cả hai chỉ lên
+0,0530 — tức cộng vào nhau chỉ thêm +0,0077 chứ không phải +0,0336. Hai nguồn đang
mã hoá gần như cùng một thứ, và ESM-IF mã hoá tốt hơn.

Checkpoint: `runs/esmif_robep/esmif_*.pt`. Kết quả: `runs/esmif_robep/summary.json`.
Nhật ký: `logs/make_esmif_robep.log`, `logs/esmif_robep.log`.

---

## §17. Vì sao AUROC kém EpiGraph dù AUPRC ngang — ba nguyên nhân, một giả thuyết bị bác bỏ

### 17.1 Bác bỏ: KHÔNG phải lệch hiệu chuẩn giữa các kháng nguyên

AUROC = P(điểm một residue dương > điểm một residue âm) trên mọi cặp. Tách các cặp
thành *trong cùng* kháng nguyên và *giữa hai* kháng nguyên (đếm cặp, Mann-Whitney):

| biến thể | AP | AUROC gộp | AUROC **trong** | AUROC **giữa** | % cặp trong |
|---|---|---|---|---|---|
| esmcSmooth | 0,1768 | 0,6536 | 0,6103 | 0,6545 | 2,16% |
| esmifSmooth | 0,2170 | 0,6943 | 0,6405 | 0,6954 | 2,16% |
| esmcSmooth+esmif | 0,2320 | 0,7090 | 0,6569 | 0,7101 | 2,16% |

Hai điều:

- **97,84% các cặp là cặp giữa hai kháng nguyên khác nhau.** Nên AUROC gộp gần như
  hoàn toàn là một đại lượng *liên*-kháng-nguyên, không phải thước đo khả năng khoanh
  đúng vùng trên một protein. Phần "khoanh đúng vùng" (AUROC trong = 0,6569) chỉ chiếm
  2,16% trọng số.
- **AUROC giữa (0,7101) CAO HƠN AUROC trong (0,6569)**, và chuẩn hoá điểm trong từng
  kháng nguyên phá cả hai chỉ số (AP 0,2320 → 0,1390; AUROC 0,7090 → 0,6082). Nên điểm
  tuyệt đối giữa các kháng nguyên **mang tín hiệu thật**, không phải nhiễu hiệu chuẩn.
  Đây là lần thứ hai giả thuyết "lệch hiệu chuẩn làm hỏng chỉ số gộp" của tôi bị số
  liệu bác bỏ (lần đầu ở §12.2).

### 17.2 Nguyên nhân 1 — AUROC và AUPRC phản ứng NGƯỢC CHIỀU với bộ lọc bề mặt

Vì `f_seq` là MLP **từng residue độc lập**, điểm thô của một residue không phụ thuộc
việc giữ residue nào khác (chỉ bước làm trơn phụ thuộc). Nên suy luận được với
`rsa_threshold = 0.0` rồi áp từng mặt nạ đánh giá:

| mặt nạ đánh giá | n | dương | tỉ lệ dương | AP | **AUROC** | F1 | MCC |
|---|---|---|---|---|---|---|---|
| không lọc gì | 12 126 | 912 | 0,0752 | 0,2042 | **0,7331** | 0,2529 | 0,1840 |
| Tien ≥ 0,20 (bảng cũ của tôi) | 5 708 | 574 | 0,1006 | 0,2337 | 0,7120 | 0,2690 | 0,1753 |
| Tien ≥ 0,15 (§15) | 6 541 | 641 | 0,0980 | 0,2328 | 0,7122 | 0,2681 | 0,1768 |
| **Sander ≥ 0,15 (= của EpiGraph)** | **6 950** | **686** | **0,0987** | **0,2361** | **0,7152** | **0,2712** | **0,1800** |

Bỏ residue chôn làm **AP tăng** (0,2042 → 0,2328) vì tỉ lệ dương tăng, nhưng
**AUROC giảm** (0,7331 → 0,7122) vì ta xoá đi đúng những residue âm *dễ* mà mô hình
vốn cho điểm thấp. Hai chỉ số đi ngược chiều nhau ở cùng một thao tác.

Nên câu "AUPRC ngang mà AUROC kém" một phần là **hiện tượng của chỗ cắt**, không phải
của mô hình: nếu không lọc bề mặt thì AUROC của tôi là **0,7331**, tức *cao hơn* 0,73
của EpiGraph — nhưng con số đó không so được, vì họ lọc.

### 17.3 Nguyên nhân 2 — đo trên đúng mặt nạ của họ thì khe gần như đóng

| | AUC-PR | AUROC | F1 | MCC |
|---|---|---|---|---|
| EpiGraph (công bố, làm tròn 2 chữ số) | 0,23 | 0,73 | 0,29 | 0,19 |
| **của tôi, mặt nạ Sander ≥ 0,15** | **0,2361** | 0,7152 | 0,2712 | 0,1800 |

AUC-PR của tôi **nhích hơn** họ (0,2361 so với 0,23). AUROC còn kém **0,015**, F1 kém
0,019, MCC kém 0,010. Lưu ý số của họ làm tròn 2 chữ số nên 0,73 có thể là 0,725–0,735;
khe AUROC thực nằm đâu đó 0,010–0,020.

### 17.4 Nguyên nhân 3 — phần khe còn lại: tổ hợp ít hơn, và mô hình nông hơn

Hai khác biệt còn lại đều đi đúng chiều khe:

- **Tổ hợp 10 model so với 5 của tôi.** Tổ hợp đã được đo là có lợi thật (§12.4: trên
  blind45 nó nâng AP +0,026 và AUROC +0,019 so với trung bình các fold riêng lẻ). Gấp
  đôi số model sẽ còn thêm chút nữa.
- **GAT 8 lớp so với làm trơn 1 bước của tôi.** Đây là chỗ đáng ngờ nhất: lan truyền
  sâu trên đồ thị cải thiện chủ yếu phần **AUROC trong** kháng nguyên, mà của tôi đang
  là 0,6569 — thấp nhất trong các số đo. Tuy phần trong chỉ chiếm 2,16% cặp, nó cũng
  kéo phần giữa lên vì điểm từng residue tốt hơn.

F1 và MCC thì **phụ thuộc ngưỡng**: họ dùng hằng số 0,1481, tôi chọn ngưỡng trên val
theo MCC từng fold. Khe 0,019/0,010 ở hai chỉ số này không nói được gì về chất lượng
xếp hạng.

### 17.5 Trả lời gọn

Không phải lệch hiệu chuẩn (§17.1 bác bỏ). Theo thứ tự mức độ:

1. **Chỗ cắt bề mặt.** AUROC *giảm* khi lọc residue chôn, AP thì *tăng*. Đo trên đúng
   mặt nạ của họ, khe AUROC từ 0,021 còn **0,015**, và AUPRC của tôi nhích hơn họ.
2. **AUROC gộp đo gần như toàn bộ là so sánh giữa các kháng nguyên** (97,84% cặp), nên
   nó không phải thước đo khoanh vùng — và nó phản ứng mạnh với thành phần tập âm.
3. **Khe còn lại ~0,015** quy được cho tổ hợp 5 so với 10 model, và cho việc tôi dùng
   làm trơn 1 bước thay vì GAT 8 lớp. Điểm yếu cụ thể là **AUROC trong kháng nguyên
   0,6569** — đó là chỗ nên tấn công tiếp, không phải hiệu chuẩn.

Nhật ký: `logs/why_auroc.log`, `logs/auroc_mask.log`.
Kết quả: `runs/esmif/auroc_phanra.json`, `runs/esmif/mask_auroc.json`.

---

## §18. Làm hai việc §17.5 đề ra: lan truyền nhiều lớp, và tăng số model tổ hợp

### 18.1 Việc 1 — thay làm trơn 1 bước bằng GNN nhiều lớp

`GeomGNN` đã hỗ trợ `seq_dim > 0`, tức nhận embedding làm **đặc trưng đỉnh** rồi truyền
thông điệp nhiều lớp có residual + LayerNorm — đúng tinh thần GAT-có-residual của
EpiGraph. Bật `use_sequence_embedding=True`, `zero_init_output=False` (không có `f_seq`
làm phần dư ở ô này). Đã chặn cái bẫy từng mắc hai lần: `needs_embedding()` chỉ trả
`True` cho `geom_only` khi cờ này bật ([loop.py:32](epicover/train/loop.py#L32)).

Ba biến thể, 5 fold, đo trên blind45 (ngưỡng 0,15; **GNN phụ thuộc tập đỉnh được giữ
nên không được đổi mặt nạ lúc suy luận, khác MLP**):

| biến thể | tham số | AP | AUROC | **AUROC trong** | F1 | MCC |
|---|---|---|---|---|---|---|
| mốc: esmcSmooth+esmif | – | 0,2320 | 0,7090 | 0,6569 | 0,2617 | 0,1654 |
| **mốc + gnnIF_L3_H128** | 429K | **0,2336** | **0,7143** | **0,6746** | 0,1744 | 0,1530 |
| mốc + gnnIF_L6_H128 | 770K | 0,2302 | 0,7138 | 0,6682 | 0,2690 | 0,1820 |
| mốc + gnnBoth_L6_H128 | 1,10M | 0,2273 | 0,7123 | 0,6676 | **0,2815** | **0,1881** |
| gnnIF_L3 một mình, làm trơn | 429K | 0,2220 | 0,7048 | 0,6716 | 0,1941 | 0,1418 |

**Đúng chỗ chẩn đoán: AUROC trong kháng nguyên 0,6569 → 0,6746 (+0,0177).** AUROC gộp
chỉ +0,0053 — nhỏ, vì phần "trong" chỉ chiếm 2,16% cặp (§17.1). AP gần như không đổi.
3 lớp hơn 6 lớp, và thêm ESM-C vào đỉnh GNN (3 072 chiều) thì **tệ hơn** — lại là quá
khớp với 260 kháng nguyên, giống §15.5b.

### 18.2 Việc 2 — tổ hợp 10 fold: KHÔNG giúp

Huấn luyện lại cả ba ô ở 10 fold (chia fold khác nên không dùng lại checkpoint 5 fold):

| | AP | AUROC | AUROC trong | F1 | MCC |
|---|---|---|---|---|---|
| tổ hợp 5 model (5 trong 10 fold) | 0,2386 | 0,7303 | 0,6942 | 0,1883 | 0,1660 |
| tổ hợp 10 model | 0,2363 | 0,7219 | 0,6834 | 0,1756 | 0,1568 |

**Quá 5 model thì hết lợi.** Không đọc "5 tốt hơn 10" theo nghĩa chữ — đó là một tập con
chọn sẵn nên chênh lệch là nhiễu; kết luận đứng được là *tăng từ 5 lên 10 không mang
thêm gì*. Giả thuyết ở §17.4 rằng "gấp đôi số model sẽ thêm chút nữa" **không đứng**.

So với 5 fold ở §18.1 thì 10 fold vẫn nhích: AUROC 0,7143 → 0,7219, AUROC trong
0,6746 → 0,6834 — nhưng đó là do **mỗi model được huấn luyện trên 90% dữ liệu thay vì
80%**, không phải do số model tổ hợp.

### 18.3 Một lỗi của tôi: F1/MCC tụt vì chọn ngưỡng sai, không vì mô hình

Bảng 10 fold ban đầu cho F1 0,1756 / MCC 0,1568 — *thấp hơn* cả `esmcSmooth` (0,2504)
dù xếp hạng tốt hơn hẳn. Nguyên nhân: tôi lấy **trung bình các ngưỡng tuyệt đối** của
từng fold, nhưng tổ hợp lấy trung bình xác suất nên **nén phân bố điểm lại**. Đo được:

- ngưỡng tuyệt đối trung bình trên val: **0,6810**
- tại ngưỡng đó, trên val dự đoán **6,67%** residue là dương
- áp cùng ngưỡng 0,6810 lên blind45 chỉ còn **3,26%** → cắt mất một nửa số dự đoán dương

Cách sửa, **không nhìn blind45**: ghi lại *tỉ lệ residue được dự đoán dương* tại ngưỡng
tối ưu MCC trên val, rồi trên blind45 đặt ngưỡng ở đúng phân vị tương ứng. Đại lượng
"tỉ lệ dự đoán dương" không có đơn vị nên chuyển được giữa hai phân bố điểm.

| cách chọn ngưỡng | ngưỡng | % dự đoán dương | F1 | MCC |
|---|---|---|---|---|
| TB ngưỡng tuyệt đối (sai) | 0,6810 | 3,26% | 0,1756 | 0,1568 |
| **phân vị theo tỉ lệ dự đoán trên val** | 0,6262 | 6,68% | **0,2468** | **0,1857** |
| phân vị theo tỉ lệ dương thật của val | 0,5897 | 9,80% | 0,2574 | 0,1767 |

Đây là một lỗi giao thức tồn tại ở **mọi** bảng tổ hợp trước đó trong báo cáo này
(§12.4, §15.3, §16.1 phần tổ hợp) — các con số AP/AUROC ở đó vẫn đúng vì không phụ
thuộc ngưỡng, nhưng **F1/MCC của các dòng tổ hợp bị báo thấp hơn thực tế**.

### 18.4 Kết quả cuối, và khe nào còn lại

Ba nhánh (ESM-C → MLP, ESM-IF → MLP, ESM-IF+geom39 → GNN 3 lớp), gộp logit với trọng
số chọn trên val, tổ hợp 10 fold, ngưỡng sửa theo §18.3:

| | AP/AUC-PR | AUROC | AUROC trong | F1 | MCC |
|---|---|---|---|---|---|
| **của tôi** | **0,2363** | 0,7219 | 0,6834 | 0,2468 | 0,1857 |
| EpiGraph (công bố) | 0,23 | 0,73 | – | 0,29 | 0,19 |
| *chặn trên oracle của tôi (nhìn test)* | – | – | – | *0,2802* | *0,2000* |

- **AUC-PR: đã vượt** (0,2363 so với 0,23).
- **AUROC: khe 0,008**, và dưới đúng mặt nạ Sander ≥ 0,15 của họ còn khoảng **0,005**
  (§17.2 đo được mặt nạ đó cộng +0,003). Số của họ làm tròn 2 chữ số nên khe này nằm
  trong khoảng làm tròn.
- **MCC: khe 0,004**, và oracle của tôi là **0,2000 > 0,19** → khe này **thuần do chính
  sách chọn ngưỡng**, không phải do xếp hạng.
- **F1: khe 0,043, và đây là khe THẬT.** Oracle F1 của tôi chỉ **0,2802**, tức *ngay cả
  với ngưỡng tốt nhất có thể trên chính blind45* tôi vẫn không đạt 0,29 của họ. Nên đây
  là thiếu hụt chất lượng xếp hạng, không phải lỗi ngưỡng. Thêm nữa, oracle F1 của tôi
  đạt được ở mức dự đoán dương **30,4%** (so với tỉ lệ dương thật 9,8%) — nghĩa là tập
  residue xếp hạng cao nhất của tôi chưa đủ chính xác, phải nới rất rộng mới gom đủ
  recall.

Nói thẳng: hai trong bốn chỉ số đã bằng hoặc vượt, một chỉ số lệch do ngưỡng, và **F1
vẫn kém thật**. Chỗ cần tấn công tiếp là **độ chính xác ở đỉnh xếp hạng**, không phải
AUROC nữa.

Checkpoint: `runs/gnn_deep/*.pt`, `runs/final10/*.pt`.
Kết quả: `runs/gnn_deep/summary.json`, `runs/final10/summary.json`,
`runs/final10/thr_fix.json`. Nhật ký: `logs/gnn_deep.log`, `logs/final10.log`,
`logs/fix_thr2.log`.

---

## §19. "Độ chính xác ở đỉnh xếp hạng" nghĩa là gì — đo cụ thể

Định nghĩa: lấy *k* residue điểm cao nhất rồi gọi chúng là epitope; **precision@k** là
tỉ lệ đúng trong *k* cái đó. AP và AUROC đo **toàn bộ** thứ tự, còn dùng thật thì chỉ
lấy phần đầu. Đo trên blind45 (6 541 residue, 641 dương, tỉ lệ 0,0980), ba nhánh tổ
hợp 10 fold:

### 19.1 Gộp toàn bộ — nhìn thì ổn

| lấy k% đầu | n | precision@k | so ngẫu nhiên | recall@k |
|---|---|---|---|---|
| 1,0% | 65 | **0,4923** | **5,02×** | 0,0499 |
| 2,0% | 131 | 0,3435 | 3,51× | 0,0702 |
| 5,0% | 327 | 0,3180 | 3,25× | 0,1622 |
| 9,8% (= tỉ lệ dương) | 641 | 0,2574 | 2,63× | 0,2574 |
| 20,0% | 1 308 | 0,2003 | 2,04× | 0,4087 |
| 30,0% | 1 962 | 0,1850 | 1,89× | 0,5663 |

65 residue đứng đầu thì gần một nửa đúng — 5× ngẫu nhiên. Nghe khá.

### 19.2 Nhưng xét TỪNG kháng nguyên thì rất tệ

Đây mới là bài toán thật: cho **một** kháng nguyên, khoanh epitope của **nó**.

| | giá trị |
|---|---|
| precision@20, trung bình | 0,1802 |
| precision@20, **trung vị** | **0,0500** (= 1 trong 20 cái đúng) |
| precision@k_thật, trung bình | 0,1864 |
| precision@k_thật, **trung vị** | **0,0000** |
| mức ngẫu nhiên (tỉ lệ dương TB từng kháng nguyên) | 0,1470 |
| so với ngẫu nhiên | **1,27×** |
| kháng nguyên **trượt sạch** (precision@k_thật = 0) | **25/48** |
| kháng nguyên đạt ≥ 0,5 | 5/48 |

(`k_thật` = số residue epitope thật của chính kháng nguyên đó, nên ở đây
precision = recall.)

**Với kháng nguyên trung vị, k residue điểm cao nhất không chứa một epitope nào.**
Hơn một nửa số kháng nguyên trượt sạch. Con số 5× ở §19.1 là do **một nhóm nhỏ kháng
nguyên dễ** chiếm hết phần đầu bảng xếp hạng gộp, không phải do mô hình khoanh đúng
trên từng kháng nguyên.

Điều này khớp chính xác với §17.1: AUROC *giữa* kháng nguyên (0,7101) cao hơn AUROC
*trong* (0,6569). Mô hình giỏi việc **nhận ra kháng nguyên nào nhiều epitope**, kém
việc **chỉ ra epitope ở đâu trên một kháng nguyên cụ thể**. Và vì 97,84% cặp của AUROC
là cặp liên-kháng-nguyên, chỉ số gộp đã che mất điểm yếu này.

### 19.3 Vì sao F1 oracle nằm ở mức dự đoán 30% dương

| dự đoán dương | precision | recall | F1 |
|---|---|---|---|
| 9,8% | 0,2574 | 0,2574 | 0,2574 |
| 15,0% | 0,2192 | 0,3354 | 0,2651 |
| 20,0% | 0,2003 | 0,4087 | 0,2689 |
| **30,0%** | 0,1850 | 0,5663 | **0,2789** |
| 40,0% | 0,1655 | 0,6755 | 0,2659 |

Nới từ 9,8% lên 30% thì precision chỉ giảm 0,2574 → 0,1850 trong khi recall tăng gấp
đôi, nên F1 vẫn tăng. **Precision giảm chậm chính là dấu hiệu đỉnh xếp hạng không đặc
tín hiệu**: các residue đúng bị rải đều dọc bảng xếp hạng thay vì dồn lên đầu. Nếu
chúng dồn lên đầu thì precision ở k nhỏ sẽ rất cao rồi sụp nhanh, và F1 sẽ đạt cực đại
gần 9,8%.

### 19.4 Nên tấn công thế nào

Vấn đề là **thứ tự trong từng kháng nguyên**, mà hàm mất mát hiện tại không tối ưu nó:
BCE gộp (`pos_weight = 8`) tối ưu một ngưỡng toàn cục trên **tất cả** residue của
**tất cả** kháng nguyên, nên nó được thưởng khi đoán đúng *kháng nguyên nào dễ* —
đúng cái mô hình đang làm tốt và đúng cái không ai cần.

Ba hướng, theo mức độ trực tiếp:

1. **Mất mát xếp hạng theo cặp, TRONG từng kháng nguyên.** Với mỗi kháng nguyên, lấy
   các cặp (dương, âm) của chính nó và tối ưu `logistic(s_pos − s_neg)`. Đây là tối ưu
   trực tiếp AUROC *trong* — đại lượng đang là 0,6834 và là điểm yếu đo được. Rẻ, không
   cần dữ liệu mới, không đổi kiến trúc.
2. **Chọn checkpoint và siêu tham số theo precision@k_thật trung vị từng kháng nguyên**,
   thay vì AP gộp. Hiện `train_model` chọn theo `val_ap` gộp, nên nó đang chọn model
   giỏi phần liên-kháng-nguyên.
3. **Dự đoán ở mức VÙNG thay vì từng residue độc lập.** Epitope là một mảng liền khối
   (§ mở đầu `smoother.py`: tỉ số láng giềng 12,75×); dự đoán một patch buộc các điểm
   cao phải dồn cụm, đúng thứ precision@k cần. Hạ tầng cho hướng này đã có sẵn từ §6b
   (`epicover/regions/`, `eval/region_metrics.py`) nhưng khi đó tôi dùng nó để sinh
   vùng *hậu xử lý*, chưa dùng làm mục tiêu huấn luyện.

Hướng 1 và 2 nên làm trước vì rẻ và nhắm đúng đại lượng đã chẩn đoán.

Kết quả: `runs/final10/top_precision.json`. Nhật ký: `logs/top_prec.log`.

## §20. Tấn công độ chính xác ở đỉnh xếp hạng (hướng 1 và hướng 2)

Mục tiêu đặt ra ở §19.4: kháng nguyên trung vị có **0 dư lượng epitope đúng** trong top-k của nó, 25/48 kháng nguyên trượt sạch. Hai can thiệp đã làm xong.

### 20.1. Hướng 1 — hàm mất mát xếp hạng trong từng kháng nguyên

Thêm `within_antigen_rank` vào [epicover/train/losses.py](epicover/train/losses.py): mất mát logistic theo cặp chỉ trên các cặp (dương, âm) **cùng một kháng nguyên**, cộng thêm vào BCE (không thay thế — mất mát xếp hạng thuần bất biến với phép dịch nên không hiệu chuẩn được). Bật qua `loss.rank_weight` / `loss.rank_margin`. 9 test ở [tests/test_rank_loss.py](tests/test_rank_loss.py).

blind45, ba nhánh (esmcSmooth+esmif+geom39), tổ hợp 10 fold, ngưỡng theo cách sửa §18.3:

| rank_weight | AP | AUROC | AUROC trong | F1 | MCC | prec@k trung vị | prec@20 trung vị | trượt sạch |
|---|---|---|---|---|---|---|---|---|
| 0,0 (mốc) | **0,2363** | 0,7219 | **0,6834** | 0,2468 | **0,1857** | 0,0000 | 0,0500 | 25/48 |
| 0,5 | 0,2310 | **0,7225** | 0,6793 | 0,2558 | 0,1812 | 0,0909 | 0,1250 | 19/48 |
| 1,0 | 0,2236 | 0,7169 | 0,6754 | 0,2290 | 0,1705 | **0,0955** | 0,1250 | **18/48** |
| 2,0 | 0,2183 | 0,7180 | 0,6779 | 0,2200 | 0,1689 | 0,0718 | 0,1000 | 22/48 |

Kết luận: cải thiện **đúng chỉ số nhắm tới** (trượt sạch 25/48 → 18–19/48; prec@k trung vị 0 → 0,09) với giá AP 0,005–0,013. `rank_weight=0,5` là điểm cân bằng tốt nhất.

**Một dự đoán của tôi bị bác bỏ bằng đo đạc**: tôi đã viện AUROC *trong* ở §19.4 để biện minh cho hướng này, nhưng AUROC trong **không tăng** (0,6834 → 0,6793). Lý do: AUROC trong có trọng số theo **số cặp** nên kháng nguyên dài chi phối, còn hàm mất mát cho **mỗi kháng nguyên một phiếu**. Dùng AUROC trong để biện minh hướng 1 là sai đại lượng.

### 20.2. Hướng 2 — chọn checkpoint theo prec@k thay vì AP

Thêm `per_antigen_precision_at_k` vào [epicover/eval/metrics.py](epicover/eval/metrics.py) và `train.select_metric` ∈ {`ap`, `prec_at_k_median`} vào [epicover/train/loop.py](epicover/train/loop.py). 6 test ở [tests/test_precision_at_k.py](tests/test_precision_at_k.py).

blind45, ba nhánh, 10 fold, cùng giao thức:

| cấu hình | AP | AUROC | AUROC trong | F1 | MCC | prec@k tv | prec@20 tv | trượt sạch |
|---|---|---|---|---|---|---|---|---|
| mốc: ap, rank 0 | **0,2363** | **0,7219** | **0,6834** | 0,2468 | **0,1857** | 0,0000 | 0,0500 | 25/48 |
| H2: chọn theo prec@k | 0,2221 | 0,7208 | 0,6811 | 0,2669 | 0,1698 | 0,0839 | 0,1250 | 20/48 |
| H1+H2: rank 0,5 + prec@k | 0,2232 | 0,7171 | 0,6714 | **0,2682** | 0,1711 | 0,0839 | 0,1250 | 19/48 |
| EpiGraph công bố | 0,23 | 0,73 | — | 0,29 | 0,19 | — | — | — |

Kết luận:
- H2 **cho F1 cao nhất** (0,2669–0,2682 so với 0,2468), và cũng vá được phần lớn số kháng nguyên trượt sạch.
- Nhưng H2 **đắt hơn H1 về AP** (0,2221 so với 0,2310 của H1 ở rw=0,5) và làm MCC tụt mạnh hơn.
- **H1+H2 không cộng dồn.** prec@k trung vị đứng ở 0,0839 — bằng H2 đơn lẻ và *thấp hơn* H1 đơn lẻ (0,0909–0,0955). Hai can thiệp đang đẩy cùng một đại lượng và đã bão hoà quanh prec@k ≈ 0,08–0,10, trượt sạch ≈ 18–20/48.

### 20.3. Đánh giá thẳng hai hướng này

Cả hai hướng đều **có tác dụng thật nhưng nhỏ và có giá**. Không hướng nào đưa prec@k trung vị lên mức dùng được: kháng nguyên trung vị vẫn chỉ đúng khoảng **1/10** dư lượng ở đỉnh, và vẫn còn ~19/48 kháng nguyên mà mô hình không định vị được gì cả. Cách chọn giữa chúng phụ thuộc chỉ số nào quan trọng:

- muốn **AP/MCC** cao nhất: giữ mốc (`rank_weight=0`, chọn theo AP)
- muốn **F1** cao nhất: H1+H2 (0,2682, vẫn dưới EpiGraph 0,29)
- muốn **định vị trên từng kháng nguyên** tốt nhất: H1 với `rank_weight=1,0`

Không có cấu hình nào thắng toàn bộ. Kết luận "đã giải quyết được điểm yếu đỉnh xếp hạng" **không đứng được** — chỉ giảm được tỉ lệ trượt hoàn toàn từ hơn một nửa xuống khoảng 40% số kháng nguyên.

## §21. Hướng 3 — mục tiêu mức vùng làm hàm mất mát phụ

Khác với §6b (ở đó `RegionHead` chỉ dùng **hậu kỳ**: trích vùng từ điểm per-residue đã có), lần này nó được **bật trong lúc huấn luyện** trên ô `gnnIF`: `region_contrastive` (InfoNCE trong từng kháng nguyên trên nhãn thành phần) và `center_bce` (nhãn tâm dấu chân), cộng vào BCE. Hai ô MLP không đổi nên dùng lại checkpoint mốc của `runs/h2_select`.

blind45, ba nhánh, tổ hợp 10 fold, ngưỡng theo §18.3:

| cấu hình | AP | AUROC | AUROC trong | F1 | MCC | prec@k tv | prec@20 tv | trượt sạch |
|---|---|---|---|---|---|---|---|---|
| mốc (không có mục tiêu vùng) | **0,2363** | **0,7219** | **0,6834** | 0,2468 | **0,1857** | 0,0000 | 0,0500 | 25/48 |
| H3a: tương phản 0,5 | 0,2265 | 0,7195 | 0,6766 | 0,2419 | 0,1807 | 0,0909 | 0,1500 | 18/48 |
| **H3b: tương phản 0,5 + tâm 0,5** | 0,2244 | 0,7200 | 0,6791 | 0,2522 | 0,1854 | **0,1181** | **0,1500** | **18/48** |
| H3c: tương phản 1,0 | 0,2293 | 0,7173 | 0,6723 | 0,1973 | 0,1666 | 0,0839 | 0,1250 | 19/48 |
| H1+H3: rank 0,5 + tương phản 0,5 | 0,2255 | 0,7175 | 0,6758 | 0,2121 | 0,1620 | 0,0909 | 0,1000 | 20/48 |

### 21.1. Đây là cấu hình tốt nhất cho đỉnh xếp hạng

**H3b vượt trần 0,09** mà hướng 1 và 2 đã bão hoà: prec@k trung vị **0,1181**, cao nhất trong mọi cấu hình đã đo. Quan trọng hơn, nó **gần như không mất MCC**: 0,1854 so với 0,1857 của mốc — trong khi H1 ở rw=0,5 mất xuống 0,1812 và H2 mất xuống 0,1698. AUROC cũng gần mốc nhất (0,7200 so với 0,7219).

Giá duy nhất đáng kể là **AP: 0,2244 so với 0,2363**, giảm 0,0119.

So ba hướng ở đúng chỉ số chúng cùng nhắm:

| | prec@k tv | trượt sạch | MCC | AP |
|---|---|---|---|---|
| H1 (rw 0,5) | 0,0909 | 19/48 | 0,1812 | 0,2310 |
| H2 | 0,0839 | 20/48 | 0,1698 | 0,2221 |
| **H3b** | **0,1181** | **18/48** | **0,1854** | 0,2244 |

### 21.2. Vì sao kết quả này đáng tin hơn tôi tưởng

Phép kiểm tiền đề ở §6b cho thấy hình dạng epitope gần như không phân biệt được với mảng bề mặt liên thông ngẫu nhiên cùng kích thước (AUC tốt nhất 0,636 cho đường kính địa tuyến, SASA 0,538, độ phẳng 0,446). Tôi đã nói trước rằng nếu hướng 3 thắng thì **không thể là nhờ hình học**. Nó thắng, nên phần thắng phải đến từ chỗ khác: `z` học được cụm residue nào hay bị kháng thể chạm cùng nhau, chứ không phải khoanh ra hình dạng nào trông giống epitope.

Hai điểm củng cố cách đọc đó:
- **Thêm `center_bce` giúp thật.** H3b hơn H3a ở prec@k (0,1181 so với 0,0909), F1 (0,2522 so với 0,2419) và MCC (0,1854 so với 0,1807). Nhãn tâm là thứ duy nhất trong cả thiết kế nói "một epitope có một tâm", tức là thông tin về **số lượng và vị trí dấu chân**, không phải về hình dạng.
- **Tăng tương phản lên 1,0 làm xấu đi** (H3c: F1 sụt xuống 0,1973). Nên hiệu ứng không đơn điệu theo trọng số — nó không phải là một dạng chính quy hoá chung mà nhiều hơn thì tốt hơn.

### 21.3. Những điều KHÔNG đứng được

- **H1+H3 không cộng dồn, lại còn kém hơn cả hai.** F1 0,2121 và MCC 0,1620 đều thấp hơn H1 đơn lẻ và H3b đơn lẻ. Ba can thiệp này cạnh tranh nhau, không bổ trợ.
- **AUROC trong vẫn không cải thiện ở bất kỳ cấu hình nào** (cao nhất 0,6791 so với 0,6834 của mốc). Giống §20.1: chỉ số này có trọng số theo số cặp nên kháng nguyên dài chi phối.
- **Vẫn chưa dùng được trên thực tế.** prec@k trung vị 0,1181 nghĩa là kháng nguyên trung vị đúng khoảng **1 trên 8** dư lượng ở đỉnh, và **18/48 kháng nguyên vẫn trượt sạch**. Tiến từ 25/48 xuống 18/48 là thật nhưng không đổi được bản chất: mô hình chưa định vị được epitope trên hơn một phần ba số kháng nguyên.
- **Không có cấu hình nào thắng toàn bộ.** AP và AUROC cao nhất vẫn ở mốc.

### 21.4. Chi phí

Bật mục tiêu vùng làm epoch chậm từ 1,5s lên 21–30s: `region_contrastive` và `center_bce` đều là vòng lặp Python trên từng thành phần của từng kháng nguyên. Nếu giữ hướng này thì phải vector hoá hai hàm đó trước khi mở rộng quy mô.
