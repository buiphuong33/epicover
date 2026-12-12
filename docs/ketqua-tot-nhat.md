# epicover — kết quả tốt nhất

Dự đoán epitope tế bào B ở mức residue. Báo cáo này độc lập: mọi con số, giao thức và
đối chứng cần để đánh giá đều có ở đây. Nhật ký đầy đủ của mọi thí nghiệm (kể cả các
hướng đã thất bại) ở `report.md`.

Cập nhật: 2026-12-11. Sơ đồ kiến trúc: `docs/kien-truc-tot-nhat.drawio`.

---

## 1. Kết quả

Mọi số là **mean ± std qua 5 fold**. Tỉ lệ dương **0,1348 ± 0,0115**.

| phương pháp | AP | AUPRC | AUROC | F1 | MCC |
|---|---|---|---|---|---|
| **`seqSmooth+geom53`** | **0,3330 ± 0,0238** | 0,3327 ± 0,0239 | **0,7479 ± 0,0336** | **0,3716 ± 0,0137** | **0,2602 ± 0,0262** |
| **`seqSmooth+geom39`** | 0,3308 ± 0,0207 | 0,3306 ± 0,0208 | 0,7448 ± 0,0341 | 0,3680 ± 0,0156 | 0,2539 ± 0,0272 |
| `seq_bce` (chỉ ESM-C) | 0,2755 ± 0,0125 | 0,2751 ± 0,0126 | 0,6905 ± 0,0305 | 0,3210 ± 0,0122 | 0,1990 ± 0,0170 |
| `geom_only` (chỉ cấu trúc) | 0,2451 ± 0,0233 | 0,2448 ± 0,0234 | 0,6865 ± 0,0437 | 0,3201 ± 0,0195 | 0,1867 ± 0,0383 |
| đoán ngẫu nhiên | 0,1348 ± 0,0115 | — | 0,500 | — | 0 |

Precision / recall của bản tốt nhất: **0,3082 ± 0,0389** / **0,4865 ± 0,0773**
(nền `seq_bce`: 0,2735 ± 0,0216 / 0,3994 ± 0,0687).

**AP = 2,47× mức ngẫu nhiên.**

### So với nền chỉ dùng mô hình ngôn ngữ

```
+0,0575 ± 0,0213 AP  (+20,9%)
5/5 fold dương: +0,0549  +0,0290  +0,0815  +0,0750  +0,0469
theo cặp từng kháng nguyên: thắng 61,6% trên 718 kháng nguyên, p = 3,5e-14
```

### Mốc tham chiếu từng-residue thuần hình học (sklearn, cùng 5 fold)

| | AP | AUROC |
|---|---|---|
| logreg / chỉ RSA | 0,1492 ± 0,0132 | 0,5373 ± 0,0094 |
| logreg / RSA + one-hot residue | 0,1574 ± 0,0096 | 0,5496 ± 0,0089 |
| histgb / 33 chiều kênh | 0,1892 ± 0,0094 | 0,6070 ± 0,0201 |

**RSA — đặc trưng kinh điển của bài toán này — gần như vô dụng một mình** (AUROC
0,537), và cộng với loại residue gần như không cộng thêm gì.

---

## 2. Phương pháp

### Đầu vào — chỉ kháng nguyên

| | |
|---|---|
| trình tự công bố | → ESM-C 6B (đóng băng) → embedding `[n, 2560]` |
| cấu trúc PDB/CIF | chuỗi đích **cộng** các chuỗi kháng nguyên khác trong phức hợp |

**Kháng thể không bao giờ là đầu vào.** Nó chỉ sinh nhãn, và bị loại khỏi mọi phép
tính SASA — nếu không, vùng bị kháng thể che chính là epitope, tức rò nhãn.

### Tiền xử lý

1. SASA tính **hai lần**: `rsa_chain` (chuỗi đơn độc), `rsa_context` (trong phức hợp,
   đã loại kháng thể)
2. Lọc residue bề mặt `rsa_chain ≥ 0,20` → **n ≈ 126 residue/kháng nguyên**
3. Căn trình tự BLOSUM62 giữa trình tự công bố và trình tự cấu trúc → ánh xạ
   embedding; residue không căn được nhận `label = −1` và bị **mask khỏi loss**
4. Đồ thị kNN **k = 16** trên toạ độ CA của residue bề mặt

### Hai nhánh — huấn luyện riêng, loss BCE `pos_weight = 8`

**`f_seq`** — MLP theo **từng residue độc lập**, 1.844.225 tham số. Không thấy một
bit cấu trúc nào, nên không có ngữ cảnh không gian.

```
LayerNorm(2560) → Linear(2560→512) → 2×[LN → Linear → GELU → Dropout] + residual → Linear(512→1)
```

**`g`** — GNN bất biến phép quay, 362.898 tham số (bản 39 chiều).

```
đỉnh 39: one-hot residue 21 + RSA 2 + hình học bề mặt 10 + φ/ψ/ω 6
cạnh 49: RBF khoảng cách CA–CA 32 + khoảng cách trình tự 8 + hình chiếu hệ quy chiếu N-CA-C 9
LayerNorm(39) → Linear(39→128) → 3 × InvariantMessageLayer → head → 1
```

`geom53` thêm 4 kênh nữa (`hydrophobic_patch`, `electrostatics_coarse`,
`multichain_context`, `glycan_sequon`), xem §5.

**Bất biến phép quay đúng theo cấu tạo:** không nhận toạ độ thô, không cập nhật toạ
độ, mọi hình học vào qua **vô hướng bất biến** ở cạnh (khoảng cách và hình chiếu vào
hệ quy chiếu cục bộ, vốn quay cùng phân tử). Không cần augmentation, không cần loss
phụ. `tests/test_rotation_invariance.py` kiểm bằng số.

### Ba bước hậu xử lý

```
1. làm trơn   p_trơn    = Â · p_seq                             Â = kề chuẩn hoá, đồ thị bề mặt 8 Å
              logit_ss  = (1−b)·logit(p_seq) + b·logit(p_trơn)   b = 0,45–0,75 chọn trên VAL
2. gộp        logit_cuối = (1−w)·logit_ss + w·logit_geom          w = 0,45–0,75 chọn trên VAL
3. ngưỡng     chọn trên VAL theo MCC, áp lên TEST
```

Bước 1 và 2 cộng lại chỉ có **hai tham số vô hướng**, không gradient, không epoch.

**Thứ tự quan trọng:** làm trơn **trước** rồi gộp cho F1 0,3716; gộp trước rồi làm
trơn sau chỉ đạt F1 ≈ 0,35.

### Đầu ra

Xác suất là epitope cho **từng residue bề mặt**, cộng nhãn nhị phân ở ngưỡng đã chọn.
Suy luận **chỉ cần kháng nguyên**.

### Chuỗi đóng góp

```
seq_bce (ESM-C, BCE)                  0,2755
+ làm trơn 1 bước địa tuyến            0,2978   +0,0223 ± 0,0074
+ gộp logit hình học 33 chiều          0,3185   +0,0207
+ kênh φ/ψ/ω (và 4 kênh khác)          0,3330   +0,0145
                                      ───────────────────
                                      +0,0575 ± 0,0213
```

**Chỉ hai bước đầu không cần huấn luyện.** Bước thứ ba **phải huấn luyện lại** `g`
với 39/53 chiều đầu vào (5 lần train). Nên "+0,0430 đầu là miễn phí", không phải
toàn bộ +0,0575.

---

## 3. Giao thức đánh giá

| | |
|---|---|
| dữ liệu | RoBep, 756 kháng nguyên; **718 dùng được** (xem §6) |
| chia fold | **5 fold theo CỤM** (`cluster_kfold`), xác nhận **0 cụm** bắc qua train/val/test |
| mỗi fold | train 492 / val 82–83 / test 143–144 kháng nguyên |
| residue | chỉ bề mặt, ~85.000 residue có nhãn tổng cộng |
| ngưỡng | chọn trên **val** theo MCC, áp lên test — **không** tối ưu trên tập đo |
| độ phân tán | **mean ± std qua 5 fold** (std mẫu, `ddof=1`) |
| so hai phương pháp | **phép kiểm theo cặp từng kháng nguyên** (Wilcoxon), kèm số ca hoà và tỉ lệ thắng trên phần không hoà |
| CI gộp | bootstrap lấy lại mẫu theo **kháng nguyên**, không theo residue |

Chia theo cụm là bắt buộc: nhiều kháng nguyên là cùng protein ở các cấu trúc PDB khác
nhau. Chia ngẫu nhiên theo kháng nguyên thì mô hình chỉ cần *nhớ* protein là đoán
đúng, và điểm bị thổi phồng.

Phép căn nhãn đã kiểm trên toàn bộ 756: tỉ lệ đồng nhất BLOSUM62 trung vị **1,0000**,
residue không căn được trung vị **0,0000**.

---

## 4. Đối chứng — bảy phép kiểm, tất cả đã chạy

| đối chứng | câu hỏi | kết quả |
|---|---|---|
| **A. `seq_only` + BCE** | mốc nền đã ở trạng thái tốt nhất chưa? | 0,2755 vs focal 0,2704 → **đã dùng mốc đúng** |
| **B. gộp mô hình đã PHÁ hình học** | phần tăng là hình học hay chỉ "có mô hình thứ hai"? | hình học thật **+0,0195, p = 1,4e-04**; hình học đã phá **+0,0055, p = 0,52** → **là hình học** |
| **C. hoán vị `node_feat`** | tín hiệu hình học ở đỉnh hay cạnh? | hoán vị vẫn giữ **71%** → tín hiệu ở **cạnh** |
| **D. làm trơn vs hình học** | hai thứ có trùng nhau? | chồng lấn chỉ **~19%** → **bổ sung nhau** |
| **E. quét dung lượng `g`** | mô hình to hơn có giúp? | 5 cấu hình 362K→2,72M, **không cái nào vượt** 362K |
| **F. cổng học theo kháng nguyên** | chọn nhánh theo kháng nguyên có hơn trọng số cố định? | R² = **−0,22**; cổng thật ≈ cổng học trên nhãn **xáo trộn** → **không** |
| **G. bộ làm trơn HỌC ĐƯỢC** | học có hơn hằng số chọn trên val? | học trọng số trộn **+0,0001 ± 0,0016**; học theo hình học cạnh +0,0086 nhưng **p = 0,187** → **không** |

Đối chứng **B** là quan trọng nhất: nó chặn phản biện "phần tăng chỉ là đa dạng
ensemble". Gộp một mô hình thứ hai đã bị phá hình học cho **+0,0055 không có ý
nghĩa** (p = 0,52), còn theo cặp thì trung bình **âm**.

### Phân rã: làm trơn và hình học bổ sung nhau

Phép đo này chạy trên nền `seq_only` **focal** và `geom33` focal (`runs/context_family/`)
— đó là bộ bốn số duy nhất đo trên **cùng một** nền, nên là bộ dùng được để tách hai
nguồn. Các con số ở §1 dùng nền BCE và kênh 39/53 chiều nên cao hơn.

```
seq                     0,2704 ± 0,0137
+ CHỈ làm trơn          0,2955 ± 0,0220   +0,0251
+ CHỈ hình học (gộp)    0,3018 ± 0,0242   +0,0314
+ cả hai                0,3162 ± 0,0260   +0,0458
```

Nếu hai nguồn trùng lặp thì gộp cả hai chỉ cho ≈ +0,0314. Thực tế **+0,0458**:
- hình học thêm **+0,0207** lên trên `seq` **đã làm trơn** → không phải chỉ là làm trơn
- làm trơn thêm **+0,0144** lên trên bản **đã gộp** → không phải chỉ là hình học
- chồng lấn ~**19%** (0,0251 + 0,0314 = 0,0565 so với 0,0458 thực tế)

---

## 5. `geom53` so với `geom39`: dùng cái nào

```
geom53 (53 chiều)  AP 0,3330 ± 0,0238
geom39 (39 chiều)  AP 0,3308 ± 0,0207
chênh +0,0022 — NHỎ HƠN std của cả hai, không phân biệt được
```

**Khuyến nghị dùng `geom39`.** Nó chỉ thêm `backbone_dihedral` — kênh **duy nhất** có
cơ sở riêng lẻ khi thử một mình (**+0,0241 ± 0,0092**, p = 3,9e-04). Bốn kênh còn lại
trong `geom53` đều **p > 0,45** khi thử riêng:

| kênh thêm vào 33 chiều | hiệu AP | p (theo cặp) |
|---|---|---|
| **`backbone_dihedral`** (φ/ψ/ω) | **+0,0241 ± 0,0092** | **3,9e-04** |
| `glycan_sequon` | +0,0028 ± 0,0121 | 0,451 |
| `hydrophobic_patch` | −0,0000 ± 0,0053 | 0,935 |
| `multichain_context` | −0,0002 ± 0,0189 | 0,806 |
| `electrostatics_coarse` | −0,0003 ± 0,0063 | 0,691 |

Bốn kênh hoá học cho **đúng số 0**, không phải hiệu ứng nhỏ. Lý do: `residue_onehot`
21 chiều đã mã hoá đủ loại residue, mà điện tích hình thức và chỉ số Kyte-Doolittle
là **hàm xác định của loại residue** — biến đổi đơn ánh của thông tin đã có.

`backbone_dihedral` cho **+0,0241 khi `geom_only` chạy một mình**, còn **+0,0123 sau
khi gộp với ESM-C** (sống sót ~51%) — mô hình ngôn ngữ đã biết một phần.

Lưu ý: cấu trúc bậc hai **tường minh** (DSSP 3 lớp qua `pydssp`) **kém hơn** φ/ψ/ω ở
5/5 fold, và thêm vào φ/ψ/ω còn **làm xấu có ý nghĩa** (p = 0,028). Nên cơ chế của
φ/ψ/ω **không phải** "mã hoá cấu trúc bậc hai" — vẫn chưa biết nó là gì.

---

## 6. Giới hạn — đọc trước khi dùng con số

**F1 gần như không được cải thiện bởi làm trơn.** `seq_bce` F1 0,3210 ± 0,0122;
`seqSmooth` 0,3143 ± 0,0521 — **thấp hơn**, và std nhảy gấp 4 lần. Mọi cải thiện của
làm trơn nằm ở **xếp hạng** (AP/AUROC/MCC), không ở quyết định sau ngưỡng. Nếu ứng
dụng cần một **tập residue dứt khoát**, phần đóng góp này gần như không thấy. Bản tốt
nhất đạt F1 0,3716 nhờ nhánh hình học, không nhờ làm trơn.

**AUPRC lệch AP chỉ 0,0003** ở mọi phương pháp. Chúng **không phải hai bằng chứng độc
lập** — báo cả hai trong bài sẽ làm người đọc tưởng có hai xác nhận.

**38/756 kháng nguyên không bao giờ được dùng.** `cluster_kfold` dựng pool từ
`data_splits.json` nên bỏ đúng 38 kháng nguyên mà chế độ `official` cũng bỏ. Đã phân
tích cả 38: tất cả thuộc một PDB mà chuỗi khác đã được giữ; **20 cái** giống > 0,9 với
chuỗi được giữ (bản sao gần trùng, loại đi là đúng), nhưng **15 cái** giống < 0,5
(protein khác thật — **dữ liệu thật bị mất**).

**Nhãn hợp qua các cấu trúc cùng cụm.** `epitopes.csv` hợp nhãn theo cụm, nên tỉ lệ
dương thật là **0,1334–0,1348**, không phải 0,094 như một số comment trong config ghi.
Mọi so sánh với "mức ngẫu nhiên" trong báo cáo này dùng con số đã kiểm.

**Trần trên của việc chọn theo kháng nguyên chỉ còn +0,010 ± 0,0136.** Oracle chọn
trọng số gộp tối ưu cho từng kháng nguyên (dùng nhãn test, gian lận có chủ đích) chỉ
hơn trọng số cố định **+0,0101**, với std lớn hơn trung bình và một fold **âm**. Đường
ống này **đã gần sát trần** của họ phương pháp gộp hai nhánh.

**Chưa thử, cần dữ liệu ngoài không có trên máy:** bảo tồn MSA, điện thế
Poisson–Boltzmann, độ linh động ensemble. Không công cụ nào có sẵn (`apbs`, `pdb2pqr`,
`msms`, `freesasa`, `hhblits`, `jackhmmer`); MSA còn cần CSDL UniRef 50–100 GB.

---

## 7. Tái lập

```bash
pytest tests -q                 # 97 bài, vài giây, không cần dữ liệu
python scripts/smoke_test.py    # 3 ô trên dữ liệu tổng hợp, ~30s
```

Dữ liệu trỏ sang RoBep bằng symlink (`data/robep`, `data/pdb`); embedding ESM-C phải
chuyển từ `.h5` sang `.npy` (`(L, 2560) float32`). Chi tiết ở `report.md` §4.

Kết quả đã lưu:

| | |
|---|---|
| `runs/best_pipeline/` | bảng chính §1 |
| `runs/controls/` | đối chứng A, B, C |
| `runs/channel_test/` | bảng kênh §5 |
| `runs/dssp_test/` | DSSP so với φ/ψ/ω |
| `runs/depth_sweep/` | quét dung lượng (đối chứng E) |
| `runs/gate/` | cổng học được (đối chứng F) |
| `runs/smoother/` | bộ làm trơn học được (đối chứng G) |
| `runs/baselines_sklearn/` | mốc sklearn §1 |

Mã nguồn thêm vào trong quá trình này: `epicover/data/geodesic.py`,
`epicover/models/smoother.py`, `epicover/channels/dssp.py`,
`scripts/baselines_sklearn.py`, cùng `tests/test_geodesic.py`,
`tests/test_smoother.py`.

---

## CẢNH BÁO — mọi con số trên là NỘI BỘ (bộ RoBep), không phải blind

Kiểm trên tập blind test ngoài của epitope3D (49 kháng nguyên, `report.md` §10) cho
kết quả đảo:

- AP tụt theo độ sạch: 0,2872 (cả 49, còn rò rỉ đồng dạng) → 0,1833 (fair 23) →
  **0,1188 ± 0,0163 (10 kháng nguyên identity < 0,3 với train của tôi)**, AUROC
  0,5798 ± 0,0308. Tức chỉ 1,29× ngẫu nhiên, so với 2,47× nội bộ.
- **Nhánh hình học làm HẠI trên blind45**: −0,0371 ± 0,0198 AP, 5/5 fold âm, âm ở
  mọi tập con — ngược hẳn dấu +0,0330 nội bộ.
- Chỉ **bước làm trơn** chuyển được: `seqSmooth` thắng `seq_bce` ở cả bốn tập con và
  là biến thể tốt nhất trên blind45.

Mô hình nên đem dùng thật là **seq_bce + làm trơn**, không phải `seqSmooth+geom39`.
