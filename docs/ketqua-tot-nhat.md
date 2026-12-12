# epicover — kết quả tốt nhất

Dự đoán epitope tế bào B ở mức residue. Báo cáo này độc lập: mọi con số, giao thức và
đối chứng cần để đánh giá đều có ở đây. Nhật ký đầy đủ của mọi thí nghiệm (kể cả các
hướng đã thất bại và các giả thiết của tôi bị đo đạc bác bỏ) ở `report.md`.

Cập nhật: 2026-12-12. Sơ đồ kiến trúc ba nhánh: `docs/kien-truc-tot-nhat.drawio`.

---

## 0. Đọc cái này trước

Có **hai tập đánh giá** và **hai con số rất khác nhau**. Chúng không so được với nhau:

| | AP | đọc thế nào |
|---|---|---|
| **RoBep nội bộ**, 5 fold theo cụm | **0,3508 ± 0,0296** | chỉ dùng để so các biến thể **trên cùng giao thức** |
| **blind45 epitope3D**, 10 fold | **0,2363** | **con số nên công bố ra ngoài** |

Khoảng cách **0,18 AP** là **rò rỉ đồng dạng**, đã đo bằng ba cách độc lập (§4). Con số
0,3508 **không phải** năng lực thật trên kháng nguyên chưa từng thấy.

---

## 1. Kiến trúc hiện tại — ba nhánh, hợp nhất ở mức logit

Thay đổi lớn nhất so với bản trước của tệp này: thêm **ESM-IF1** (mô hình gập ngược,
`esm_if1_gvp4_t16_142M_UR50`, 512 chiều / residue). Nó là thắng lợi lớn nhất của cả
giai đoạn.

| nhánh | chế độ | đầu vào | đóng góp lên `esmcSmooth` |
|---|---|---|---|
| `esmc` | `seq_only` | ESM-C 6B, 2560 chiều | nền; mạnh nhất khi đi một mình |
| `esmif` | `seq_only` | ESM-IF1, 512 chiều | **+0,0552 AP** |
| `gnnIF` | `geom_only` | geom39 + ESM-IF1 ở đỉnh | +0,0035 AP |

Ba nhánh **không chia sẻ tham số** và không nhìn thấy nhau trong lúc huấn luyện. Mỗi
nhánh được trộn với bản làm trơn của chính nó, rồi hợp nhất logit **hai bước**:

```
mỗi nhánh:  logit_trộn = (1−b)·logit(p) + b·logit(Â·p)      Â = kề chuẩn hoá, bề mặt 8 Å
bước 1:     logit_2 = w₁·logit(esmif) + (1−w₁)·logit(esmc)
bước 2:     logit_3 = w₂·logit(gnnIF) + (1−w₂)·logit_2
tổ hợp:     trung bình xác suất qua các fold
ngưỡng:     phân vị khớp tỉ lệ dương ở ngưỡng tối ưu MCC trên val  (xem §6)
```

Mọi trọng số `b, w₁, w₂` chọn trên **tập val của từng fold** bằng lưới 21 điểm,
**không bao giờ** trên tập đo.

**Chế độ `residual`** (`logit = f_seq(đóng băng).detach() + g`) **không nằm trong cấu
hình tốt nhất** — ba nhánh hiện tại gồm hai ô `seq_only` và một ô `geom_only`, hợp
nhất ở ngoài mô hình. Lớp `ResidualEpitopeModel` vẫn hỗ trợ cả ba chế độ.

### Đầu vào — chỉ kháng nguyên

| | |
|---|---|
| trình tự công bố | → ESM-C 6B (đóng băng) → `[n, 2560]` |
| cấu trúc PDB/CIF | → ESM-IF1 (đóng băng) → `[n, 512]`; và → kênh hình học |

**Kháng thể không bao giờ là đầu vào ở bất kỳ đâu.** Nó chỉ sinh nhãn, và bị loại khỏi
mọi phép tính SASA — nếu không, vùng bị kháng thể che chính là epitope, tức rò nhãn.

### Hai nhánh mạng, tham số

**`f_seq`** — MLP theo **từng residue độc lập**. Không thấy một bit cấu trúc nào.

```
LayerNorm(d) → Linear(d→512) → 2×[LN → Linear → GELU → Dropout] + residual → Linear(512→1)
```

**`g`** — GNN bất biến phép quay, 362.898 tham số (bản 39 chiều).

```
đỉnh 39: one-hot residue 21 + RSA 2 + hình học bề mặt 10 + φ/ψ/ω 6   (+ ESM-IF1 512)
cạnh 49: RBF khoảng cách CA–CA 32 + khoảng cách trình tự 8 + hình chiếu hệ N-CA-C 9
Linear(39[+512]→128) → 3 × InvariantMessageLayer → LN → MLP → 1
```

**Bất biến phép quay đúng theo cấu tạo:** không nhận toạ độ thô, không cập nhật toạ
độ, mọi hình học vào qua **vô hướng bất biến** ở cạnh. Không cần augmentation, không
cần loss phụ. `tests/test_rotation_invariance.py` kiểm bằng số. Và **không có đường tắt**
từ đặc trưng đỉnh ban đầu đến đầu ra, nên nhánh hình học không thể bị bỏ qua.

### Tiền xử lý

1. SASA tính **hai lần**: `rsa_chain` (chuỗi đơn độc), `rsa_context` (trong phức hợp,
   đã loại kháng thể)
2. Lọc residue bề mặt — **`rsa_chain ≥ 0,20` trên RoBep**, **`≥ 0,15` trên epitope3D**
   (khớp giao thức EpiGraph), mẫu số MAX_ASA của Tien
3. Căn trình tự BLOSUM62 giữa trình tự công bố và trình tự cấu trúc → ánh xạ
   embedding; residue không căn được nhận `label = −1` và bị **mask khỏi loss**
4. Đồ thị kNN **k = 16** trên toạ độ CA của residue bề mặt

---

## 2. Kết quả trên RoBep (nội bộ, 5 fold theo cụm)

Mean ± std qua 5 fold. Tỉ lệ dương **0,1348 ± 0,0115**. Bộ lọc `rsa ≥ 0,20`.

| phương pháp | AP | AUROC | F1 | MCC |
|---|---|---|---|---|
| **`esmcSmooth+esmif+geom39`** | **0,3508 ± 0,0296** | **0,7583 ± 0,0232** | **0,3884 ± 0,0135** | **0,2796 ± 0,0179** |
| `esmcSmooth+esmif` | 0,3431 ± 0,0279 | 0,7491 ± 0,0212 | 0,3781 ± 0,0152 | 0,2705 ± 0,0210 |
| `esmcSmooth+geom53` *(tốt nhất trước đây)* | 0,3315 ± 0,0227 | 0,7474 ± 0,0342 | 0,3693 ± 0,0150 | 0,2577 ± 0,0276 |
| `esmcSmooth+geom39` | 0,3301 ± 0,0203 | 0,7442 ± 0,0343 | 0,3660 ± 0,0165 | 0,2506 ± 0,0281 |
| `esmifSmooth` | 0,3019 ± 0,0329 | 0,7222 ± 0,0168 | 0,3516 ± 0,0215 | 0,2335 ± 0,0256 |
| `esmcSmooth` | 0,2978 ± 0,0093 | 0,7099 ± 0,0306 | 0,3143 ± 0,0521 | 0,2175 ± 0,0294 |
| `esmc` (chỉ ESM-C) | 0,2755 ± 0,0125 | 0,6905 ± 0,0305 | 0,3210 ± 0,0122 | 0,1990 ± 0,0170 |
| `esmif` (chỉ ESM-IF1) | 0,2733 ± 0,0185 | 0,7012 ± 0,0130 | 0,3300 ± 0,0143 | 0,2035 ± 0,0133 |
| đoán ngẫu nhiên | 0,1348 ± 0,0115 | 0,500 | — | 0 |

So với nền `esmcSmooth`, theo cặp từng kháng nguyên:

| | hiệu AP | thắng theo KN | p |
|---|---|---|---|
| **+esmif+geom39** | **+0,0530 ± 0,0289** (5/5 fold) | **62,8%** | **6,9e-19** |
| +esmif | +0,0453 ± 0,0268 (5/5 fold) | 61,0% | 1,1e-16 |

### Phát hiện chính: cách mã hoá cấu trúc quan trọng hơn bản thân cấu trúc

Nhánh hình học **thủ công** — 32 RBF khoảng cách, 8 cách biệt chuỗi, 9 hình chiếu hệ
cục bộ, φ/ψ/ω, SASA, 5 kênh hoá học — chỉ đóng góp khoảng **±0,02 AP** và **đổi dấu
tuỳ giao thức**. Cùng loại thông tin đó đi qua một mô hình gập ngược đã tiền huấn
luyện đóng góp **+0,0552**, tức **khoảng 16 lần**.

Vấn đề chưa bao giờ là cấu trúc không mang tin. Vấn đề là cách tôi mã hoá cấu trúc
quá kém.

### Mốc tham chiếu thuần hình học (sklearn, cùng 5 fold)

| | AP | AUROC |
|---|---|---|
| logreg / chỉ RSA | 0,1492 ± 0,0132 | 0,5373 ± 0,0094 |
| logreg / RSA + one-hot residue | 0,1574 ± 0,0096 | 0,5496 ± 0,0089 |
| histgb / 33 chiều kênh | 0,1892 ± 0,0094 | 0,6070 ± 0,0201 |

**RSA — đặc trưng kinh điển của bài toán này — gần như vô dụng một mình** (AUROC
0,537), và cộng loại residue gần như không cộng thêm gì.

---

## 3. Kết quả trên blind45 của epitope3D — con số nên công bố

Huấn luyện trên **260 kháng nguyên train của epitope3D**, đo trên **45 kháng nguyên
blind** (48 chuỗi có nhãn dùng được). Tổ hợp 10 fold, bộ lọc `rsa ≥ 0,15`.

**Không có cấu hình nào thắng toàn bộ** — phải chọn theo chỉ số:

| | AP | AUROC | F1 | MCC | prec@k trung vị | trượt sạch |
|---|---|---|---|---|---|---|
| **mốc ba nhánh** | **0,2363** | **0,7219** | 0,2468 | **0,1857** | 0,0000 | 25/48 |
| **H3b** (+ mục tiêu vùng) | 0,2244 | 0,7200 | **0,2522** | 0,1854 | **0,1181** | **18/48** |
| H1 (xếp hạng trong KN, rw 0,5) | 0,2310 | 0,7225 | 0,2558 | 0,1812 | 0,0909 | 19/48 |
| H2 (chọn ckpt theo prec@k) | 0,2221 | 0,7208 | 0,2669 | 0,1698 | 0,0839 | 20/48 |
| H1+H2 | 0,2232 | 0,7171 | 0,2682 | 0,1711 | 0,0839 | 19/48 |

- Cần **AP / AUROC** cao nhất → **mốc**.
- Cần **định vị trên từng kháng nguyên** → **H3b**, và nó gần như không mất MCC
  (0,1854 so với 0,1857).

### So với EpiGraph — đọc kỹ chỗ này

| | AUC-PR | AUROC | F1 | MCC |
|---|---|---|---|---|
| epicover (mốc ba nhánh) | **0,2363** | 0,7219 | 0,2468 | 0,1857 |
| epicover (H3b) | 0,2244 | 0,7200 | 0,2522 | 0,1854 |
| **EpiGraph — số CÔNG BỐ** | 0,23 | **0,73** | **0,29** | 0,19 |

**Tôi KHÔNG chạy được EpiGraph.** Không dùng checkpoint của họ, cũng không train lại.
Số trên lấy từ bài báo: Choi & Kim, *Scientific Reports* 2024 (PMC11554790), đọc từ
bảng trong XML qua NCBI EFetch.

Lý do không chạy được: `evaluate.py` cần `epitope3d_test_data.pkl` — **không có trong
repo** `sj584/EpiGraph`, repo chỉ phát hành PDB thô. Dựng lại `.pkl` cần ESM-IF1 +
ProtTrans + **binary DSSP** (`mkdssp`), mà máy không có `mkdssp` và cài cần sudo.

**Nên phép so sánh này yếu ở ba chỗ, không được trình bày như so sánh trực tiếp:**

1. **Không cùng một lần chạy.** Không có hạt giống chung, không có chia fold chung.
2. **Bộ lọc bề mặt khác nhau.** Họ dùng Sander qua DSSP ngưỡng 0,15; tôi dùng mẫu số
   Tien ngưỡng 0,15. Hệ số chuyển đổi đo được trung bình **1,015** nên hai bộ lọc cho
   tỉ lệ dương gần như bằng nhau — nhưng "gần như" không phải "bằng", và F1/MCC rất
   nhạy với chuyện này. (Tôi từng đoán hệ số là 1,25; **đoán sai**, giá trị đo là 1,015.)
3. **Không có độ phân tán cho số của họ.** Bài báo cho một con số; số của tôi là trung
   bình 10 fold. Khoảng cách F1 0,04 có thể nằm trong dao động giữa các lần chạy của họ.

---

## 4. Rò rỉ đồng dạng — vì sao 0,3508 không phải năng lực thật

Đo bằng **ba cách độc lập**, cả ba đồng ý:

| cách đo | kết quả |
|---|---|
| **a.** RoBep nội bộ → thật sự mù | 0,3308 → **0,1496 ± 0,0184**. Khe **0,18** |
| **b.** huấn luyện trên 260 KN sạch hơn của epitope3D | nội bộ 0,1773 → mù 0,1600. **Khe đóng hẳn** |
| **c.** 718 KN train so với 260 KN train, trên 10 KN sạch với cả hai | 0,1496 so với 0,1420. **Bằng nhau** |

Cách (b) và (c) cùng nói một chuyện: thêm dữ liệu huấn luyện **không** giúp khi dữ
liệu đó đồng dạng với tập đo. Phần lớn 0,18 là mô hình **nhớ protein**, không phải
học epitope.

Chia fold theo cụm là bắt buộc vì nhiều kháng nguyên là cùng protein ở các cấu trúc
PDB khác nhau. Chia ngẫu nhiên theo kháng nguyên thì mô hình chỉ cần *nhớ* protein là
đoán đúng.

---

## 5. Điểm yếu đã định vị được: đỉnh xếp hạng của từng kháng nguyên

Các chỉ số gộp che mất chuyện này. Đo lại cho **mỗi kháng nguyên một phiếu**:

```
gộp toàn bộ, @1% điểm cao nhất      precision 0,4923   (5,02× ngẫu nhiên)
gộp toàn bộ, @9,8%                  precision 0,2574   (2,63×)

precision@k_thật, TRUNG VỊ từng KN  0,0000   ← kháng nguyên trung vị đúng KHÔNG dư lượng nào
                                    trung bình 0,1864  (chỉ 1,27× ngẫu nhiên)
25/48 kháng nguyên trượt sạch;  chỉ 5/48 đạt ≥ 0,5
```

Mô hình phân biệt được **kháng nguyên nào** giàu epitope nhưng **không định vị được**
trên phần lớn từng kháng nguyên. AUROC gộp gần như hoàn toàn là một đại lượng
**liên-kháng-nguyên**: 97,84% cặp (dương, âm) là cặp bắc qua hai kháng nguyên khác
nhau, và AUROC_liên (0,7101) > AUROC_trong (0,6569).

### Ba hướng đã thử để tấn công chỗ này

| hướng | cơ chế | prec@k tv | trượt sạch | giá |
|---|---|---|---|---|
| **H1** | `within_antigen_rank`: xếp hạng theo cặp chỉ trong cùng KN, cộng vào BCE | 0,0909 | 19/48 | AP −0,005 |
| **H2** | chọn checkpoint theo `prec_at_k_median` thay vì AP | 0,0839 | 20/48 | AP −0,014, MCC −0,016 |
| **H3b** | `region_contrastive` (InfoNCE trong từng KN) + `center_bce` làm **loss phụ** | **0,1181** | **18/48** | AP −0,012, MCC −0,0003 |

**H3b là cấu hình tốt nhất cho mục tiêu này**: nó vượt được trần ≈ 0,09 mà H1 và H2
bão hoà, và gần như không mất MCC.

Hai dấu hiệu cho thấy H3b thắng **không nhờ hình học** (đúng như dự đoán trước khi
chạy, vì phép kiểm tiền đề cho thấy hình dạng epitope gần như không phân biệt được
với mảng bề mặt liên thông ngẫu nhiên cùng kích thước, AUC tốt nhất 0,636):
- thêm `center_bce` giúp thật (H3b hơn H3a ở prec@k, F1 và MCC) — nhãn tâm nói về
  **số lượng và vị trí dấu chân**, không về hình dạng
- tăng trọng số tương phản lên 1,0 thì **xấu đi** (F1 sụt xuống 0,1973) — nên đây
  không phải chính quy hoá chung kiểu nhiều hơn thì tốt hơn

### Những điều KHÔNG đứng được

- **Ba can thiệp cạnh tranh nhau, không cộng dồn.** H1+H2 không hơn từng cái; H1+H3
  **kém hơn cả hai** khi đi riêng (F1 0,2121, MCC 0,1620).
- **`AUROC_trong` không cải thiện ở BẤT KỲ cấu hình nào** (cao nhất 0,6791 so với
  0,6834 của mốc) — vì nó có trọng số theo **số cặp** nên kháng nguyên dài chi phối,
  còn các hàm mất mát trên cho **mỗi kháng nguyên một phiếu**. Tôi đã từng viện
  `AUROC_trong` để biện minh cho H1; đó là **dùng sai đại lượng**.
- **Chưa dùng được trên thực tế.** prec@k trung vị 0,1181 nghĩa là kháng nguyên trung
  vị đúng khoảng **1 trên 8** dư lượng ở đỉnh, và **18/48 vẫn trượt sạch**. Tiến từ
  25/48 xuống 18/48 là thật nhưng không đổi bản chất.
- **Chi phí.** Bật mục tiêu vùng làm epoch chậm từ 1,5s lên 21–30s; hai hàm đó là vòng
  lặp Python trên từng thành phần của từng kháng nguyên, phải vector hoá trước khi mở
  rộng quy mô.
- **Ba hướng này CHỈ đo trên blind45.** Chưa chạy trên RoBep, nên **chưa biết** H3b có
  cải thiện 0,3508 hay không. Không suy ra được.

---

## 6. Giao thức đánh giá

| | RoBep | epitope3D |
|---|---|---|
| dữ liệu | 756 kháng nguyên; **718 dùng được** (§8) | train **260**, blind **45** (48 chuỗi), giao nhau 0 |
| chia fold | **5 fold theo CỤM**, 0 cụm bắc qua train/val/test | **10 fold theo cụm** trên 260 |
| bộ lọc bề mặt | `rsa ≥ 0,20` | `rsa ≥ 0,15` |
| tỉ lệ dương | 0,1348 ± 0,0115 | 0,0745 (train) |
| ngưỡng | chọn trên **val** theo MCC | **phân vị** khớp tỉ lệ dương trên val |
| độ phân tán | **mean ± std** qua fold (`ddof=1`) | như trên |
| so hai phương pháp | **phép kiểm theo cặp từng kháng nguyên** (Wilcoxon), kèm số ca hoà và tỉ lệ thắng trên phần không hoà | như trên |

### Một lỗi giao thức của tôi, đã sửa

Tổ hợp nhiều fold bằng cách **trung bình xác suất** làm **nén phân bố điểm**, nên
ngưỡng tuyệt đối không chuyển được từ val sang tập mù: ngưỡng 0,6810 dự đoán 6,67%
dương trên val nhưng chỉ 3,26% trên blind45. Cách tôi làm lúc đầu — trung bình các
ngưỡng tuyệt đối của từng fold — cho F1 0,1756 / MCC 0,1568, **tệ hơn cả mốc yếu hơn**,
dù xếp hạng tốt hơn.

Cách sửa: ghi lại **tỉ lệ dự đoán dương** ở ngưỡng tối ưu trên val, rồi đặt ngưỡng mù
ở **phân vị tương ứng**. Sau khi sửa: F1 0,2468 / MCC 0,1857.

**Lỗi này làm thấp đi F1/MCC ở mọi dòng tổ hợp của `report.md` §12.4, §15.3 và §16.1.**
AP/AUROC ở các mục đó vẫn đúng vì không phụ thuộc ngưỡng.

### Nhãn — đã kiểm, sạch

| | |
|---|---|
| RoBep, 756 kháng nguyên | đồng nhất BLOSUM62 trung vị **1,0000**, residue không căn được trung vị **0,0000** |
| epitope3D, 309 kháng nguyên | Jaccard **đúng 1,0000** trên 308/309, so với **cả** CSV gốc epitope3D **và** bản trong repo EpiGraph |

Tìm thấy hai lỗi trong chính nguồn: `1ezx_A` liệt kê một phân tử nước (`374_HOH`), và
`5jaa_C` liệt kê `87_MSE`. Cả hai **đã bị lọc trước khi đến nhãn**.

---

## 7. Đối chứng — bảy phép kiểm, tất cả đã chạy

Các đối chứng này chạy trên **nền hai nhánh cũ** (ESM-C + geom33/39), trước khi có
ESM-IF1. Kết luận của chúng về **cơ chế** vẫn đứng; con số thì thuộc giao thức cũ.

| đối chứng | câu hỏi | kết quả |
|---|---|---|
| **A. `seq_only` + BCE** | mốc nền đã tốt nhất chưa? | 0,2755 so với focal 0,2704 → **đã dùng mốc đúng** |
| **B. gộp mô hình đã PHÁ hình học** | phần tăng là hình học hay chỉ "có mô hình thứ hai"? | hình học thật **+0,0195, p = 1,4e-04**; đã phá **+0,0055, p = 0,52** → **là hình học** |
| **C. hoán vị `node_feat`** | tín hiệu ở đỉnh hay cạnh? | hoán vị vẫn giữ **71%** → ở **cạnh** |
| **D. làm trơn so với hình học** | hai thứ có trùng nhau? | chồng lấn chỉ **~19%** → **bổ sung nhau** |
| **E. quét dung lượng `g`** | mô hình to hơn có giúp? | 5 cấu hình 362K→2,72M, **không cái nào vượt** 362K |
| **F. cổng học theo kháng nguyên** | chọn nhánh theo KN có hơn trọng số cố định? | R² = **−0,22**; cổng thật ≈ cổng học trên nhãn **xáo trộn** → **không** |
| **G. bộ làm trơn HỌC ĐƯỢC** | học có hơn hằng số chọn trên val? | **+0,0001 ± 0,0016**; bản theo hình học cạnh +0,0086 nhưng **p = 0,187** → **không** |

Đối chứng **B** là quan trọng nhất: nó chặn phản biện "phần tăng chỉ là đa dạng
ensemble". Gộp một mô hình thứ hai **đã bị phá hình học** cho +0,0055 **không có ý
nghĩa** (p = 0,52), còn theo cặp thì trung bình **âm**.

### Phân rã: làm trơn và hình học bổ sung nhau

Đo trên nền `seq_only` **focal** và `geom33` focal (`runs/context_family/`) — bộ bốn
số duy nhất đo trên **cùng một** nền.

```
seq                     0,2704 ± 0,0137
+ CHỈ làm trơn          0,2955 ± 0,0220   +0,0251
+ CHỈ hình học (gộp)    0,3018 ± 0,0242   +0,0314
+ cả hai                0,3162 ± 0,0260   +0,0458
```

Nếu hai nguồn trùng lặp thì gộp cả hai chỉ cho ≈ +0,0314. Thực tế **+0,0458**, chồng
lấn ~**19%**.

### Hai giả thiết của tôi bị đo đạc BÁC BỎ

- *"AP/AUROC gộp bị phạt bởi lệch hiệu chuẩn giữa các kháng nguyên."* Chuẩn hoá điểm
  trong từng kháng nguyên **làm giảm cả hai** chỉ số. Đo hai lần (§12.2 và §17.1), cả
  hai lần đều bác bỏ.
- *"Tăng tổ hợp từ 5 lên 10 mô hình sẽ thêm được một chút."* 10 mô hình **không tốt
  hơn** 5 (§18.2).

---

## 8. Giới hạn — đọc trước khi dùng con số

**Làm trơn gần như không cải thiện F1.** Mọi cải thiện của nó nằm ở **xếp hạng**
(AP/AUROC/MCC), không ở quyết định sau ngưỡng. Nếu ứng dụng cần một **tập residue dứt
khoát**, phần đóng góp này gần như không thấy.

**AUPRC lệch AP chỉ 0,0003** ở mọi phương pháp. Chúng **không phải hai bằng chứng độc
lập** — báo cả hai sẽ làm người đọc tưởng có hai xác nhận.

**38/756 kháng nguyên RoBep không bao giờ được dùng.** `cluster_kfold` dựng pool từ
`data_splits.json` nên bỏ đúng 38 kháng nguyên. Đã phân tích cả 38: **20 cái** giống
> 0,9 với chuỗi được giữ (bản sao gần trùng, loại là đúng), nhưng **15 cái** giống
< 0,5 — **protein khác thật, dữ liệu thật bị mất**. Chưa sửa.

**Nhãn hợp qua các cấu trúc cùng cụm.** Tỉ lệ dương thật là **0,1334–0,1348**, không
phải 0,094 như một số comment trong config ghi. Comment đó **vẫn chưa sửa**.

**Trần trên của việc chọn theo kháng nguyên chỉ còn +0,010 ± 0,0136.** Oracle chọn
trọng số gộp tối ưu cho từng kháng nguyên (dùng nhãn test, gian lận có chủ đích) chỉ
hơn trọng số cố định **+0,0101**, std lớn hơn trung bình, một fold **âm**.

**Nhánh nối đặc trưng 3072 chiều kém hơn hợp nhất logit** trong tay tôi — ngược với
kết quả EpiGraph công bố. Tôi quy cho quá khớp với chỉ 260 kháng nguyên huấn luyện,
nhưng **chưa chứng minh được** đó là lý do.

**`geom53` so với `geom39`:** chênh +0,0022, **nhỏ hơn std của cả hai**, không phân
biệt được. Dùng `geom39`. Trong 5 kênh thêm của `geom53`, chỉ `backbone_dihedral`
(φ/ψ/ω) có cơ sở riêng lẻ (**+0,0241 ± 0,0092**, p = 3,9e-04); bốn kênh hoá học còn
lại đều **p > 0,45**, cho **đúng số 0** — vì điện tích hình thức và chỉ số
Kyte-Doolittle là **hàm xác định của loại residue**, mà `residue_onehot` đã mã hoá.
Cấu trúc bậc hai **tường minh** (DSSP 3 lớp) **kém hơn** φ/ψ/ω ở 5/5 fold và thêm vào
còn làm xấu có ý nghĩa (p = 0,028) — nên cơ chế của φ/ψ/ω **không phải** "mã hoá cấu
trúc bậc hai", và **vẫn chưa biết nó là gì**.

**Chưa thử, cần dữ liệu ngoài không có trên máy:** bảo tồn MSA, điện thế
Poisson–Boltzmann, độ linh động ensemble. Không công cụ nào có sẵn (`apbs`, `pdb2pqr`,
`msms`, `freesasa`, `hhblits`, `jackhmmer`); MSA còn cần CSDL UniRef 50–100 GB.

---

## 9. Tái lập

```bash
pytest tests -q                 # 112 bài, vài giây, không cần dữ liệu
python scripts/smoke_test.py    # 3 ô trên dữ liệu tổng hợp, ~30s
```

Dữ liệu RoBep trỏ bằng symlink (`data/robep`, `data/pdb`). Embedding:

| | |
|---|---|
| `data/embeddings/` | ESM-C 6B, `(L, 2560) float32` — chuyển từ `.h5` sang `.npy` |
| `data/embeddings_esmif/` | ESM-IF1, `(L, 512) float32` |
| `data/e3d/`, `data/e3d_pdb/` | chỉ mục và cấu trúc epitope3D (260 train + 49 blind) |
| `data/blind45/`, `data/blind45_pdb/` | chỉ mục blind45 |

Hai chỗ phải tự vá khi dựng lại:
- `fair-esm` ghim `biotite==0.40.0`; cài nó sẽ **hạ cấp numpy xuống 2.0.0** và phá
  extension biên dịch của biotite. Giữ `numpy==2.5.5` + `biotite==2.0.0` và vá một hàm
  bị đổi tên (`filter_backbone` → `filter_peptide_backbone`) thay vì hạ cấp.
- `get_encoder_output` của fair-esm gọi `batch_converter` **không truyền `device`**,
  nên tensor nằm ở CPU còn mô hình ở GPU. Phải viết lại hàm đó.
- Không có wheel `torch_scatter` cho torch 2.15+cu132 — dùng bản cài lại bằng torch
  thuần, đã kiểm đối chiếu với vòng lặp vét cạn.

Kết quả đã lưu: `runs/best_pipeline/`, `runs/controls/`, `runs/channel_test/`,
`runs/dssp_test/`, `runs/depth_sweep/`, `runs/gate/`, `runs/smoother/`,
`runs/baselines_sklearn/`, `runs/region_stage1/`, `runs/region_stage2/`,
`runs/h2_select/`, `runs/h3_region/`.

Mã nguồn thêm vào trong giai đoạn này: `epicover/data/geodesic.py`,
`epicover/models/smoother.py`, `epicover/models/region_head.py`,
`epicover/channels/dssp.py`, `epicover/eval/region_metrics.py`, `epicover/regions/`,
`scripts/baselines_sklearn.py`, cùng `tests/test_geodesic.py`,
`tests/test_smoother.py`, `tests/test_region_metrics.py`, `tests/test_rank_loss.py`,
`tests/test_precision_at_k.py`.

---

## 10. Việc còn treo

- **Chạy thật EpiGraph** với checkpoint của họ — chặn ở `mkdssp` (cần sudo).
- **Chạy ba hướng H1/H2/H3 trên RoBep** — hiện chỉ có số trên blind45.
- **Vector hoá** `region_contrastive` và `center_bce` (epoch chậm 14–20 lần).
- **Sửa 38 kháng nguyên bị bỏ** (`fold_list` dựng pool từ `data_splits` thay vì
  `index.names()`).
- **Sửa comment sai tỉ lệ dương** trong `configs/geom_only.yaml` (0,094 → 0,1334) và
  `configs/base.yaml:57`.
- **`run_decomposition` chưa tôn trọng `model.f_seq_checkpoint`.**
- **Chưa định lượng rủi ro NaN lan truyền của `pydssp`.**
