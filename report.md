# Báo cáo Day 17: MLP, CNN và cải tiến

Mọi số đo lấy từ `results.csv` (55.000 ảnh train, 2 epoch, CPU, torch 2.11). Accuracy ghi theo tỉ lệ 0–1; "±" là độ lệch chuẩn qua seed 0, 1, 2.

## 1. MLP và CNN: số tham số và `val_acc`

| Model | Config | params | val_acc (3 seed) | test_acc (3 seed) |
|---|---|---:|---:|---:|
| raw_mlp | default | 50,890 | 0.9525 ± 0.0038 | 0.9583 ± 0.0034 |
| cnn | w8-flatten | 9,098 | 0.9811 ± 0.0013 | 0.9847 ± 0.0007 |

CNN dùng ít tham số hơn MLP khoảng 5.6 lần nhưng có `val_acc` cao hơn 2.86 điểm phần trăm. MLP cần một trọng số riêng cho mỗi cặp (pixel, nơ-ron ẩn), tức 784 × 64 tham số chỉ ở lớp đầu. Conv 3×3 thì dùng **chung một kernel** cho mọi vị trí: `unfold` cắt ảnh thành L cột (mỗi cột là một ô 3×3), rồi cùng ma trận `w` nhân với mọi cột. Nhờ vậy lớp conv đầu chỉ có 8 × 9 + 8 = 80 tham số. Weight sharing còn đưa vào giả định "một nét bút có ý nghĩa như nhau dù nằm ở đâu", nên model học được bộ dò nét cục bộ với ít dữ liệu và ít tham số hơn.

## 2. Shuffle test (xáo pixel theo một hoán vị cố định, seed 0)

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch |
|---|---:|---:|---:|
| raw_mlp | 0.9488 | 0.9528 | +0.0040 |
| cnn w8-flatten | 0.9820 | 0.9460 | −0.0360 |

MLP gần như không đổi (+0.40 điểm, nằm trong mức dao động giữa các seed, độ lệch chuẩn 0.38). Lý do là MLP duỗi ảnh thành vector 784 chiều, và một hoán vị cố định chỉ đổi thứ tự hàng của `W1`, nên MLP học lại được y hệt. CNN mất 3.6 điểm vì kernel 3×3 dựa vào **vị trí tương đối giữa các pixel kề nhau**. Sau khi xáo, 9 pixel trong một ô 3×3 không còn là hàng xóm thật, nên bộ dò nét cục bộ mất ý nghĩa. CNN vẫn đạt 0.946 chủ yếu nhờ lớp `Linear` cuối, vốn xem toàn bộ bản đồ đặc trưng như một MLP. Kết luận: ưu thế của CNN đến từ cấu trúc không gian của ảnh, không đến từ số tham số.

## 3. Các thay đổi ở seed 0 (so với CNN gốc cùng seed)

Ngưỡng: `val_acc` của CNN gốc seed 0 là 0.9820, nên chỉ giữ cấu hình có `val_acc ≥ 0.9770`.

| Model / config | Thay đổi | params | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng |
|---|---|---:|---:|---:|---:|---:|:-:|
| cnn w8-flatten | gốc | 9,098 | 0.9820 | 0.6140 | 0.475 | 25.9 | – |
| **cnn w8-flatten-aug2** | random shift ±2 px | 9,098 | 0.9784 | **0.9148** | 0.387 | 26.8 | ✓ |
| cnn w8-flatten-bn | BatchNorm | 9,146 | 0.9814 | 0.6370 | 0.460 | 28.0 | ✓ |
| cnn w16-flatten | gấp đôi kênh | 20,490 | 0.9866 | 0.6844 | 0.431 | 45.7 | ✓ |
| cnn w8-gap | head GAP | 1,418 | 0.6632 | 0.6484 | 0.469 | 25.9 | ✗ |
| cnn_attn default | conv stem + self-attention | 15,306 | 0.9774 | 0.8862 | 0.755 | 29.3 | ✓ |
| lstm default | đọc 28 hàng tuần tự | 24,714 | 0.9672 | 0.4870 | 0.343 | 8.4 | ✗ |
| vit default | 49 patch 4×4, 2 block | 19,594 | 0.9334 | 0.5292 | 0.864 | 24.2 | ✗ |

Nhận xét về sự đánh đổi:

- **CNN gốc so với LSTM:** LSTM có gần 2.7 lần số tham số, train nhanh hơn 3 lần (8.4 s so với 25.9 s, vì chỉ có 28 bước tuần tự cộng phép nhân ma trận dày, trong khi conv tự viết bằng `unfold` thì nặng bộ nhớ). Nhưng LSTM kém hơn cả về `val_acc` (−1.48 điểm) lẫn khả năng chịu dịch (0.487). Dịch phải 4 px làm thay đổi nội dung của *mọi* hàng đầu vào, và LSTM không có cơ chế dùng chung trọng số theo chiều ngang.
- **ViT** với 2 epoch và không có inductive bias cục bộ thì thiếu dữ liệu: `val_acc` chỉ đạt 0.933, độ trễ cao nhất (p95 0.864 ms).
- **cnn_attn** chịu dịch tốt (0.886) mà không cần augmentation: self-attention trộn thông tin trên toàn lưới 7×7, nên ít phụ thuộc vào vị trí tuyệt đối hơn head `flatten`. Đổi lại, model có 1.7 lần số tham số và độ trễ p95 gấp khoảng 1.6 lần.
- **GAP** bỏ hẳn vị trí, nên ít nhạy với phép dịch (val 0.663, val_shift4 0.648). Nhưng với chỉ 16 kênh và 1,418 tham số, model thiếu sức chứa, thua xa ngưỡng.
- **w16** có `val_acc` cao nhất (0.9866) nhưng chỉ cải thiện `val_shift4` lên 0.684, đồng thời gấp 2.25 lần số tham số và gần gấp đôi thời gian train. **BN** gần như không đổi gì.

## 4. Cấu hình chọn: `cnn` với config `w8-flatten-aug2`

**Lý do chọn:** trong năm cấu hình đạt ngưỡng `val_acc ≥ 0.9770` (aug2, bn, w16, cnn_attn và chính CNN gốc), aug2 có `val_shift4` cao nhất (0.9148, so với 0.8862 của cnn_attn). Lựa chọn chỉ dựa trên tập val; số đo test dưới đây chỉ dùng để báo cáo.

| Số đo (seed 0, 1, 2) | CNN gốc w8-flatten | CNN w8-flatten-aug2 |
|---|---:|---:|
| val_acc | 0.9811 ± 0.0013 | 0.9789 ± 0.0006 |
| val_shift4 | 0.6047 ± 0.0124 | 0.9045 ± 0.0113 |
| test_acc | 0.9847 ± 0.0007 | 0.9843 ± 0.0016 |
| shift2_acc (test) | 0.9527 ± 0.0070 | 0.9774 ± 0.0010 |
| shift4_acc (test) | 0.6290 ± 0.0106 | 0.9142 ± 0.0088 |
| params | 9,098 | 9,098 |
| p95_ms (trung bình) | 0.415 | 0.391 |
| train_s (trung bình) | 27.4 | 26.8 |

So cùng seed, aug2 tăng `shift4_acc` trên test thêm khoảng 28.5 điểm (từ 0.629 lên 0.914), lớn hơn độ lệch chuẩn giữa các seed khoảng 30 lần. Cái giá là `val_acc` giảm 0.22 điểm. Trên test, mức chênh `test_acc` (−0.04 điểm) còn nhỏ hơn độ lệch chuẩn, nên chưa thể nói aug2 kém hơn trên ảnh căn giữa. Augmentation không thêm tham số, không tăng độ trễ dự đoán và không làm chậm train đáng kể. Model chỉ được dạy rằng chữ số có thể lệch vài pixel, và head `flatten` học được điều đó.

**Rủi ro khi dùng thực tế:** model chỉ được thấy độ dịch ±2 px lúc train mà vẫn chịu được dịch 4 px. Tuy nhiên, các biến đổi chưa thấy bao giờ như dịch lớn hơn (6–8 px), xoay, phóng to/thu nhỏ, nét dày mỏng khác, hoặc ảnh nền trắng chữ đen (ngược với MNIST) có thể làm accuracy sụt mạnh như CNN gốc từng sụt với shift4 (0.98 xuống 0.63). Ngoài ra, model không có cơ chế báo "không chắc chắn", nên với ảnh không phải chữ số nó vẫn trả về một nhãn với độ tự tin cao. Khi triển khai cần kiểm thử trên dữ liệu thật (hoặc thêm augmentation xoay/scale) và đặt ngưỡng xác suất để chuyển sang người kiểm tra.

## Bonus: Diffusion (TinyUNet 349,633 tham số, 3 epoch, GPU RTX 3050, DDIM η = 1)

| Số lần gọi mạng | Giây cho 64 ảnh | ms mỗi lần gọi |
|---:|---:|---:|
| 200 | 1.79 | 9.0 |
| 20 | 0.17 | 8.7 |
| 5 | 0.05 | 9.1 |

Thời gian mỗi lần gọi gần như không đổi (khoảng 9 ms), nên thời gian sinh ảnh tỉ lệ thuận với số lần gọi: 200 bước chậm hơn 5 bước khoảng 36 lần. Ở 200 bước (`samples_200.png`), nét chữ rõ và mảnh, phần lớn đọc được là chữ số. Ở 20 bước, chất lượng vẫn khá. Ở 5 bước (`samples_5.png`), nét bị nhòe, có nhiễu lốm đốm và nhiều mẫu méo, vì mỗi bước nhảy DDIM phải bỏ qua khoảng 40 bước nhiễu nên dự đoán x₀ thô. Đây là đánh đổi giữa chất lượng và độ trễ: chọn số bước theo ngân sách thời gian.
