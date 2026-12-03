# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình cố định: 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test; `car`: 66, `truck`: 4, `pedestrian`: 8 (tổng 78 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `tools/al.py init --seed 42` để lấy 20 ảnh thuộc `pool` trải đều qua các đoạn ghi (`recording`), đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây nhằm tránh trùng lặp cảnh và giúp model vòng đầu học được nhiều bối cảnh khác nhau.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ [docs/GUIDELINE.md](docs/GUIDELINE.md); các trường hợp xe ở quá xa sát ngưỡng 16 px hoặc bị che khuất phần lớn chỉ còn mảng nhỏ không rõ hình dạng xe thì bỏ qua để giữ độ nhất quán giữa bộ test và tập train.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.762 | 0.694 | 0.872 | 0.773 | 0.872 | 0.667 | 0.746 |
| round0 | 20 | 0.575 | 0.790 | 0.821 | 0.805 | 0.899 | 0.125 | 0.700 |
| round1 | 35 | 0.639 | 0.742 | 0.846 | 0.790 | 0.887 | 0.250 | 0.781 |
| round2 | 50 | 0.601 | 0.742 | 0.846 | 0.790 | 0.855 | 0.092 | 0.856 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 0 / 0 / 4 / 0 | `d19_143.jpg` (uncertainty 0.9065), `d19_216.jpg` (0.8959): có nhiều xe ở xa hoặc bị che một phần nên độ tin cậy box rơi gần 0,5. |
| round2 | 15 / 15 | 36 / 1 / 1 / 2 / 5 | `d19_085.jpg` (uncertainty 0.8145, 11 box gợi ý), `d19_286.jpg` (0.7389): cảnh đông vật thể, có box trùng hoặc nhiễu cần xóa/sửa lớp. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Baseline COCO đạt `mAP50 = 0.762` (`car`: 0.872, `truck`: 0.667, `pedestrian`: 0.746). Sau khi train trên tập nhỏ tự gán (20 → 50 ảnh), Precision tăng từ 0.694 lên 0.742–0.790 và F1 tăng từ 0.773 lên 0.790–0.805, nhưng `mAP50` chung giảm xuống 0.575–0.639 do `AP50 truck` tụt mạnh (từ 0.667 xuống 0.092 ở `round2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `pedestrian` tăng đều qua các vòng từ `0.700` (`round0`) → `0.781` (`round1`) → `0.856` (`round2`, vượt baseline `0.746`).
  - **Kém nhất:** `truck` giảm xuống `0.092` ở `round2` (`tp=1, fp=2, fn=3` trên 4 ground-truth). Nguyên nhân chính là dữ liệu `truck` trong tập train rất ít (3 box ở `round0`, 5 ở `round1`, 3 ở `round2`) và hình dáng dễ nhầm với `car` (SUV/pickup/van) khi chỉ fine-tune đầu phát hiện (`freeze=23`).
- **Lỗi theo ID ảnh (`round2`):**
  - **Bỏ sót (FN):** `d19_035.jpg` có 1 box `car` nhỏ ở xa (cao đúng 16 px) nhưng model không phát hiện ở ngưỡng ≥ 0,25. Ngoài ra ở `d19_220.jpg`, xe `truck` bị dự đoán nhầm thành `car` (conf 0,9026) nên lớp `truck` bị tính FN.
  - **Nhận nhầm (FP):** `d19_267.jpg` không có vật đạt tiêu chí (0 box test) nhưng model vẫn dự đoán nhầm 1 box `truck` (conf 0,5710).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 trải đều ngẫu nhiên theo các đoạn ghi nên nhiều khung cảnh thoáng và ít vật thể chồng lấp. Ảnh model chọn ở `round1`–`round2` tập trung vào các khung hình đông xe hơn (nhiều box có độ tin cậy gần 0,5, xe ở xa hoặc dễ nhầm lớp), giúp lộ rõ lỗi box thừa/sai lớp để sửa nhãn hiệu quả hơn.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng mẫu test nhỏ, đặc biệt `truck` chỉ có 4 box và `pedestrian` có 8 box; chỉ cần dự đoán lệch 1–2 box `truck` là `AP50 truck` và `mAP50` biến động rất mạnh (như giữa `round1` 0.250 và `round2` 0.092). Ngoài ra 3 đoạn ghi chưa đại diện hết điều kiện ánh sáng, thời tiết hay góc máy khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng sau `round2` (đủ 2 vòng active learning theo yêu cầu chính). Nếu có thêm 2 giờ, tôi sẽ thực hiện tiếp `round3`, chủ động bổ sung thêm ảnh có `truck` từ `pool` để cân bằng lớp, và rà lại sự nhất quán của lớp `truck`/`car` trong toàn bộ `labels/round0.xml`–`round2.xml` trước khi train lại.
