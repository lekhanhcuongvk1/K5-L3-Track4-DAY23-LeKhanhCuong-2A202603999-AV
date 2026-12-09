# Day 23 · Báo cáo · nhánh AV

- Họ tên: Lê Khánh Cường
- MSSV: 2A202603999
- Lớp: K5 L3 · Track 4
- Nhánh chính: AV
- Ngày thực hiện: 09/12/2026
- Sử dụng AI: hỗ trợ triển khai các hàm TODO và ORU, chạy kiểm thử, tổ chức thí nghiệm, phân tích kết quả và soạn báo cáo. Số liệu do runner sinh; không sửa test, runner, tracker, mô phỏng, metric hoặc verifier.

## 1. TODO và thiết lập tái lập

Kết quả `python -m pytest -q -p no:cacheprovider tests`, chạy trong `src/av/`:

```text
24 passed in 0.58s
```

Đã hoàn thiện 7 TODO và bonus `oru_reupdate`. Kalman predict dùng mô hình CV với đầy đủ hiệp phương sai và nhiễu gia tốc theo từng trục. Kalman update dùng dạng Joseph và giải hệ tuyến tính thay vì tính nghịch đảo trực tiếp. Cost Mahalanobis dùng P của từng track và R của từng detection; gate loại cặp không hợp lệ. Hai cách gán trả chỉ số tăng dần; ByteTrack giữ ưu tiên tầng điểm cao và ánh xạ về chỉ số gốc. Vòng đời phân biệt track tentative và confirmed; NIS xử lý cả dữ liệu rỗng.

TODO khó nhất là TODO 4: Hungarian phải gate trước khi giải. Nếu chỉ lọc sau khi giải ma trận `[[0.49, 0.51], [0, 0.49]]` với ngưỡng 0.5, nghiệm tối ưu chưa gate chọn hai ô chéo phụ, rồi mất một cặp khi lọc; gate trước giữ được hai cặp hợp lệ trên đường chéo chính. Không phát sinh lỗi test sau lần triển khai đầu; ví dụ này là trường hợp cần đề phòng, không phải lỗi đã quan sát trong bài làm. Trước triển khai, bộ khung có 22 test thất bại vì `NotImplementedError` và 2 test bonus được bỏ qua.

Môi trường: Windows AMD64, Python 3.11.4, NumPy 2.1.3, SciPy 1.13.1, pytest 8.4.2. Mô phỏng 40 giây, 10 Hz; trạng thái `[px, py, vx, vy]` trong hệ world, phép đo `[px, py]`.

| Split | Seed cá nhân |
|---|---|
| tuning | 568132, 384454, 890538, 295918 |
| eval | 894448, 609666, 215542, 306993 |

Các bảng metric dưới đây là trung bình số học trên 4 seed của split và mật độ ghi kèm. IDSW, FP, FN là số đếm trung bình mỗi seed, có thể là số thập phân. HOTA, IDF1, MOTA dùng thang 0–1. Bảng diagnose riêng là **tổng** 4 seed. Số lấy từ `src/av/results.json` và các CSV do CLI sinh, giữ bốn chữ số thập phân cho metric khi cần so sánh. A → B → C kế thừa cấu hình được chọn ở bước trước bằng HOTA tuning normal; eval chỉ dùng báo cáo. Các dự đoán được giữ nguyên từ lần ghi đầu trong `results.json`, thứ tự có trong `results/runs.csv`.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu:**

> Trên normal, tôi dự đoán tăng sigma_a từ 1 lên 4 hoặc 8 và r_scale lên 2 sẽ tăng HOTA so với mặc định vì mô hình CV chưa mô tả hết xe máy lượn và nhiễu khi che khuất. NIS trung bình sẽ giảm khi Q hoặc R tăng; ô HOTA cao nhất không nhất thiết có NIS gần 2 nhất.

Lưới gồm 12 cấu hình: `sigma_a ∈ {1, 2, 4, 8}` và `r_scale ∈ {1, 2, 3}`. `sigma_a` là độ lệch chuẩn gia tốc, đơn vị m/s². `R_j = (r_scale × (0.10 + 0.004 × range_j))² I`; vì vậy `r_scale=2` nhân phương sai đo với 4, không phải 2.

| Cấu hình | sigma_a | r_scale | HOTA tuning normal | HOTA eval normal | NIS_mean eval normal |
|---|---:|---:|---:|---:|---:|
| mặc định | 1 | 1 | 0.4600 | 0.4322 | 2.7243 |
| chọn trên tuning | 8 | 2 | 0.5999 | 0.5753 | 0.8395 |

Nguồn: `A.tuning_means`, `A.eval_means`, `A.chosen` và `results/A.csv`.

HOTA tăng 0.1399 trên tuning normal và 0.1431 trên eval normal. IDSW eval normal giảm từ 50.50 xuống 12.25. Đổi lại RMSE vị trí eval tăng từ 0.2427 m lên 0.2732 m: giữ liên kết tốt hơn không đồng nghĩa vị trí mỗi lần ghép chính xác hơn. Runner chọn HOTA, không chọn RMSE hoặc NIS.

NIS của cấu hình mặc định cao hơn 2 một lượng 0.7243, thuộc `overconfident` theo ngưỡng của TODO 7. Cấu hình chọn có NIS 0.8395, thấp hơn 2 một lượng 1.1605, thuộc `underconfident` vì nhỏ hơn 1.6. Q và R lớn giúp dung nạp thay đổi vận tốc và phép đo nhiễu, đồng thời tạo vùng bất định rộng hơn. Không thể xem NIS thấp là bằng chứng bộ lọc được hiệu chỉnh xác suất tốt.

NIS chỉ đo trên các lần update đã qua gate và được ghép: gate cắt mất phần đuôi lớn, còn việc tối ưu ghép có thể thiên về residual nhỏ; ghép nhầm lại có thể đẩy residual lên. Các phép đo khi bị che và chuyển động lượn cũng không đáp ứng đầy đủ giả định tuyến tính, Gaussian. Vì vậy NIS là chỉ báo chẩn đoán có điều kiện, không phải phép kiểm định trên mọi phép đo độc lập.

Hai ô có cùng tỉ lệ `sigma_a/r_scale = 1` trên **tuning normal**:

| sigma_a | r_scale | HOTA | NIS_mean |
|---:|---:|---:|---:|
| 1 | 1 | 0.4600 | 2.6945 |
| 2 | 2 | 0.5964 | 1.0978 |

Cùng tỉ lệ vẫn cho HOTA tăng 0.1364 và NIS giảm 1.5967. Q và R cùng tăng theo bình phương hệ số, nhưng covariance khởi tạo vận tốc vẫn là `100 I`, nên quá trình quá độ không bất biến theo phép đổi thang. Ngay cả khi gain gần nhau ở chế độ ổn định, Mahalanobis chuẩn hóa residual bằng S: thang tuyệt đối của S ảnh hưởng trực tiếp đến việc qua gate. Tập cặp ghép, lần mở/xóa track và tập mẫu dùng tính NIS thay đổi theo đó.

Dự đoán đúng về hướng cải thiện khi tăng nhiễu và về việc HOTA không chọn theo độ gần 2 của NIS. Tuning chọn đúng một trong các mức đã dự đoán, `sigma_a=8`, `r_scale=2`; đây là lựa chọn trên lưới hữu hạn của cá nhân, không phải tham số tối ưu phổ quát.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu:**

> Với Q và R chọn ở A, tôi dự đoán ByteTrack tăng HOTA và IDF1 rõ hơn bước greedy sang Hungarian trên eval normal vì tận dụng phép đo điểm thấp khi bị che. Hungarian chỉ giúp khi nhiều cặp cùng qua gate; dense có thể tăng lợi ích này. Euclid vẫn có thể cạnh tranh Mahalanobis khi R đã tăng.

Giữ `sigma_a=8`, `r_scale=2`. Mỗi dòng bên dưới là **eval, trung bình 4 seed**; các cột mật độ được ghi riêng.

| Bậc | HOTA normal | IDF1 normal | IDSW normal | HOTA dense | IDF1 dense | IDSW dense |
|---|---:|---:|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5402 | 0.6358 | 10.00 | 0.5354 | 0.6228 | 13.75 |
| Mahalanobis · greedy · 1 tầng | 0.5551 | 0.6453 | 12.75 | 0.5523 | 0.6495 | 16.50 |
| Mahalanobis · Hungarian · 1 tầng | 0.5525 | 0.6453 | 12.25 | 0.5565 | 0.6544 | 10.00 |
| + ByteTrack 2 tầng | 0.5753 | 0.6879 | 12.25 | 0.5823 | 0.6755 | 17.25 |
| Euclid 2 m · Hungarian · 2 tầng | 0.5756 | 0.6679 | 9.00 | 0.5554 | 0.6443 | 13.00 |

Nguồn: `B.eval_means` và `results/B.csv`. Bậc Euclid hai tầng là nhánh đối chứng, không phải một thành phần mới cộng tiếp sau ByteTrack Mahalanobis. Runner chọn bậc `+ ByteTrack 2 tầng` bằng HOTA **tuning normal 0.5999**.

Trong chuỗi bốn bậc đầu, ByteTrack tăng HOTA nhiều nhất: **+0.0228 normal**, **+0.0258 dense** so với Mahalanobis Hungarian một tầng. IDF1 tương ứng tăng 0.0426 và 0.0211. Phép đo điểm thấp còn mang thông tin vị trí khi xe bị che; tầng hai dùng chúng để cập nhật track hiện hữu, không mở track mới. Tuy vậy IDSW dense tăng từ 10.00 lên 17.25: dùng thêm phép đo yếu làm tăng độ bao phủ và tính liên tục toàn chuỗi, nhưng cũng có thể sinh ghép nhầm. Không nên đánh giá ByteTrack chỉ bằng IDSW.

Hungarian so với greedy, cùng Mahalanobis một tầng, cho chênh HOTA **−0.0026 normal**, **+0.0042 dense**. IDSW giảm 0.50 và 6.50; IDF1 normal giữ 0.6453. Hungarian tối ưu tổng cost từng khung, không tối ưu trực tiếp HOTA hoặc danh tính dài hạn, nên có thể giảm HOTA dù giảm IDSW.

Để kiểm tra cơ chế “ít ứng viên sau gate”, thống kê bổ sung trên C-chosen, **tuning**, chỉ đếm hàng track confirmed khi có detection điểm cao: 93.94% hàng ở normal và 92.91% hàng ở dense có không quá một ứng viên hợp lệ. Trong các hàng có ít nhất một ứng viên, tỉ lệ chỉ có một là 90.73% và 88.90%. Đây là đo bổ sung trên cấu hình C, không phải thống kê trực tiếp từng bậc B; kết quả hỗ trợ nhận định gate đã làm đa số hàng thưa, khiến hai thuật toán thường đồng ý. Dense có nhiều hàng mơ hồ hơn nên có nhiều cơ hội để tối ưu gán toàn cục tạo khác biệt. Nguồn và cách tính: `analysis_tuning.json`, `analyse_av.py`.

Dense không đổi kết luận ByteTrack là bước tăng HOTA nhiều nhất trong chuỗi chính, nhưng đổi so sánh hai cost: Euclid Hungarian hai tầng nhỉnh hơn Mahalanobis hai tầng 0.0003 ở normal, trong khi thấp hơn 0.0269 ở dense. Không dùng sự nhỉnh hơn trên eval normal để thay cấu hình runner đã chọn trên tuning. Dự đoán về ByteTrack và vai trò mật độ được hỗ trợ; nhận định Euclid cạnh tranh chỉ đúng có điều kiện.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu:**

> Trên normal với ByteTrack và nhiễu đã chọn, tôi dự đoán max_age 40 giúp giảm IDSW và tăng HOTA hơn 10 vì giữ ID qua che khuất ngắn; n_init 1 tăng recall nhưng dễ tăng FP, còn 5 loại track ma nhưng xác nhận chậm. Tôi dự đoán n_init 3 là mức cân bằng, không cho rằng giữ track 4 giây luôn có lợi.

Lưới C trên **tuning normal, trung bình 4 seed**:

| n_init | max_age (bước) | HOTA | FP | IDSW | FN |
|---:|---:|---:|---:|---:|---:|
| 3 | 10 | 0.5999 | 1.25 | 4.25 | 1188.25 |
| 1 | 3 | 0.5658 | 24.25 | 14.25 | 1183.00 |
| **1** | **10** | **0.6150** | **25.75** | **6.25** | **1088.25** |
| 1 | 40 | 0.5543 | 57.50 | 82.25 | 1034.00 |
| 3 | 3 | 0.5457 | 0.75 | 9.50 | 1312.00 |
| 3 | 40 | 0.5780 | 20.25 | 41.00 | 1124.00 |
| 5 | 3 | 0.5311 | 0.00 | 7.50 | 1485.25 |
| 5 | 10 | 0.5736 | 1.00 | 4.50 | 1356.50 |
| 5 | 40 | 0.5704 | 11.50 | 28.00 | 1216.75 |

Đối chiếu **eval normal, trung bình 4 seed**:

| Cấu hình | HOTA | FP | IDSW | MOTA | IDF1 |
|---|---:|---:|---:|---:|---:|
| mặc định C: n_init 3, max_age 10 | 0.5753 | 10.75 | 12.25 | 0.6114 | 0.6879 |
| C-chosen: n_init 1, max_age 10 | 0.5911 | 29.25 | 21.00 | 0.6401 | 0.6922 |

Nguồn: `C.tuning_means`, `C.eval_means` và `results/C.csv`.

Chọn `n_init=1`, `max_age=10`: HOTA eval tăng 0.0158, nhưng FP tăng 18.50 và IDSW tăng 8.75. Xác nhận ngay giúp xuất các track thật có đoạn quan sát ngắn, giảm FN, đồng thời xuất cả nhiễu và tạo nhiều danh tính ngắn. `n_init=5` loại được nhiều FP nhưng bỏ lỡ thêm các khung thật; ví dụ max_age 10 trên tuning có FN 1356.50, cao hơn 1088.25 của n_init 1.

Dự đoán max_age 40 tốt hơn 10 **sai**. Với n_init 3 trên tuning normal, HOTA giảm từ 0.5999 xuống 0.5780 và IDSW tăng từ 4.25 lên 41.00. Track cũ dự đoán lâu có covariance lớn, gate có thể chấp nhận detection của vật khác; xe máy lượn và các vật gần nhau khiến việc nối sai nguy hiểm hơn việc xóa sớm. `max_age=40` là 4 giây, không đồng nghĩa giải quyết được cảnh xe buýt dừng 7 giây: thời gian dừng xe không bằng thời gian mất phép đo của từng vật. Giữ track cũng không có nghĩa xuất dự đoán liên tục vì `output_coast=0`.

## 5. Lỗi còn lại · diagnose và bằng chứng theo thời gian

`diagnose` được chạy ngay sau C, trước các lần thử D; do đó hai CSV diagnose nộp kèm mô tả **C-chosen, tuning normal**. Các thống kê dưới đây không phải diagnose của ORU. Bảng là **tổng 4 seed**, không phải trung bình:

| id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 12 | 8 | 11 | 26 | 5 | 6 | 6 |

Nguồn: `results/diagnose_tuning.csv` và `results/diagnose_tuning_events.csv`. Ba nhóm khoảng mất dấu cộng lại bằng 31; hai nhóm loại vật cũng cộng lại bằng 31. `pair_bikes` và `after_occlusion` là cờ ngữ cảnh có thể trùng, không phải nhóm loại trừ nhau. `swap_0gap` trong code gồm gap không quá 1 bước. Diagnose có quy tắc đếm sự kiện riêng nên không đồng nhất với IDSW của bộ metric.

Nhóm nhiều nhất là đổi ID gần tức thời: 12/31, khoảng 38.71%; nhóm gap trên 10 bước sát phía sau với 11/31, khoảng 35.48%. Có 26/31 sự kiện thuộc xe máy. Hai cờ ngữ cảnh bằng nhau, mỗi cờ 6 lần; dữ liệu này không cho phép kết luận phần lớn lỗi đều do sau che khuất hoặc đều do cặp xe máy đặc biệt.

Một chuỗi cụ thể ở **seed 568132, tuning normal**:

| t (giây) | actor | loại | ID cũ → ID mới | gap_steps | after_occlusion |
|---:|---:|---|---|---:|---|
| 35.0 | 14 | bike | 15 → 8 | 2 | False |
| 35.5 | 14 | bike | 8 → 15 | 3 | False |
| 35.6 | 14 | bike | 15 → 8 | 1 | False |
| 35.8 | 7 | car | 8 → 15 | 15 | True |

![Các vị trí thật, detection LiDAR và ID tracker tại bốn thời điểm](img/id-switch-568132.png)

Hình được dựng từ đầu ra tracker và ground truth của C-chosen, không phải ảnh chụp giao diện. Các dấu chéo là vị trí thật, vòng tròn cam là track được xuất, chấm xám là detection LiDAR. Tại 35.0 s, ID 8 nằm gần xe máy 14; 35.5 s là ID 15; 35.6 s lại là ID 8. Tại 35.8 s, ID 15 nằm gần ô tô 7, trong khi xe máy 14 không có một trong hai ID này được xuất gần vị trí thật. Đây là bằng chứng việc tái dùng một track cho các vật khác nhau, không đơn thuần là sinh ID mới cho cùng vật. Hình và CSV không chứng minh duy nhất một nguyên nhân nội tại; vị trí nhiễu, bỏ sót và gate rộng là các cơ chế phù hợp với quan sát.

Tệp trình xem chính thức đã được sinh bằng `python run_lab.py view --mssv 2A202603999 --index 0`, tại `src/av/results/view_tuning0_normal.html`, cấu hình C. Có thể đối chiếu chuỗi trên ở khoảng 35.0–35.8 s. Việc kiểm tra tương tác trình xem chưa hoàn tất trong phiên thực hiện do giao diện máy đang được thao tác trực tiếp; báo cáo chỉ khẳng định những gì đã đối chiếu từ CSV và hình dữ liệu, không coi tệp HTML đã sinh là bằng chứng đã quan sát đầy đủ giao diện. HTML được bỏ qua bởi Git đúng quy định.

Thông tin cần thêm để giảm lỗi: loại vật và kích thước để hạn chế chuyển ID giữa xe máy và ô tô; dấu hiệu ngoại hình/đặc trưng LiDAR ổn định; hướng chuyển động hoặc mô hình cơ động riêng cho xe máy; lịch sử nhiều khung và bằng chứng che khuất để phân biệt quay lại thật với vật khác đi vào gate. Tracker hiện tại chỉ dùng tâm 2D, điểm tin cậy và CV, nên không thể khôi phục danh tính chắc chắn trong mọi tình huống mơ hồ. Ground truth chỉ dùng phân tích/chấm điểm, không đưa vào thuật toán tracking.

## 6. Thí nghiệm D · một thay đổi ORU

**Giả thuyết ban đầu:**

> Sau C, diagnose trên tuning normal có 12 lần đổi ID tức thời, 8 lần mất dấu 2-10 bước và 11 lần trên 10 bước. Tôi dự đoán chỉ bật oru=true sẽ tăng nhẹ HOTA và IDF1 so với C-chosen trên tuning normal và dense, vì các phép đo ảo sửa vận tốc sau khoảng thiếu phép đo. Lợi ích có thể nhỏ hoặc âm khi gap ngắn, xe đổi hướng hoặc hai vật gần nhau bị ghép nhầm.

Chỉ có **một lần thử tuning**, nhãn `oru`, một thay đổi chính `oru: false → true`. Tệp `src/av/configs/D-oru.json`:

```json
{
  "oru": true
}
```

Mọi tham số còn lại kế thừa C-chosen: sigma_a 8, r_scale 2, n_init 1, max_age 10; Mahalanobis, Hungarian, ByteTrack bật, gate 9.21, high 0.5, low 0.1, new_thresh 0.6, output_coast 0 theo mặc định.

| Cấu hình | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal | IDSW eval dense |
|---|---:|---:|---:|---:|---:|---:|
| C-chosen | 0.6150 | 0.6188 | 0.5911 | 0.6102 | 21.00 | 21.75 |
| oru | 0.6110 | 0.6157 | 0.5887 | 0.6057 | 23.00 | 21.50 |

| Cấu hình | IDF1 tuning normal | IDF1 tuning dense | IDF1 eval normal | IDF1 eval dense |
|---|---:|---:|---:|---:|
| C-chosen | 0.7214 | 0.7376 | 0.6922 | 0.7268 |
| oru | 0.7186 | 0.7382 | 0.6963 | 0.7159 |

Nguồn: `D.tuning_runs`, `D.final.means`, `results/D_tuning.csv`, `results/D.csv`. Mọi ô là trung bình 4 seed theo split và mật độ tương ứng.

Tuning không ủng hộ lợi ích HOTA: ORU giảm 0.0040 normal và 0.0031 dense. Nhãn `oru` được chốt để hoàn tất phép kiểm tra giả thuyết đã ghi, không vì thắng baseline; không thử cấu hình khác hay dùng eval để sửa giả thuyết. `D --final --label oru` chỉ chạy đúng một lần. Nếu tiêu chí là chọn tracker có HOTA tuning cao hơn trong hai cấu hình đã đo, lựa chọn vẫn là **C-chosen, ORU tắt**. Bản ORU được giữ như kết quả thí nghiệm D, không được trình bày thành cải tiến triển khai.

Eval tiếp tục cho HOTA giảm 0.0024 normal và 0.0045 dense. IDF1 normal tăng 0.0041 nhưng IDF1 dense giảm 0.0109; IDSW normal tăng 2.00, dense giảm 0.25. Không có lợi ích đồng nhất trên metric và mật độ, cũng không có kiểm định để coi các chênh lệch nhỏ này là kết luận thống kê tổng quát.

ORU giả định quãng mất dấu có thể nội suy tuyến tính giữa hai phép đo thật. Với khoảng ngắn, lợi ích sửa vận tốc nhỏ; các phép đo ảo lại tương quan vì cùng được suy ra từ hai điểm cuối nhưng vẫn được update với R như những phép đo thông thường. Khi xe lượn hoặc phép đo mới ghép nhầm, phép nội suy không mô tả đúng đường đi và có thể làm xấu trạng thái. Chuỗi chuyển ID ở mục 5 cho thấy ORU không bổ sung thông tin nhận dạng; nó hoạt động sau ghép nên không tự sửa được một quyết định ghép sai đã xảy ra.

## 7. Metric kể những câu chuyện khác nhau

Ở B, **eval normal, trung bình 4 seed**, chuyển từ Mahalanobis greedy một tầng sang Hungarian một tầng làm MOTA tăng rất nhỏ từ 0.5633 lên 0.5635, IDSW giảm 12.75 xuống 12.25, nhưng HOTA giảm từ 0.5551 xuống 0.5525 và IDF1 cùng là 0.6453. Tối ưu cặp ở một khung không bảo đảm cải thiện liên kết toàn chuỗi hoặc độ chính xác ở mọi ngưỡng HOTA.

Một ví dụ rõ hơn ở D, **eval normal, trung bình 4 seed**: bật ORU làm MOTA giảm 0.6401 → 0.6382 và HOTA giảm 0.5911 → 0.5887, trong khi IDF1 tăng 0.6922 → 0.6963. AssA tăng 0.5736 → 0.5808 nhưng DetA giảm 0.6135 → 0.5977. ORU giữ được một số liên kết toàn chuỗi tốt hơn, song đánh đổi chất lượng phát hiện/định vị theo các ngưỡng của HOTA. FN tăng từ 1131.75 lên 1137.25 và IDSW tăng từ 21.00 lên 23.00, góp phần làm MOTA giảm.

MOTA tính `1 − (FN + FP + IDSW)/GT` tại ngưỡng tâm cách không quá 2 m, nên bỏ sót nhiều khung có thể chi phối vài lần đổi ID. IDF1 dựa trên ghép ID toàn chuỗi; HOTA cân bằng DetA và AssA rồi trung bình trên 19 ngưỡng similarity. Các giá trị MOTA trung bình không được tính lại bằng cách gộp tùy ý số đếm trung bình vì GT khác nhau giữa seed. Không nhân trực tiếp hai giá trị DetA và AssA đã trung bình rồi lấy căn để đòi bằng chính xác HOTA trung bình.

## 8. Bonus · ORU và độ dài quãng thiếu phép đo

`oru_reupdate` qua cả hai test bonus, bao gồm đối chiếu toàn trạng thái, covariance và giá trị cố định. Hàm bắt đầu từ snapshot ngay sau lần update thật cuối, chạy `gap` bước predict/update với `z_i = z_last + (z_new − z_last) × i/gap`; bước cuối dùng đúng phép đo mới. Không sửa mảng đầu vào. ORU đã được bật và đo cả tuning lẫn eval trong D.

Đo bổ sung trên **C-chosen, tuning, tổng 4 seed mỗi mật độ**, bằng cách quan sát vòng lặp tracker nguyên bản; không đổi các hàm given:

| Mật độ | Số update có gap ≥ 2, ORU có thể áp dụng | Gap trung vị (bước) | Gap=2 | Gap=3 | Gap lớn nhất |
|---|---:|---:|---:|---:|---:|
| normal | 1979 | 2 | 1388 | 383 | 11 |
| dense | 2266 | 2 | 1589 | 447 | 11 |

Ở đây gap đếm từ lần update thật cuối đến lần ghép lại, gồm cả bước đo mới: gap=2 tại 10 Hz chỉ có một khung thiếu phép đo, không phải bị che liên tục 0.2 s. Normal có 1771/1979 ≈ 89.49% lần đủ điều kiện ORU với gap 2–3; dense có 2036/2266 ≈ 89.85%. Phần lớn chỉ thiếu một hoặc hai khung. Gap cực đại 11 cũng gồm bước ghép lại, phù hợp max_age 10. Đây là histogram update được ghép, không phải thời lượng mọi quãng che khuất thật; không bao gồm track đã xóa rồi sinh lại. Do đó không được đồng nhất histogram này với các nhóm sự kiện đổi ID trong diagnose.

Kết quả này giải thích vì sao một kỹ thuật nhắm vào trôi vận tốc khi mất dấu lâu có thể không giúp cảnh đang xét: đa số quãng được nối lại rất ngắn, còn các lỗi sau mất dấu dài có thể không giữ được track để ORU can thiệp. Bằng chứng thực nghiệm chỉ cho thấy ORU không cải thiện HOTA trên bộ seed và cấu hình này.

Các số đo bổ sung và hình có thể dựng lại bằng `python report/individual/analyse_av.py` từ gốc repo; phần vẽ hình cần Matplotlib. Script chỉ đọc kết quả runner, dùng seed tuning và ghi hiện vật vào `report/individual/`, không ghi đè các CSV hay JSON kết quả chính.

## 9. Kiểm tra bài nộp

Lệnh kiểm cuối, chạy trong `src/av/`:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python verify.py --mssv 2A202603999 --rerun
```

Kết quả kiểm cuối ngày 09/12/2026:

```text
OK    pytest: 24 passed in 0.60s
OK    A tái lập khớp (12 cấu hình)
OK    B tái lập khớp (10 cấu hình)
OK    C tái lập khớp (9 cấu hình)
OK    D --final tái lập khớp (HOTA eval)
Kết quả: 0 FAIL · 0 WARN · 16 OK
```

Đầu ra đầy đủ được lưu tại [verify-av.txt](verify-av.txt). Ngưỡng khuyến nghị đều đạt: HOTA eval normal của C-chosen 0.5911 ≥ 0.45; IDSW 21.00 ≤ 40. Không có WARN cần giải trình. Verifier kiểm lại HOTA eval normal của D; các số D ở cả hai mật độ được lưu nguyên trong CSV và bảng báo cáo, không diễn giải phạm vi kiểm D thành kiểm mọi metric ở mọi mật độ.

Các hiện vật chính: `av_lab/solution.py`, `configs/D-oru.json`, `results.json`, `results/A.csv`, `results/B.csv`, `results/C.csv`, `results/D_tuning.csv`, `results/D.csv`, `results/runs.csv`, hai CSV diagnose và báo cáo này. Hình phân tích dưới 500 KB. Không nộp HTML trình xem, môi trường ảo hoặc cache. Tệp given được giữ nguyên; không thực hiện nhánh Robot phụ.
