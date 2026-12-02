# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603312
Link fork GitHub: https://github.com/Long16082004/K5-L2-DAY18-VuVanLong-2A202603312-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce RTX 3050 Ti Laptop (4 GB)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 104 | 35 | 132 | 5 | 2 | 6 |
| real_train (30 ảnh) | 142 | 18 | 141 | 4 | 15 | 32 |

Khi chạy `python scripts/lab.py labels`, tập `test_real` (24 ảnh) giữ nguyên 132 box, chỉnh 5, thêm 2 và xóa 6 (tổng 104 `car`, 35 `person`); tập `real_train` (30 ảnh) giữ nguyên 141 box, chỉnh 4, thêm 15 và xóa 32 (tổng 142 `car`, 18 `person`). Lỗi phổ biến nhất của nhãn gán sẵn từ YOLO26x là gán nhầm phần nắp ca-pô của chính xe gắn camera ở mép dưới khung hình thành 1–2 box `car` chồng nhau, xuất hiện dày đặc ở `real_train` (như `r045`, `r047`, `r050`, `r058`, `r068`) và một số ảnh `test_real` (`r019`, `r030`), khiến số box bị xóa ở tập train lên tới 32 so với 6 ở tập test. Ngoài ra, mô hình còn sót người đi bộ nhỏ hoặc đứng trong bóng râm (đã thêm 4 `person` ở `r058` và 2 `person` ở `r027`), gán trùng box xe ở rìa ảnh (`r028`, `r032`), hoặc nhầm lớp trên đối tượng nhỏ/xa (`r068`, `r011`). Trường hợp khó quyết định là các xe ở rất xa hoặc bị che khuất một phần gần ngưỡng diện tích tối thiểu 12×12 pixel (144 px²) như ở `r032` và `r060`: với các chấm mờ quá nhỏ không còn nhìn rõ hình dạng xe hoặc người đi xe đạp trên vỉa hè (`r011`, `r019`), mình chọn bỏ qua thay vì cố vẽ box để tránh đưa nhãn nhiễu vào tập dữ liệu.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 56.1 | 60.1 | 52.1 | 88.5 |
| synth_only | 30.6 | 39.2 | 21.9 | 95.5 |

Từ hàng `synth_only`, mô hình đạt 95.5 AP50 trên tập kiểm tra mô phỏng nhưng chỉ đạt 30.6 AP50 trên 24 ảnh thật, tạo ra domain gap là 64.9 điểm AP50. Quan sát `results/synth_only_misses.jpg`, mô hình bỏ sót hàng loạt đối tượng ở ảnh `r028` (sót 16/16 vật thể trong bãi đỗ xe đông đúc và cả đầu xe bán tải cắt góc bên phải), `r020` (sót 10/13 xe cỡ nhỏ ở xa và bị bụi cây che), `r011` (sót xe tải, các xe nhỏ ở xa và người đi bộ trong bóng râm), `r015` (sót dãy xe đỗ ven đường bên phải và người trên vỉa hè tối) và `r024` (dự đoán chỉ khớp nửa chân người đi bộ qua đường nên không đủ IoU 0.5). Sự chênh lệch này bắt nguồn từ khác biệt lớn giữa ảnh CARLA và ảnh thật: một nửa trong 448 ảnh CARLA là cảnh đêm (224/448) hoặc trời mưa (224/448) và 112 ảnh có sương mù, bề mặt 3D mịn, ánh sáng nhân tạo và bối cảnh đường thưa thớt chỉ có vài xe hoặc xe buýt trắng–xanh, trong khi ảnh thật chụp ban ngày với nắng gắt xen bóng cây tối, nhiều xe đỗ san sát và lóa kính lái. Lớp `person` tụt mạnh hơn `car` (21.9 so với 39.2 AP50) vì người trong CARLA thường đứng tách biệt, dáng rõ nét trước nền thoáng hoặc cạnh xe buýt, còn người ngoài đời thật nhỏ, mặc đồ tối màu, dễ chìm vào bóng cây hoặc bị cột và người khác che khuất, trong khi xe hơi vẫn giữ được hình khối và cụm đèn dễ nhận diện hơn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

| Lượt | Giả thuyết | Thay đổi so với lượt trước | AP50 thật | car | person | Quyết định |
|---|---|---|---:|---:|---:|---|
| thu1 | Thêm 200 ảnh mô phỏng để xem AP50 trên ảnh thật có tăng không. | real_only + 200 synth, không lọc | 55.0 | 66.4 | 43.6 | Giảm số lượng synth từ 200 xuống 100 ở thu2 để tránh át tín hiệu người thật. |
| thu2 | Giảm còn 100 ảnh mô phỏng để xem ít synth hơn có giữ AP50 person tốt hơn không. | synth 200 → 100 | 59.1 | 64.9 | 53.2 | Giữ 100 synth làm mốc và thử thêm lật ngang `fliplr: 0.5` ở thu3. |
| thu3 | Thêm lật ngang (fliplr 0.5) vào thu2 để đo riêng tác động của lật ngang lên AP50 ảnh thật. | thu2 + augment.fliplr 0.5 | 56.7 | 65.1 | 48.3 | Bỏ `fliplr`, quay lại nền tảng thu2 để thử dán thêm người ở thu4. |
| thu4 | Dán thêm tối đa 3 người cắt từ simulator vào bản sao của ảnh train thật (dựa trên thu2) để xem AP50 person trên ảnh thật có tăng không. | thu2 + offline copies 1, paste_person 3, apply_to real (+30 ảnh) | 61.4 | 64.4 | 58.4 | Giữ làm cấu hình tốt nhất (61.4 AP50) vì tăng rõ rệt cả `person` lẫn tổng thể. |

Ở `thu1`, khi trộn 30 ảnh thật với 200 ảnh mô phỏng lấy ngẫu nhiên không lọc điều kiện `night`/`rain`/`fog` hay `exclude` (gồm 100 ảnh đêm, 95 ảnh mưa, 49 ảnh sương mù), AP50 `car` tăng mạnh từ 60.1 lên 66.4 nhưng AP50 `person` lại tụt 8.5 điểm (từ 52.1 xuống 43.6), kéo AP50 chung xuống 55.0. Nguyên nhân là tỉ lệ ảnh mô phỏng quá áp đảo (200 so với 30 ảnh thật) làm mô hình thiên về đặc trưng người giả lập trên nền CARLA. Do đó ở `thu2`, mình giảm xuống còn 100 ảnh mô phỏng không lọc (54 đêm, 46 mưa, 29 sương mù) để cân bằng hơn với 30 ảnh thật; kết quả AP50 thật tăng lên 59.1, trong đó `car` giữ được 64.9 còn `person` hồi phục lên 53.2 (+1.1 so với `real_only`).

Tiếp theo ở `thu3`, mình giữ nguyên 30 thật + 100 synth và bật augmentation đơn giản `fliplr: 0.5`. Soát ảnh huấn luyện thực tế trong `results/thu3_batch.jpg`, phép lật ngang hoạt động đúng về mặt hình học (chữ "CARLA" trên thân xe buýt ở `train-s-01-0056.jpg` và `train-s-01-0030.jpg` bị lật ngược, còn box xanh dương `0` và xanh ngọc `1` vẫn ôm sát và nhận ra rõ vật thể). Tuy nhiên, AP50 chung giảm từ 59.1 xuống 56.7 (riêng `person` giảm từ 53.2 xuống 48.3 do mất 2 trường hợp đúng trên tập test), nên mình bỏ `fliplr` và quay lại cấu hình `thu2` để thử augmentation nâng cao ở `thu4`: tạo thêm 1 bản sao offline cho 30 ảnh train thật (`apply_to: "real"`) và dán tối đa 3 người cắt từ simulator vào mỗi ảnh (`paste_person: 3`), nâng tổng dữ liệu lên 30+100+30 ảnh. Soát `results/thu4_augmented.jpg`, ở ảnh `r045.jpg` (hàng trên) người được dán giữa làn đường có kích thước (26×75 px) và vị trí chân chạm mặt đường khá hợp lý dù độ sáng hơi nổi nhẹ so với bóng nền; ở `r065.jpg` (hàng dưới) người dán nhỏ (8×26 px) đứng sát lề phải gần đường chân trời đúng phối cảnh xa; còn `r055.jpg` (hàng giữa) không dán thêm người do số lượng rút ngẫu nhiên trong khoảng 0–3 rơi vào 0. Đối chiếu thêm `results/thu4_batch.jpg` (`r058_c1.jpg`, `r063_c1.jpg`), box `0` (`person`) đều khớp khít quanh người được dán, giúp AP50 `person` bật tăng từ 53.2 lên 58.4 và đưa AP50 chung của `thu4` lên cao nhất là 61.4.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 56.1 | 60.1 | 52.1 | 51.1 | 74.7 | 88.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.6 | 39.2 | 21.9 | 22.3 | 81.6 | 95.5 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 61.4 | 64.4 | 58.4 | 59.0 | 71.9 | 97.6 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 59.1 | 64.9 | 53.2 | 54.7 | 75.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.7 | 65.1 | 48.3 | 55.4 | 74.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.0 | 66.4 | 43.6 | 51.8 | 77.4 | 100.0 |

Cấu hình đã chọn: thu4
Chênh lệch AP50 so với real_only: +5.3 điểm AP50 (61.4 so với 56.1)

Mình chọn cấu hình `thu4` (30 ảnh thật + 100 ảnh mô phỏng + 30 bản sao ảnh thật có dán người cắt từ simulator) vì đây là cấu hình đạt AP50 trên ảnh thật cao nhất (61.4), vượt `real_only` 5.3 điểm và vượt `thu2` 2.3 điểm. Đáng chú ý, AP50 `person` tăng 6.3 điểm (từ 52.1 lên 58.4) và `car` tăng 4.3 điểm (từ 60.1 lên 64.4), đồng thời Recall tăng mạnh từ 51.1% lên 59.0% (dù Precision giảm nhẹ từ 74.7% xuống 71.9% do mô hình mạnh dạn dự đoán nhiều box hơn). Về giới hạn của bằng chứng, toàn bộ quá trình so sánh đều đánh giá lặp đi lặp lại trên cùng một tập `test_real` rất nhỏ gồm 24 ảnh với 139 vật thể (trong đó chỉ có 35 `person` và 104 `car`). Với kích thước mẫu nhỏ như vậy, chỉ cần thay đổi 1–2 ca nhận diện đúng ở lớp `person` là AP50 đã có thể dao động 2–5 điểm (như mức giảm 4.9 điểm `person` giữa `thu2` và `thu3` khi chênh 2 TP), nên mức chênh +2.3 điểm giữa `thu4` và `thu2` vẫn có thể chịu ảnh hưởng từ dao động ngẫu nhiên và dễ gây quá khớp vào tập 24 ảnh này. Ngoài ra, các lượt hiện tại mới chạy ở `seed = 0`; việc chạy kiểm tra thêm với `--seed 1` (thay đổi cả tập 100 ảnh synth và các vị trí dán người) sẽ giúp đánh giá chính xác hơn độ ổn định của `thu4` trước khi kết luận tổng quát trên dữ liệu mới.
