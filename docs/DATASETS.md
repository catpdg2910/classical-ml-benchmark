## Dữ liệu và kiểm tra đầu vào

Các số dưới đây lấy từ lệnh datasets download và loader standard seed 42 trước khi lấy subset. Mỗi ô thiếu được đếm một lần. Dòng trùng là số vector X sau lần xuất hiện đầu, không xét y. Thứ tự lớp theo mã tăng dần.

|Nguồn|Train và phân phối|Test và phân phối|Ô thiếu train/test|Trùng train/test/gộp|
|---|---|---|---|---|
|[Breast Cancer Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast-cancer) [8], 569 × 30 số|455 · 170, 285|114 · 42, 72|0/0|0/0/0|
|[Adult](https://archive.ics.uci.edu/dataset/2/adult) [9], 48.842 × 14 hỗn hợp|32.561 · 24.720, 7.841|16.281 · 12.435, 3.846|4.262/2.203|25/6/57|
|[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) [10], 70.000 × 784 pixel|60.000 · 5923,6742,5958,6131,5842,5421,5918,6265,5851,5949|10.000 · 980,1135,1032,1010,982,892,958,1028,974,1009|0/0|0/0/0|

* Breast Cancer dùng sklearn, 0 malignant, 1 benign. Không có ID. Chia phân tầng 80/20 theo seed. B1, B2, B4, B5 khảo sát tập nhỏ, tuyệt đối không suy ra khả năng chẩn đoán.
* Adult dùng adult.data và adult.test. Bỏ dòng chú thích, khoảng trắng đầu, dấu chấm cuối target và đọc ? thành missing. 0 là ≤50K, 1 là >50K. Giữ các bản ghi trùng vì không có khóa xác định cùng người và cần bảo toàn split chính thức. Có 26 vector đặc trưng chung giữa hai phía theo phép trừ 57−25−6, có thể làm ước lượng lạc quan. B1, B2 kiểm tra bảng 6 cột số và 8 cột categorical. Không đánh giá công bằng giữa nhóm dân số.
* MNIST dùng mảng Keras tách sẵn, flatten 28 × 28, nhãn chữ số 0–9. StandardScaler theo từng pixel trong fold, không augmentation. B1, B2, B4 khảo sát nhiều chiều và nhiều lớp, không khai thác lân cận không gian.
* Adult và MNIST giữ toàn bộ test. Standard tối đa 5.000 train, extended 10.000. Khi cần toàn bộ, đặt cap ≥ 60000 và thêm full vào sizes.large.
* B3 sinh độc lập train/test từ hai seed con. Mỗi tập có hai cột số x1, x2 và nhãn 0/1. Khi chạy standard seed 42, cả ba dạng đều có 250/250 mẫu mỗi lớp train và 500/500 test, không thiếu hay trùng. Blobs dùng tâm (±1,25, 0), độ lệch chuẩn 1 đẳng hướng, tạo vùng chồng lấn cho B5. Moons gồm hai cung xen kẽ với Gaussian noise 0,18. Circles có bán kính tương đối 0,45 và 1, noise 0,09. Các bộ sinh sklearn [7] cô lập hình học đơn giản, không bao quát dữ liệu thật.

[README](../README.md) · [Kết quả](RESULTS.md) · [Nguồn](REFERENCES.md)
