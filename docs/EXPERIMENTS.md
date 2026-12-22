## Năm benchmark và giả thuyết

Mỗi hàng là một thiết kế standard. Bảy model chính là toàn bộ registry trừ dummy. Trong từng seed cố định split, test sạch, chiến lược preprocessing, ngân sách và phép đo ở trên. Biến phụ thuộc chung gồm Macro-F1, Accuracy, AUC, thời gian huấn luyện và dự đoán. Mỗi điều kiện chạy CV → refit → test → lưu. Bảng nằm trong tables với tiền tố tên benchmark, hình trong figures.

|RQ và biến độc lập|Dữ liệu, mô hình và điều kiện|Giả thuyết, cách kiểm tra và giới hạn|
|---|---|---|
|B1 overall · họ mô hình|Breast Cancer 455, Adult và MNIST 5000. Bảy model và most_frequent|Mô hình tuyến tính dự đoán nhanh hơn ensemble do ít phép tính. Đọc bảng theo dataset, confusion matrix và tradeoff, kiểm tra F1 so với Dummy. Runtime phụ thuộc máy và số lớp.|
|B2 sample_efficiency · số mẫu|Bảy model. Breast Cancer 50,100,200,300,455. Adult và MNIST 100,500,1000,2000,5000|GNB có thể lợi thế ban đầu nhờ ít tham số tương tác. Đọc khoảng cách GNB với Logistic ở từng n và độ dốc learning curve. So thời gian riêng. Subset lồng nhau có phụ thuộc.|
|B3 decision_boundary · hình học và model|Bảy model trên Blobs, Moons, Circles, mỗi loại 500/1000|RBF có lợi khi cần biên cong. Đối chiếu chênh lệch hai SVM trên biểu đồ Macro-F1 và boundaries.png. Nền là vùng dự đoán, điểm là train, F1 là test. Nhiễu giữa các dạng cũng khác nhau.|
|B4 dimensionality_reduction · phép chiếu và k|Logistic, RBF, Forest. Gốc, Breast Cancer PCA 1/5/10 và LDA 1, MNIST PCA 2/9/32/64 và LDA 2/9|LDA có thể giữ tín hiệu lớp tốt hơn PCA cùng k vì dùng nhãn. So k bằng nhau trước rồi xem PCA lớn hơn so với gốc. Đọc variance, projection, training và inference. Phương sai không đo trực tiếp phân loại.|
|B5 label_noise · tỷ lệ lật|Bảy model trên Breast Cancer và Blobs, 0/5/10/20/30%|Boosting có thể nhạy hơn bagging do tăng trọng số điểm sai, C nhỏ có thể giúp SVM. Kiểm tra đường delta_f1 = F1 sạch − F1 nhiễu và high_noise.csv. Mức âm là tăng điểm. Nhiễu đối xứng không mô tả sai nhãn hệ thống.|

Chạy từ thư mục gốc, có thể nối thêm --dataset hoặc --model để giới hạn.

```bash
python -m mlbench run --profile standard --benchmark overall
python -m mlbench run --profile standard --benchmark sample_efficiency
python -m mlbench run --profile standard --benchmark decision_boundary
python -m mlbench run --profile standard --benchmark dimensionality_reduction
python -m mlbench run --profile standard --benchmark label_noise
```

[README](../README.md) · [Kết quả](RESULTS.md) · [Nguồn](REFERENCES.md)
