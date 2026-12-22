## Lưu và tải dữ liệu

Từ thư mục gốc chạy `python -m mlbench datasets download`. Breast Cancer có sẵn trong sklearn. Nếu máy chạy offline, tải [adult.zip](https://archive.ics.uci.edu/static/public/2/adult.zip) và [mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) trên máy có mạng rồi chép nguyên file vào data/cache. Không giải nén, không đổi tên. Loader kiểm SHA-256 so với bản đã tải. ZIP chứa adult.data và adult.test dạng CSV không tiêu đề. NPZ chứa x_train, y_train, x_test, y_test. Khi checksum sai, kiểm tra nguồn và thay file lỗi. Không bỏ qua xác minh. raw và processed dành cho dữ liệu cục bộ, hiện biến đổi trong bộ nhớ.

Hai nguồn UCI ghi CC BY 4.0, ghi nguồn và thay đổi khi dùng lại. Bản quyền MNIST theo [ghi chú Keras](https://keras.io/2/api/datasets/mnist/), kiểm tra điều kiện phân phối trước khi chia sẻ. Không commit archive, dữ liệu đã xử lý hoặc cache. Xem [thống kê](../docs/DATASETS.md) và [README](../README.md).
