# Classical Machine Learning: A Survey and Benchmark

Khi có ít dữ liệu, mô hình nào học tốt hơn? Nếu giảm 784 đặc trưng xuống còn 9 hoặc gán sai một phần nhãn huấn luyện, kết quả thay đổi ra sao?

Dự án dùng **scikit-learn** để so sánh sáu thuật toán phân loại trên **Breast Cancer Wisconsin Diagnostic** và **MNIST**. Bốn thí nghiệm đánh giá chất lượng dự đoán, thời gian chạy và độ nhạy của từng mô hình khi dữ liệu thay đổi.

[Cài đặt](#cài-đặt) · [Chạy thử](#chạy-thử) · [Chạy toàn bộ](#chạy-các-thí-nghiệm) · [Đọc kết quả](#đọc-kết-quả) · [Cơ sở lý thuyết](docs/THEORY.md) · [Kết quả và phân tích](docs/RESULTS.md)

## Bốn thí nghiệm

| Mã | Câu hỏi nghiên cứu | Dữ liệu | Mô hình |
|---|---|---|---|
| **B1** · Hiệu năng tổng thể | Mô hình nào cho điểm cao nhất? Chi phí huấn luyện và dự đoán ra sao? | Cả hai | Cả sáu mô hình và DummyClassifier |
| **B2** · Số mẫu huấn luyện | Khi tăng số mẫu, điểm của hai mô hình thay đổi thế nào? | Cả hai | Gaussian Naive Bayes, Logistic Regression |
| **B3** · Giảm chiều | Khi giảm từ 784 xuống 9 chiều bằng PCA hoặc LDA, điểm số và thời gian chạy thay đổi thế nào? | MNIST | Logistic Regression, Linear SVM |
| **B4** · Nhiễu nhãn | Mô hình nào giảm điểm nhiều nhất khi 5–30% nhãn huấn luyện bị lật? | Breast Cancer | Linear SVM, Decision Tree, Random Forest, AdaBoost |

**Macro-F1** là trung bình điểm F1 của các lớp. Dự án dùng chỉ số này để xếp hạng vì mỗi lớp có trọng số như nhau. Trong B1, `DummyClassifier` luôn dự đoán lớp phổ biến nhất trong tập huấn luyện để làm mốc so sánh.

## Cài đặt

Dùng **Python 3.11–3.13** và `pip`. Sau khi clone hoặc giải nén dự án, mở terminal tại thư mục chứa [main.py](main.py) và [requirements.txt](requirements.txt). Chạy tất cả lệnh từ thư mục này.

**1. Tạo và kích hoạt môi trường ảo** theo hệ điều hành và terminal đang dùng.

| Terminal | Tạo môi trường lần đầu | Kích hoạt mỗi khi mở terminal mới |
|---|---|---|
| Linux hoặc macOS (Bash, Zsh) | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `py -m venv .venv` | `.venv\Scripts\activate.bat` |

Nếu máy dùng lệnh `python` thay cho `python3` hoặc `py`, bạn có thể tạo môi trường bằng `python -m venv .venv`.

**2. Cài thư viện và kiểm tra chương trình** trong môi trường vừa kích hoạt.

```bash
python -m pip install -r requirements.txt
python main.py --help
```

Nếu thấy các tùy chọn `--benchmark` và `--plot-only`, bạn đã có thể chạy thí nghiệm.

## Chạy thử

Bạn có thể thử B1 trên Breast Cancer mà không cần tải MNIST. Để chạy cả bốn thí nghiệm ngay, giữ nguyên cấu hình và chuyển đến [Chạy các thí nghiệm](#chạy-các-thí-nghiệm).

**Trong trình soạn thảo**, mở [configs/config.yaml](configs/config.yaml). Đổi giá trị của bốn khóa theo cột *Giá trị chạy thử*, giữ nguyên những dòng khác rồi lưu tệp.

| Khóa trong YAML | Giá trị chạy thử | Giá trị mặc định cần khôi phục |
|---|---|---|
| `seeds` | `[42]` | `[42, 123, 666]` |
| `datasets` | `[breast_cancer]` | `[breast_cancer, mnist]` |
| `budget` | `1` | `8` |
| `output` | `results/smoke` | `results` |

**Trong terminal**, chạy B1 với cấu hình vừa lưu.

```bash
python main.py --benchmark B1
```

Khi hoàn tất, mở `results/smoke/latest/summary.md`. Bạn sẽ thấy bảy dòng kết quả gồm sáu mô hình và một mốc so sánh. Với `budget: 1`, mỗi mô hình chỉ thử một cấu hình nên kết quả này chỉ dùng để kiểm tra cài đặt.

**Khôi phục bốn giá trị mặc định** trước khi chạy đầy đủ. Kết quả chạy thử vẫn nằm trong `results/smoke/`.

## Chạy các thí nghiệm

> **Mỗi lần huấn luyện thành công sẽ thay toàn bộ thư mục `latest/` trong `output`.** Nếu muốn giữ kết quả cũ, hãy đổi `output` trước khi chạy. Chạy riêng B2 sẽ chỉ lưu kết quả của B2 trong `latest/`.

Với cấu hình mặc định, lệnh dưới đây chạy cả B1–B4 và tự động tạo bảng, biểu đồ.

```bash
python main.py
```

Lần đầu chạy thí nghiệm có MNIST cần kết nối Internet. Chương trình tự tải dữ liệu, kiểm tra SHA-256 và lưu vào `data/cache/mnist.npz` cho những lần sau. Breast Cancer có sẵn trong scikit-learn.

| Mục đích | Lệnh |
|---|---|
| So sánh các mô hình | `python main.py --benchmark B1` |
| Vẽ đường học theo số mẫu | `python main.py --benchmark B2` |
| So sánh đặc trưng gốc, PCA và LDA | `python main.py --benchmark B3` |
| Đánh giá ảnh hưởng của nhãn sai | `python main.py --benchmark B4` |
| Vẽ lại biểu đồ từ kết quả đã lưu, không huấn luyện lại | `python main.py --plot-only` |

## Đọc kết quả

Bắt đầu với **`results/latest/summary.md`** nếu dùng cấu hình mặc định. Mở ở chế độ xem trước Markdown để đọc bảng xếp hạng và mở rộng mục *Tham số tốt nhất theo seed*. Nếu đã đổi `output`, tìm `latest/summary.md` trong thư mục tương ứng.

| Tệp hoặc thư mục trong `latest/` | Nội dung |
|---|---|
| `summary.md` | Điểm số, thứ hạng theo từng điều kiện, thời gian trung bình tính bằng mili giây và liên kết đến kết quả chi tiết |
| `config_snapshot.yaml` | Bản cấu hình của lần chạy |
| `tables/summary_metrics.csv` | Trung bình, độ lệch chuẩn mẫu, số lần đo và thứ hạng |
| `tables/raw_metrics.csv` | Điểm và thời gian từng lần chạy, kèm đường dẫn đến tệp dự đoán |
| `tables/best_parameters.csv` | Siêu tham số được chọn và Macro-F1 trung bình trong kiểm định chéo |
| `figures/` | Biểu đồ PNG 300 DPI và PDF, chia theo mã thí nghiệm và bộ dữ liệu |
| `predictions/` | Các mảng NumPy dạng NPZ, chia theo thí nghiệm, bộ dữ liệu và seed |

Trong `tables/`, một số bảng chỉ xuất hiện khi có thí nghiệm tương ứng, gồm `statistical_tests.csv` cho B1, `mnist_variance.csv` cho PCA ở B3 và `high_noise.csv` cho mức nhiễu 30% ở B4.

- **Macro-F1** càng cao càng tốt. Mỗi seed là một giá trị khởi tạo cho các bước ngẫu nhiên. Ký hiệu ± và thanh sai số biểu diễn độ lệch chuẩn mẫu qua các seed. Với một seed, chương trình chỉ hiển thị điểm đo được.
- **ΔF1 ở B4** bằng Macro-F1 khi nhãn sạch trừ Macro-F1 khi có nhiễu, tính trên cùng seed. Ví dụ, từ 0,95 xuống 0,90 tương ứng mức giảm 0,05.
- **Thời gian trong CSV** tính bằng giây. `search_s` đo thời gian tìm tham số, `training_s` đo thời gian huấn luyện lại toàn bộ pipeline với tham số đã chọn và `inference_s` đo thời gian dự đoán cả tập kiểm tra.

## Thiết kế thực nghiệm

| Bộ dữ liệu | Bài toán | Cách chia dữ liệu mặc định |
|---|---|---|
| [Breast Cancer Wisconsin Diagnostic](https://doi.org/10.24432/C5DW2B) | Phân loại hai lớp từ 30 đặc trưng | Chia 569 mẫu theo tỷ lệ lớp ở mỗi seed, gồm 455 mẫu huấn luyện và 114 mẫu kiểm tra |
| [MNIST](https://keras.io/2/api/datasets/mnist/) | Nhận dạng 10 chữ số từ ảnh 28 × 28 pixel | Lấy tối đa 5.000 trong 60.000 ảnh huấn luyện theo tỷ lệ lớp, giữ nguyên 10.000 ảnh kiểm tra |

Với cùng bộ dữ liệu, seed và điều kiện, các mô hình được so sánh trên cùng tập mẫu.

1. Tách riêng tập kiểm tra. Trên tập huấn luyện, chương trình dùng kiểm định chéo phân tầng 3 phần (3-fold CV) và thử tối đa 8 tổ hợp siêu tham số cho mỗi mô hình.
2. Trong mỗi lượt kiểm định, chương trình chỉ dùng phần huấn luyện để tính trung vị cho các ô thiếu, ước lượng tham số chuẩn hóa và học phép chiếu PCA hoặc LDA nếu có.
3. Chương trình chọn tổ hợp có Macro-F1 trung bình cao nhất trong kiểm định chéo, huấn luyện lại với toàn bộ mẫu của điều kiện đó rồi đánh giá trên tập kiểm tra.

- **B2** giữ lại các mẫu đã chọn khi tăng kích thước tập huấn luyện và chọn lại tham số ở mỗi mốc.
- **B3** so sánh hai cách giảm chiều. PCA tìm hướng có phương sai lớn, còn LDA dùng nhãn để tìm hướng phân tách các lớp.
- **B4** lật nhãn ở cùng vị trí cho mọi mô hình tại mỗi mức nhiễu. Kiểm định chéo dùng nhãn đã lật. Nhãn của tập kiểm tra được giữ nguyên.

Với ba seed mặc định, một lần chạy đầy đủ tạo **180 dòng kết quả từ 150 lượt đánh giá**. B2, B3 và B4 dùng lại các kết quả trùng điều kiện với B1.

Hai bộ dữ liệu khác nhau cả về số mẫu, số lớp và loại đặc trưng. Vì vậy, hãy so sánh mô hình trong từng thí nghiệm. Thời gian chạy còn phụ thuộc vào phần cứng và tải hệ thống.

## Cấu trúc dự án

| Bạn muốn tìm hiểu | Tệp liên quan |
|---|---|
| Nguyên lý, giả định và công thức của từng thuật toán | [Cơ sở lý thuyết](docs/THEORY.md) |
| Các bảng số liệu và cách diễn giải từ phiên bản trước | [Kết quả thực nghiệm](docs/RESULTS.md) |
| Thay đổi số mẫu, số chiều, mức nhiễu hoặc nơi lưu kết quả | [Cấu hình](configs/config.yaml) |
| Nạp dữ liệu, lấy mẫu và tạo pipeline | [datasets.py](src/data/datasets.py) · [preprocessing.py](src/data/preprocessing.py) |
| Định nghĩa mô hình và phạm vi siêu tham số | [models.py](src/models/models.py) |
| Điều phối từng thí nghiệm và đánh giá mô hình | [benchmarks.py](src/experiments/benchmarks.py) · [evaluation.py](src/analysis/evaluation.py) |
| Xuất bảng và vẽ biểu đồ | [outputs.py](src/analysis/outputs.py) · [visualization.py](src/analysis/visualization.py) |
| Đánh giá thiết kế và giới hạn nghiên cứu | [Review dự án](docs/reviews/PROJECT_REVIEW.md) |

Sau khi clone, mã nguồn nằm trong `src/`, cấu hình trong `configs/` và tài liệu trong `docs/`. Chương trình tự tạo `data/cache/` khi tải MNIST và `results/` khi chạy với cấu hình mặc định. Git bỏ qua các tệp sinh ra trong hai thư mục này.

## Tài liệu tham khảo

1. Scholz và Wimmer (2021). [A comparison of classification methods across different data complexity scenarios and datasets](https://doi.org/10.1016/j.eswa.2020.114217).
2. Alshammari, Bencsik và Ali (2026). [A Survey of Six Classical Classifiers](https://doi.org/10.3390/a19010037).
3. Caruana và Niculescu-Mizil (2006). [An Empirical Comparison of Supervised Learning Algorithms](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml06.pdf).
4. Demšar (2006). [Statistical Comparisons of Classifiers over Multiple Data Sets](https://jmlr.org/papers/v7/demsar06a.html).
5. Scikit-learn 1.6. [User Guide](https://scikit-learn.org/1.6/user_guide.html) và [Common pitfalls](https://scikit-learn.org/1.6/common_pitfalls.html).
6. Wolberg và cộng sự. [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI Machine Learning Repository.
7. LeCun và cộng sự (1998). [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791).
8. Dữ liệu MNIST. [Keras](https://keras.io/2/api/datasets/mnist/) và [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/mnist).
