# Classical Machine Learning Classification Algorithms: A Survey and Empirical Benchmark under Varying Data Characteristics

**Khảo sát và đánh giá thực nghiệm các thuật toán phân loại Machine Learning cổ điển dưới các đặc tính dữ liệu khác nhau**

## Mục lục

[Giới thiệu](#giới-thiệu) · [Cài đặt](#cài-đặt) · [Kiến trúc](#kiến-trúc) · [Cấu hình](#cấu-hình) · [Lý thuyết](#cơ-sở-lý-thuyết) · [Dữ liệu](#dữ-liệu-và-kiểm-tra-đầu-vào) · [Quy trình](#quy-trình-thực-nghiệm) · [Benchmark](#năm-benchmark-và-giả-thuyết) · [API](#api-chính) · [Đầu ra](#đọc-và-tái-tạo-kết-quả) · [Kết quả](#kết-quả-đã-đo) · [Kiểm thử](#kiểm-thử-và-tái-lập) · [Tham khảo](#tài-liệu-tham-khảo)

## Giới thiệu

Một bảng Accuracy khó giải thích vì sao mô hình hoạt động tốt hay thất bại khi số mẫu, hình học hoặc chất lượng nhãn thay đổi. Bài tập khảo sát bảy classifier cổ điển trên ba nguồn thực và ba phân phối tổng hợp theo định hướng [1–5]. Năm câu hỏi lần lượt xét chất lượng và chi phí, hiệu quả sử dụng mẫu, khả năng biểu diễn biên, tác động của phép chiếu và độ bền trước nhiễu nhãn. Đóng góp là bộ thí nghiệm có đối chứng, kết quả ghép cặp và quy trình tái tạo bảng hình bằng CPU. Không đề xuất thuật toán mới. PCA và LDA chỉ biến đổi đặc trưng, Dummy chỉ là mốc B1.

Đã chạy smoke đầy đủ và standard chọn lọc. Xem [bảng số liệu thực](docs/RESULTS.md) trước khi sử dụng trong bài báo.

## Cài đặt

Chạy từ thư mục chứa README. Python 3.11–3.13, đã kiểm tra trên 3.13.18. Không cần GPU. pyproject.toml đọc dependencies pin trong requirements.txt, gồm NumPy, pandas, SciPy, sklearn, joblib, threadpoolctl, matplotlib, seaborn, PyYAML, tabulate và pytest.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
python -m mlbench --help
python -m mlbench benchmarks
python -m mlbench datasets list
python -m pytest -q
python -m mlbench run --profile smoke
python -m mlbench datasets download
```

Windows PowerShell kích hoạt bằng .venv\\Scripts\\Activate.ps1. Nếu thiếu mlbench, xác nhận interpreter của venv và chạy lại cài đặt editable. Khi thiếu wheel kiểm tra phiên bản Python. Nếu matplotlib không ghi được cache, đặt MPLCONFIGDIR trỏ tới thư mục có quyền ghi. Mạng bị chặn thì dùng [hướng dẫn tải thủ công](data/README.md). Smoke dùng dữ liệu cục bộ.

### Chạy và tiếp tục

```bash
python -m mlbench run --profile standard
python -m mlbench run --profile extended
python -m mlbench run --profile standard --dataset mnist --model rbf_svm
python -m mlbench run --profile standard --benchmark overall --dataset adult --model logistic_regression
python -m mlbench run --resume results/20261222-204727-c23abb
python -m mlbench report --run-dir results/20261222-204747-e0e8cf
```

Hai lệnh đầu chạy toàn bộ profile, có thể rất lâu. Có thể lặp --model, --dataset, --benchmark để lấy hợp các giá trị cùng loại và giao các điều kiện hợp lệ. Filter CLI thay danh sách tương ứng của YAML. Thay đường dẫn bằng run ID thực tế. Resume chỉ nhận thư mục, dùng snapshot cũ, bỏ qua job thành công có NPZ, thử lại phần thiếu hoặc lỗi. Không chạy đồng thời hai tiến trình trên cùng run. report tổng hợp, vẽ và tạo Markdown trong một lệnh. Exit 0 thành công, 1 khi có lỗi, 2 khi sai cú pháp.

## Kiến trúc

```text
configs/                 standard.yaml, smoke.yaml, extended.yaml, models.yaml
data/                    cache/ tải về, raw/ và processed/ dự phòng
src/mlbench/
  __main__.py cli.py     điều phối command
  config.py              overlay YAML và kiểm tra
  datasets.py            Split, audit, loader và generator
  preprocessing.py       lấy mẫu, nhiễu, biến đổi cột và phép chiếu
  models/
    __init__.py          API chung của package
    registry.py          ánh xạ tên và ghép pipeline
    naive_bayes.py       Gaussian Naive Bayes
    logistic_regression.py  Logistic Regression
    svm.py               Linear SVM và RBF SVM
    tree.py              Decision Tree
    ensemble.py          Random Forest và AdaBoost
    dummy.py             baseline cho B1
    dimensionality_reduction.py  PCA và LDA
  benchmarks/            năm module tạo điều kiện
  runner.py              vòng lặp, checkpoint, logging và môi trường
  evaluation.py          CV, refit, timing và metric
  statistics.py          tổng hợp và paired tests
  visualization.py       hình từ artifacts
  report.py              bảng và Markdown
tests/                   protocol, smoke và lỗi có chủ đích
results/                 thư mục riêng cho mỗi run
docs/                    tài liệu và kết quả chọn lọc
```

```mermaid
flowchart LR
  CLI --> Config --> Runner
  Loader --> Split --> Runner
  Benchmarks --> Runner
  Runner --> Sampling --> CV
  Registry --> Pipeline --> CV
  CV --> Refit --> Predict --> Metrics --> Checkpoint
  Checkpoint --> Statistics --> Figures --> Report
```

Để đổi tham số cố định như max_iter của Logistic Regression, sửa hàm logistic_regression trong [logistic_regression.py](src/mlbench/models/logistic_regression.py). Để đổi các giá trị C cần thử khi tuning, sửa [configs/models.yaml](configs/models.yaml). [registry.py](src/mlbench/models/registry.py) nối tên trong YAML với hàm khởi tạo tương ứng. Quy tắc benchmark chỉ xác định DATA, MODELS, conditions. Phần còn lại đi chung runner để tránh sai khác giữa các thí nghiệm.

## Cấu hình

Mặc định CLI là smoke. File standard.yaml là nền, profile khác ghi đè đệ quy, danh sách được thay trọn. models.yaml nằm dưới khóa spaces trong snapshot. Bảng sau ghi mặc định standard.

|Trường|Kiểu và mặc định|Miền và tác động|
|---|---|---|
|benchmarks, datasets, models|list[str], toàn bộ|Tên theo CLI và models.yaml, giới hạn công việc|
|seeds|list[int], 42,123,666|Không lặp, 0 đến 2³²−1, điều khiển split, subset, CV, model và bootstrap|
|folds, budget|int 3, 8|≥2 và ≥1, số fold và trần ứng viên mỗi job|
|n_jobs|int 1|Khác 0, −1 dùng các CPU khả dụng cho CV, cân nhắc RAM|
|bootstrap|int 1000|Dương, số lần lấy mẫu mỗi cặp|
|output, dpi, vector|str results, int 300, bool true|Thư mục ghi, PNG ≥300 DPI, thêm PDF|
|test_fraction|float 0,2|Trong (0,1), chỉ Breast Cancer. Adult và MNIST cố định official test|
|cap|int 5000|Trần train Adult và MNIST, đồng bộ sizes.large khi thay đổi|
|sizes.breast_cancer, sizes.large|list[int hoặc full]|Mức B2 trong bảng benchmark, full lấy tới trần cho phép|
|components|dict dataset → method → list[int]|Các k dương ở B4 bên dưới, LDA ≤ K−1|
|noise|list[float], 0/0,05/0,1/0,2/0,3|Từ 0 đến 1, phải có 0|
|synthetic.train, test|int 500,1000|Cỡ mỗi partition, cần đủ hai lớp|
|synthetic.separation, std|float 2,5 và 1|Khoảng cách tâm và độ lệch chuẩn Blobs dương|
|synthetic.moons_noise, circles_noise, factor|float 0,18, 0,09, 0,45|Nhiễu không âm và tỷ lệ bán kính trong [0,1)|
|spaces|dict[str,dict]|Danh sách giá trị hợp lệ sklearn 1.6.1. Lưới GNB 4, Logistic 4, Linear 5, RBF 20, Tree 12, Forest 16, AdaBoost 9, Dummy 1|

Smoke dùng 42, 2 fold, 1 ứng viên, bootstrap 20, chỉ Breast Cancer và synthetic 80/100, B2 50/100, B4 k=1, B5 0/30%, PNG. Extended thêm seed 789 và 999, mức 10000 và budget 12.

Ví dụ lưu nội dung dưới thành local.yaml rồi chạy `python -m mlbench run --profile standard --config local.yaml`. noise chỉ có tác dụng nếu chọn B5 và dataset phù hợp. Để chỉ chạy B3 dùng `benchmarks: [decision_boundary]` cùng `datasets: [blobs, moons, circles]`.

```yaml
models: [logistic_regression]
datasets: [mnist]
seeds: [42, 123, 666, 789]
budget: 4
noise: [0, 0.1, 0.25]
cap: 10000
sizes: {large: [100, 500, 1000, 2000, 5000, 10000]}
```

## Cơ sở lý thuyết

Ký hiệu $n$ mẫu, $d$ chiều, $K$ lớp, $T$ cây, $h$ độ sâu. Phân nhóm theo [2], đối chiếu cách triển khai với [7]. Chi phí dưới đây cho một lần fit, chưa nhân số ứng viên và số fold.

### Gaussian Naive Bayes

Theo Bayes, $P(k|x)=P(k)p(x|k)/p(x)$. Giả định độc lập có điều kiện biến likelihood thành tích các mật độ Gaussian đơn biến. Đếm tần suất lớp, ước lượng trung bình và phương sai riêng từng cột trong lớp. Cộng số hạng ổn định tỷ lệ với var_smoothing vào phương sai để tránh chia cho 0. Chọn lớp cực đại của

$$\log P(k)-\frac12\sum_j[\log(2\pi\sigma^2_{kj})+(x_j-\mu_{kj})^2/\sigma^2_{kj}].$$

Fit $O(nd)$, dự đoán $O(Kd)$ mỗi điểm. Ít tham số có thể giúp B2 với ít mẫu. Cột tương quan dễ đếm lặp bằng chứng, one-hot vi phạm Gaussian. Phương sai khác nhau cho phép biên bậc hai dạng chéo, giải thích vì sao B3 có thể phân vòng dù phân phối thật không Gaussian.

### Logistic Regression

Mô hình discriminative học trực tiếp $p=\sigma(w^Tx+b)=1/(1+e^{-w^Tx-b})$, mở rộng bằng softmax. MLE tương đương tối thiểu hóa cross-entropy $-\sum_i\log p_{i,y_i}$. Thêm phạt $\|w\|^2/(2C)$ cho L2. Theo góc nhìn Maximum Entropy, cực đại entropy có điều kiện dưới ràng buộc moment đặc trưng cho dạng log-linear, còn regularization làm mềm việc khớp. L-BFGS lặp cập nhật theo gradient, chọn xác suất cao nhất. Chi phí mỗi lượt gradient khoảng $O(ndK)$. Dễ đọc hệ số trên cùng thang đo, nhưng log-odds tuyến tính khó mô tả vòng tròn. B2 kiểm tra chi phí ước lượng khi ít mẫu, B4 kiểm tra mất tín hiệu khi chiếu.

### Linear SVM và RBF SVM

Với $y_i\in\{-1,1\}$, chuẩn hóa hai mặt đỡ về ±1 thì bề rộng margin là $2/\|w\|$. Hard margin yêu cầu mọi $y_if_i\ge1$. Soft margin cho phép vi phạm $\xi_i\ge0$, thay vế phải bằng $1-\xi_i$. Primal cổ điển tối thiểu $\|w\|^2/2+C\sum_i\xi_i$, tương đương hinge $\max(0,1-y_if_i)$. C lớn tăng giá vi phạm, có thể làm nhãn sai ảnh hưởng mạnh ở B5.

Dual hinge cực đại $\sum_i\alpha_i-\tfrac12\sum_{ij}\alpha_i\alpha_j y_i y_j K(x_i,x_j)$ với $0\le\alpha_i\le C$, $\sum_i\alpha_i y_i=0$. Chỉ support vector có hệ số khác 0 đóng góp vào $f(x)=b+\sum_i\alpha_i y_i K(x_i,x)$. Kernel trick thay tích vô hướng trong không gian ẩn bằng $K=\exp(-\gamma\|x-z\|^2)$. Gamma lớn tạo ảnh hưởng cục bộ, có thể khớp nhiễu. Kỳ vọng lợi thế trên Moons và Circles, lợi ích hạn chế khi biên Bayes gần đường thẳng.

LinearSVC thực tế dùng squared hinge, L2, dual tự chọn và one-vs-rest. Công thức dual trên dành cho hinge chuẩn. LinearSVC học trọng số, dự đoán $O(Kd)$, phù hợp khi đặc trưng đã tách gần tuyến tính. SVC RBF giải các bài toán nhị phân one-vs-one, trả decision score dạng OvR, không hiệu chuẩn xác suất. Fit có thể tăng từ bậc hai đến bậc ba theo n, dự đoán phải tính kernel với support vectors. B3 so sánh cả hai implementation, khác biệt loss và solver cũng có thể ảnh hưởng.

### Decision Tree

CART chọn feature và ngưỡng tham lam để tối đa $G(P)-\sum_{j=L,R}n_jG(j)/n_P$ với $G=1-\sum_k p_k^2$. Lặp đến khi lá thuần hoặc chạm max_depth, min_samples_split, min_samples_leaf. Lá dự đoán lớp nhiều nhất. Các miền chữ nhật song song trục dễ diễn giải và học tương tác, nhưng cần nhiều lá để xấp xỉ đường cong. Fit cây cân bằng thường khoảng $O(dn\log n)$, dự đoán $O(h)$. B3 và B5 dùng cây đơn làm mốc phương sai cao.

### Random Forest

Bagging huấn luyện n_estimators cây trên các mẫu bootstrap. Mỗi nút chỉ xét tập cột ngẫu nhiên theo max_features để giảm tương quan. Giữ max_depth và min_samples_leaf đủ lớn để cân đối bias và variance. Trung bình xác suất lá rồi lấy argmax. Với phương sai cây bằng nhau và tương quan cặp $\rho$, phương sai trung bình là $\sigma^2[\rho+(1-\rho)/T]$. Giảm phương sai khó sửa bias chung. Chi phí bộ nhớ và dự đoán tăng theo T, khoảng $O(Th)$ bước mỗi mẫu. B5 kiểm tra liệu giảm phương sai có giúp khi lật nhãn.

### AdaBoost

Khởi đầu trọng số đều. Tại bước t, fit stump sâu 1 theo trọng số và đo lỗi có trọng số $e_t$. SAMME dùng $\alpha_t=\eta[\log((1-e_t)/e_t)+\log(K-1)]$ với learning_rate $\eta$. Nhân trọng số điểm sai với $\exp(\alpha_t)$ rồi chuẩn hóa. Dừng sớm khi hoàn hảo hoặc không còn weak learner phù hợp, tối đa n_estimators vòng. Dự đoán bằng biểu quyết có trọng số. Boosting tuần tự giảm bias của stump, có thể tập trung quá nhiều vào nhãn sai. Fit tốn T lần học stump, dự đoán tuyến tính theo số stump. B5 so sánh trực tiếp với bagging.

### PCA và LDA projection

PCA tâm hóa Z, lập covariance $S=Z^TZ/(n-1)$ và cực đại $tr(W^TSW)$ dưới $W^TW=I$. Các eigenvector ứng với eigenvalue lớn nhất cho tọa độ $ZW$. Tỷ lệ phương sai từng trục là $\lambda_j/\sum_i\lambda_i$. Full SVD ổn định nhưng tốn khoảng $O(nd\min(n,d))$. Một trục nhiễu phương sai lớn có thể che trục phân lớp phương sai nhỏ.

LDA sử dụng nhãn. Đặt $S_W=\sum_k\sum_{i:y_i=k}(x_i-\mu_k)(x_i-\mu_k)^T$ và $S_B=\sum_k n_k(\mu_k-\mu)(\mu_k-\mu)^T$. Fisher tối đa $w^TS_Bw/(w^TS_Ww)$, dẫn tới $S_Bw=\lambda S_Ww$. Hạng giữa lớp tối đa K−1. SVD tránh nghịch đảo trực tiếp, nhưng hướng phương sai nội lớp rất nhỏ có thể khuếch đại ngoại lệ. Mô hình Gaussian hiệp phương sai chung cho diễn giải phân biệt tuyến tính. LDA dễ mất ổn định khi d lớn và n nhỏ. Cả hai tốn $O(dk)$ cho phép chiếu một điểm sang k chiều, có thể tiết kiệm ở classifier nhưng tăng tổng thời gian. B4 kiểm tra đồng thời chất lượng và chi phí.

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

## Quy trình thực nghiệm

1. datasets.load nhận tên, seed, cấu hình và kiểm tra checksum nguồn ngoài. Chuẩn hóa cú pháp nhãn trước khi chia. Kiểm tra số dòng, tập nhãn, kiểu cột, vô cực, missing, duplicates riêng từng partition. Chỉ dùng audit test để kiểm tra cấu trúc.
2. runner.run lấy giao các model và dataset hợp lệ của module benchmark. conditions sinh từng mức. preprocessing.subset xáo chỉ số nội lớp rồi lấy lớp thiếu nhiều nhất so với tỷ trọng kỳ vọng tại từng bước. Dùng tiền tố cùng thứ tự để có subset lồng nhau. Không truyền dữ liệu test cho bước này. corrupt lật đúng round(n × rate) vị trí đầu hoán vị seed+1, giữ nguyên X. Mọi classifier cùng điều kiện nhận cùng chỉ số và y.
3. models.build tạo Pipeline chưa fit. ColumnTransformer điền median và StandardScaler cho số, mode rồi one-hot dense bỏ qua category chưa biết cho biến phân loại. Dùng chung kể cả cây để nhất quán. PCA/LDA nằm sau biến đổi cột. Chỉ fit trên train fold. Validation/test chỉ transform. SVD của LDA kiểm tra số trục đầu ra. Lỗi hạng không đủ hay số chiều trái phép được ghi failed.
4. evaluation.evaluate chạy RandomizedSearchCV không hoàn lại trên lưới hữu hạn, tối đa min(budget, số tổ hợp). StratifiedKFold shuffle cùng seed, giảm số fold theo lớp nhỏ nhất và báo lỗi nếu dưới 2. Chọn mean validation Macro-F1 cao nhất. Tuning lại trên từng subset hoặc y nhiễu kể cả validation. Nhãn sạch chỉ dùng tạo nhiễu và đo tỷ lệ lật. Không dùng test để điều chỉnh tham số.
5. Refit biến đổi và classifier trên đúng tập train của điều kiện. perf_counter đo search_s gồm cả CV, preprocess_s cho fit_transform cuối, fit_s cho classifier, training_s là tổng hai phần cuối. inference_s đo một predict toàn test gồm transform. total_s tính từ lấy subset tới hết metrics, gồm cả lấy score, loại tải dữ liệu, tạo lưới vẽ và ghi đĩa. CV dùng n_jobs, rừng và thread pool nội bộ giới hạn 1. Một phép đo dễ bị tải máy ảnh hưởng.
6. Accuracy là tỷ lệ đúng. Macro-F1 trung bình đều $2TP/(2TP+FP+FN)$ theo lớp nên lớp hiếm cũng có trọng số ngang nhau. AUC đo khả năng xếp hạng theo score lớp 1 hoặc trung bình các AUC OvR theo classes_. Lấy probability khi có, nếu không lấy decision_function. Với nhị phân ghép hai cột −s và s. AUC không xác định để trống kèm auc_error.
7. Lưu checkpoint trước tổng hợp. statistics.summarize loại lỗi ở đầu vào qua report, nhóm theo điều kiện, ghi mean, sample SD, count, min, max và rank Macro-F1 giảm dần. Độ ổn định đo bằng SD, không suy CI từ fold. B5 trừ từng cặp cùng seed trước khi lấy trung bình. Retention bỏ trống nếu mẫu số bằng 0.
8. So sánh Linear SVM với RBF, Tree với Forest và Tree với AdaBoost nếu có cùng tập mẫu. Bootstrap ghép cặp lấy lại n chỉ số test có hoàn lại cho cả hai dự đoán, CI percentile 2,5–97,5% cho Macro-F1 A trừ B, giữ tập lớp cố định. CI chỉ phản ánh lấy mẫu test có điều kiện trên model đã fit. McNemar exact dùng kiểm định nhị thức hai phía trên số mẫu chỉ A hoặc chỉ B đúng với xác suất 0,5. Không có bất đồng thì p=1. Holm sắp p tăng dần, nhân số giả thuyết còn lại, lấy max tích lũy và chặn ở 1 trong từng benchmark × dataset × điều kiện × seed. p hiệu chỉnh dưới 0,05 gợi ý chênh lệch lỗi, không trực tiếp kiểm định Macro-F1. Xem thêm kích thước hiệu ứng và thời gian. Không hiệu chỉnh toàn bộ nghiên cứu, không gộp seed cùng test thành các dataset độc lập [5,6].
9. report đọc CSV và NPZ, xuất bảng, hình và Markdown. Hình minh họa dùng seed khả dụng đầu tiên. Error bars là SD giữa seed, bỏ khi chỉ có một lượt. So sánh cùng dataset, test size và môi trường.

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

## API chính

Đường dẫn tương đối với src/mlbench. Mảng là numpy.ndarray, bảng là pandas.DataFrame. Các hàm dùng c là dict đã giải quyết đầy đủ từ config.

|Module và chữ ký|Đầu vào và đầu ra|Phạm vi và lỗi|
|---|---|---|
|config.py · config(profile: str, override: Path hoặc None = None)|Tên profile và YAML bổ sung → dict đã merge|CLI, ValueError nếu tham số sai, FileNotFoundError nếu thiếu file|
|datasets.py · Split(name: str, X, test, y, truth, meta: dict)|Hai bảng train/test, hai mảng nhãn tương ứng và metadata → dataclass|B1–B5, kiểm tra qua load|
|datasets.py · load(name: str, seed: int, c: dict)|Tên nguồn → Split, tên và kiểu cột qua X.dtypes, tên lớp trong meta|B1–B5, lỗi mạng, ValueError nếu checksum hoặc partition sai|
|datasets.py · adult_frame(file: file-like)|Luồng văn bản hoặc byte → bảng gồm target số|B1/B2, ValueError nếu nhãn lạ|
|preprocessing.py · subset(y: array, n: int, seed: int)|Nhãn train, số điểm cần → mảng vị trí iloc|Mọi B, ValueError nếu n không khả thi|
|preprocessing.py · corrupt(y: array, rate: float, seed: int)|Nhãn 0/1, tỷ lệ → bản sao có lật nhãn|B5, ValueError nếu sai miền|
|preprocessing.py · transform(method: str, k: int, seed: int)|none, pca hoặc lda và số chiều → transformer chưa fit|Mọi B, KeyError nếu sai tên, ValueError nếu k sai|
|models/naive_bayes.py · gaussian_nb(seed: int)|Trả về GaussianNB, không dùng seed|B1–B3, B5|
|models/logistic_regression.py · logistic_regression(seed: int)|Trả về LogisticRegression|B1–B5|
|models/svm.py · linear_svm(seed: int), rbf_svm(seed: int)|Trả về LinearSVC hoặc SVC kernel RBF|B1–B3, B5 và RBF ở B4|
|models/tree.py · decision_tree(seed: int)|Trả về DecisionTreeClassifier|B1–B3, B5|
|models/ensemble.py · random_forest(seed: int), adaboost(seed: int)|Trả về RandomForestClassifier hoặc AdaBoostClassifier dùng stump|B1–B3, B5 và Forest ở B4|
|models/dummy.py · dummy(seed: int)|Trả về DummyClassifier most_frequent, không dùng seed|B1|
|models/dimensionality_reduction.py · build_reducer(method: str, k: int, seed: int)|pca hoặc lda → PCA hoặc CheckedLDA chưa fit|B4, ValueError nếu k < 1, KeyError nếu sai tên|
|models/dimensionality_reduction.py · CheckedLDA(n_components: int, solver="svd").transform(X)|Ma trận sau scale → ma trận tọa độ|B4, ValueError khi thiếu hạng|
|models/registry.py · build(name: str, seed: int, spaces: dict, method="none", k=0)|Tên model, lưới c["spaces"], phép chiếu → tuple Pipeline và dict tham số có prefix|Mọi B, KeyError nếu chưa đăng ký|
|benchmarks/*.py · conditions(name: str, n: int, c: dict)|Dataset và cỡ train mặc định → iterator dict thay đổi từng điều kiện|B1–B5, KeyError nếu thiếu mức|
|evaluation.py · evaluate(d: Split, row: dict, c: dict)|row chứa benchmark, seed, model, train_size, noise, method, components. Cập nhật row tại chỗ và trả dict mảng NPZ|Runner, ValueError nếu CV hoặc fit thất bại|
|evaluation.py · metrics(y, pred, scores, classes)|Ba vector nhãn thật, dự đoán, thứ tự lớp và ma trận scores n × K → dict metric|Mọi B, lỗi AUC ghi auc_error, sai kích thước nhãn gây ValueError|
|runner.py · run(c: dict, resume: Path hoặc None = None)|Cấu hình và thư mục có sẵn tùy chọn → Path run|Mọi B, ValueError nếu snapshot khác hoặc không có job, lỗi từng job lưu CSV|
|statistics.py · summarize(df: DataFrame)|Dòng thành công → thêm delta_f1, retention tại chỗ và trả bảng nhóm|Mọi B, KeyError nếu thiếu cột|
|statistics.py · paired(y, a, b, seed: int, reps: int)|Ba mảng nhãn nguyên cùng thứ tự → dict p, CI, difference và bất đồng|Cặp cùng test, yêu cầu mã lớp liên tiếp từ 0 và reps dương|
|statistics.py · holm(p: list[float])|Danh sách p hợp lệ → mảng p hiệu chỉnh|Theo nhóm, chỉ dùng giá trị trong [0,1]|
|statistics.py · comparisons(root: Path, df: DataFrame, reps: int)|Run và dòng hợp lệ → bảng kiểm định|ValueError nếu cặp khác partition|
|visualization.py · render(root: Path, df: DataFrame, summary: DataFrame, c: dict)|Bảng hợp lệ và tổng hợp → ghi hình, trả None|FileNotFoundError nếu thiếu artifacts|
|report.py · report(root: Path)|Thư mục run → bool mọi job thành công, ghi Markdown, bảng, hình|FileNotFoundError nếu thiếu CSV hoặc NPZ|
|cli.py · main()|Đọc argv → int 0 hoặc 1|argparse thoát 2 khi sai cú pháp|

```python
from mlbench.config import config
from mlbench.datasets import load
from mlbench.models import build
from mlbench.runner import run
from mlbench.report import report

c = config("smoke")
d = load("moons", 42, c)
pipe, grid = build("linear_svm", 42, c["spaces"])
print(d.X.shape, grid)
c.update(benchmarks=["decision_boundary"], models=["linear_svm"])
root = run(c)
assert report(root)
```

## Đọc và tái tạo kết quả

Mỗi results/RUN có config_snapshot.yaml gồm cả search spaces, environment.json, dataset_metadata.json, logs/run.log, jobs/*.json và predictions/*.npz. Dùng job nối CSV với tên file. Không đưa thư mục run lên Git.

* raw_metrics.csv có run_id, benchmark, dataset, model, seed, condition dạng train_size-method-components-noise, test_size, features_in/out, actual_noise, folds, candidates, best_params, cv_score, accuracy, macro_f1, roc_auc, auc_error, các thời gian giây, status và error. best_parameters.csv tách thông tin lựa chọn. Dùng JSON checkpoint nếu cần tham số có kiểu dữ liệu.
* NPZ có idx theo vị trí train trước lấy mẫu, train_y sau nhiễu, truth, pred, scores, classes. B3 lưu thêm points, a, b, region. B4 lưu variance cho PCA và projection cho k=2. Không cần tải model để vẽ lại.
* summary_metrics.csv ghi mean, std, count, min, max theo metric và rank. tables/valid.csv thêm delta_f1, retention. Bảng từng metric dùng mean ± SD. statistical_tests.csv có a, b, only_a, only_b, p, p_holm, difference, low, high. Ô khuyết không phải số 0.
* Từ gốc chạy `python -m mlbench report --run-dir results/20261222-204546-c1908e` hoặc thay bằng run của bạn. Lệnh đọc raw và NPZ, tạo lại summary, tables, statistical_tests, figures và report.md. Với run bị ngắt trước khi ghi raw, dùng run --resume trước. Đọc bằng `pandas.read_csv("results/20261222-204546-c1908e/summary_metrics.csv")`.

## Kết quả đã đo

261 job standard thành công, mỗi điều kiện có ba seed 42, 123, 666. Hai lần smoke 80 job mỗi lần chỉ để xác minh kỹ thuật, không gộp vào bảng. Phạm vi thực tế theo hậu tố run ID bên dưới. Bảng chi tiết do CSV sinh ở cuối tài liệu.

|RQ|Run|Macro-F1 trung bình và diễn giải|
|---|---|---|
|B1|204546-c1908e và 204736-012e29|Breast Cancer RBF 0,9842, Linear SVM 0,9780, Dummy 0,3871. Linear SVM dự đoán 114 mẫu khoảng 0,63 ms so với Forest 2,19 ms. Adult chỉ có Logistic 0,7797. Chưa xếp hạng Adult hay chạy B1 MNIST.|
|B2|204621-14d423|Breast Cancer 50 mẫu GNB 0,9319, Logistic 0,9748. 455 mẫu lần lượt 0,9406 và 0,9748. Không thấy lợi thế GNB tại 50 mẫu. Đường không đơn điệu, chưa chạy năm model còn lại hay hai bộ lớn.|
|B3|204546-c1908e|Đã chạy đủ 7 × 3. Linear/RBF trên Blobs 0,8927/0,8883, Moons 0,8653/0,9790, Circles 0,4970/0,9987. Kernel hữu ích nhất ở vòng đồng tâm.|
|B4|204622-d1af6c và 204747-e0e8cf|Breast Cancer Logistic PCA1 0,9246 dưới LDA1 0,9624. MNIST Logistic PCA9 0,7841 dưới LDA9 0,8506. PCA64 0,8988 gần gốc 0,9069. Chưa có RBF và Forest trên MNIST.|
|B5|204638-43fdeb|Breast Cancer 30% nhãn lật, Tree 0,7989 ± 0,1245, Forest 0,8566 ± 0,0292, AdaBoost 0,9346 ± 0,0082. Mức giảm trung bình tương ứng 0,1506, 0,1121, 0,0369. Dữ liệu này không ủng hộ giả thuyết AdaBoost suy giảm mạnh hơn Forest. Linear giảm 0,0187, RBF giảm 0,0469. Chưa có GNB, Logistic và Blobs trong standard B5.|

Ở B3, đường thẳng Logistic và Linear SVM không thể bao kín vòng trong. RBF kết hợp ảnh hưởng cục bộ để tạo miền kín. Cây đơn tạo bậc thang, Forest trung bình nhiều cách chia, AdaBoost cộng nhiều ngưỡng đơn. Trên Moons, F1 lần lượt 0,9750, 0,9787 và 0,9693 nên ensemble không luôn cải thiện. GNB đạt 0,9910 trên Circles, phù hợp với khả năng phân biệt theo phương sai, dù giả định mật độ Gaussian sai. Seed 42 trên Circles cho chênh lệch Linear trừ RBF −0,5020, CI bootstrap [−0,5326, −0,4720], McNemar sau Holm p < 0,001. Đây là so sánh có điều kiện trên đúng split đó.

Ở B4, LDA 2D MNIST có ngoại lệ rất xa. Hình giữ toàn cảnh và khung 1–99% từng trục. Tất cả mẫu vẫn tham gia đánh giá. Không diễn giải khoảng cách trên hình thành xác suất. Ở B5, AdaBoost tăng từ 0,9136 ở 20% lên 0,9346 ở 30%, nên cần nhiều seed hơn để xác định xu hướng. Chưa chạy standard toàn bộ hoặc extended do chi phí CV lặp trên MNIST và Adult. Các số thời gian là phép đo đơn mỗi fit, có tải nền khi tạo báo cáo.

## Kiểm thử và tái lập

Lần kiểm tra cuối bằng python -m pytest -q có 22 passed, 0 failed, 0 skipped. Trong đó tests/test_protocol.py có 20 ca về split, fixture Adult và MNIST sai kích thước, subset, lật nhãn, registry và lưới, projection, metric, Holm, bootstrap và aggregation. tests/test_benchmarks.py có 2 ca tích hợp cho smoke offline năm benchmark với ba model, resume không refit, report từ artifacts và lỗi LDA vượt giới hạn. CLI smoke riêng chạy đủ 80 job. Đã kiểm tra loader bằng hai archive thật, xem hình biên, learning curve, robustness, bar chart và PCA/LDA. Đã sửa hình LDA bị nén bởi ngoại lệ bằng khung zoom phụ. Thêm kiểm tra điểm số và đặc trưng train hữu hạn sau cảnh báo matmul. 35 cảnh báo pytest còn lại gồm deprecation và RuntimeWarning phép nhân ma trận. Không phát hiện NaN/Inf trong mảng đã lưu. Cần kiểm lại trên nền BLAS khác trước khi suy rộng.

Môi trường đo macOS arm64, 15 luồng logic theo os.cpu_count, n_jobs=1. Để lặp lại dùng cùng mã nguồn, dependencies, cache, config_snapshot.yaml và môi trường trong environment.json. Truyền snapshot qua --config với cùng --profile để tạo run mới. Đối chiếu seed, idx, train_y, truth và score ordering trước khi so sánh. Seed cố định không đảm bảo giống từng bit giữa hệ điều hành hoặc phần cứng. Run ID và thời gian luôn có thể khác.

### Giới hạn

Chỉ có ba nguồn thật. Tập con và ngân sách tuning giới hạn chất lượng ước lượng. GNB trên one-hot sai giả định Gaussian. Ba phân phối tổng hợp đơn giản chưa mô tả được mọi bài toán. Full SVD, kernel và nhiều lần CV tốn CPU và bộ nhớ. Test dùng lại giữa seed trên nguồn official, số dataset nhỏ, CI ghép cặp không đo bất định huấn luyện. Không kết luận một model tốt nhất phổ quát. Chưa chạy full standard, extended hay kiểm tra đa nền tảng.

## Tài liệu tham khảo

Đối chiếu thông tin thư mục và phần mô tả hoặc abstract công khai. Dự án vận dụng phương pháp, không tái lập nguyên bộ thí nghiệm của các bài báo.

1. M. Scholz và T. Wimmer (2021), [A comparison of classification methods across different data complexity scenarios and datasets](https://doi.org/10.1016/j.eswa.2020.114217), Expert Systems with Applications 168. Cơ sở phối hợp kịch bản tổng hợp và dữ liệu thật.
2. A. H. Alshammari, G. Bencsik và A. H. Ali (2026), [A Survey of Six Classical Classifiers, Including Algorithms, Methodological Characteristics, Foundational Variants, and Recent Advances](https://doi.org/10.3390/a19010037), Algorithms 19. Phân nhóm và giả định thuật toán.
3. R. Caruana và A. Niculescu-Mizil (2006), [An Empirical Comparison of Supervised Learning Algorithms](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml06.pdf), ICML. So sánh đa metric.
4. M. Fernández-Delgado, E. Cernadas, S. Barro và D. Amorim (2014), [Do we Need Hundreds of Classifiers to Solve Real World Classification Problems?](https://jmlr.org/papers/v15/delgado14a.html), JMLR 15. Bối cảnh benchmark đa dataset.
5. M. Wainberg, B. Alipanahi và B. J. Frey (2016), [Are Random Forests Truly the Best Classifiers?](https://www.jmlr.org/papers/v17/15-374.html), JMLR 17. Thận trọng khi xếp hạng.
6. J. Demšar (2006), [Statistical Comparisons of Classifiers over Multiple Data Sets](https://jmlr.org/papers/v7/demsar06a.html), JMLR 7. Đơn vị phân tích và so sánh nhiều mô hình.
7. Scikit-learn developers (bản 1.6, 2024), [User Guide](https://scikit-learn.org/1.6/user_guide.html) và [Common pitfalls](https://scikit-learn.org/1.6/common_pitfalls.html). Pipeline, model, bộ sinh dữ liệu và leakage.
8. W. Wolberg và cộng sự (1995), [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI. Dữ liệu nhị phân.
9. B. Becker và R. Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20), UCI. Bảng hỗn hợp.
10. Y. LeCun, L. Bottou, Y. Bengio và P. Haffner (1998), [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791), Proceedings of the IEEE. Bối cảnh MNIST. Bản dữ liệu dùng [Keras MNIST digits classification dataset](https://keras.io/2/api/datasets/mnist/) của Keras team, tra cứu 2026.

Tài liệu học tập bổ trợ ở thư mục cha, không phân phối trong dự án. Đã xem phần đầu slide SVM.pdf của Duc Dung Nguyen về maximum margin và phần mở đầu các trang cheatsheet_ml.pdf về Bayes, generative/discriminative, SVM và LDA. Không xác định năm phát hành.

## Tra cứu

[Kế hoạch](docs/PLAN.md) · [Lý thuyết](docs/THEORY.md) · [Dữ liệu](docs/DATASETS.md) · [Phương pháp](docs/METHODOLOGY.md) · [Thí nghiệm](docs/EXPERIMENTS.md) · [API](docs/API_REFERENCE.md) · [Kết quả](docs/RESULTS.md) · [Tham khảo](docs/REFERENCES.md) · [Đầu ra](results/README.md)
