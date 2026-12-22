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

[README](../README.md) · [Kết quả](RESULTS.md) · [Nguồn](REFERENCES.md)
