# Kết quả thực nghiệm

## Nguồn số liệu

Bảng dưới đây lấy từ `results/standard-v2/` trước khi hợp nhất mã. Bản mới đo thời gian refit bằng `RandomizedSearchCV.refit_time_`, bao gồm toàn pipeline. Tốc độ phụ thuộc vào tải hệ thống và cách đo.

## Kiểm kê lịch sử

Đã đối chiếu 501 dòng trong 9 run ngày 22/12/2026. Mỗi dòng có JSON và NPZ tương ứng. Cột Dùng lại ghi số dòng đã chuyển sang báo cáo tổng hợp trước đây. Lần chạy chính thức mới huấn luyện lại đủ 150 điều kiện và thay thế báo cáo đó.

|Run|Đã có|Phạm vi đối chiếu|Dùng lại|
|---|---:|---|---:|
|20261222-204546-c1908e|87|B1 Breast Cancer, loại 66 dòng ngoài thiết kế|21|
|20261222-204621-14d423|30|B2 Breast Cancer, hai model × năm cỡ mẫu|30|
|20261222-204622-d1af6c|45|Giảm chiều trên bảng nhỏ, ngoài phạm vi|0|
|20261222-204638-43fdeb|75|B4 Breast Cancer, bốn model × năm mức|60|
|20261222-204727-c23abb|80|Smoke|0|
|20261222-204736-012e29|3|Nguồn dữ liệu ngoài phạm vi|0|
|20261222-204747-e0e8cf|21|B3 MNIST, Logistic Original và hai phép chiếu 9 chiều|9|
|20261222-204955-ebd9a6|80|Smoke|0|
|20261222-213753-297253|80|Smoke|0|

Đối chiếu profile, phiên bản thư viện, seed, metadata của split, chỉ số subset, nhãn thực tế và thứ tự lớp. Kiểm tra số fold, budget, search space, best params, CV score, số chiều và thời gian. Tính lại Accuracy, Macro-F1 và ROC-AUC từ dự đoán đã lưu. Không có dòng phù hợp nào buộc phải huấn luyện lại. Với Logistic B3, fit lại riêng phép chiếu trên train để lưu hai trục đầu cho hình.

|Trạng thái ban đầu|Số lượng|Cách xử lý|
|---|---:|---|
|Standard phù hợp|120 dòng, 102 điều kiện riêng|18 điểm Breast Cancer có mặt ở hai benchmark, nhất quán về Macro-F1|
|Standard ngoài thiết kế|141 dòng|Ngoài phạm vi báo cáo|
|Smoke|240 dòng|Không tính vào bất kỳ thống kê nghiên cứu nào|
|Chưa có, MNIST B1|15 điều kiện|Tree, Forest, AdaBoost, Dummy và Gaussian NB ở 5.000 mẫu, mỗi model ba seed|
|Chưa có, MNIST B2|24 điều kiện|NB và Logistic ở 100, 500, 1.000, 2.000 mẫu|
|Chưa có, MNIST B3|9 điều kiện|Linear SVM Original, PCA-9 và LDA-9|

B1 dùng chung Original của B3 cho hai classifier tuyến tính. B2 dùng chung điểm cuối với B1. Mỗi seed có cùng split, subset, nhãn, preprocessing, tìm kiếm và điều kiện trước khi dùng chung. Trong run hiện tại, trường reused_from chỉ tới checkpoint được dùng chung trong cùng lượt chạy.

## Standard · 180 dòng, 150 điều kiện riêng

Các bảng báo cáo mean ± SD mẫu của ba seed. Thời gian tính bằng giây cho toàn bộ refit hoặc một lượt predict toàn test, không gồm CV. Lần chạy standard thực hiện tuần tự trên macOS arm64 với n_jobs = 1. Thời gian đo phụ thuộc vào máy và tải hệ thống. Có cảnh báo số học trong phép nhân ma trận, đã kiểm tra tính hữu hạn của scores, projections và metrics.

### B1 · breast_cancer

| model               | Macro-F1          | Accuracy          | ROC-AUC           | Train (s)         | Predict (s)       |
|:--------------------|:------------------|:------------------|:------------------|:------------------|:------------------|
| linear_svm          | 0.97799 ± 0.01438 | 0.97953 ± 0.01340 | 0.99548 ± 0.00298 | 0.00222 ± 0.00048 | 0.00069 ± 0.00007 |
| logistic_regression | 0.97477 ± 0.00552 | 0.97661 ± 0.00506 | 0.99603 ± 0.00217 | 0.00225 ± 0.00013 | 0.00063 ± 0.00002 |
| adaboost            | 0.97148 ± 0.01676 | 0.97368 ± 0.01519 | 0.99272 ± 0.00835 | 0.08573 ± 0.02712 | 0.00369 ± 0.00057 |
| random_forest       | 0.96864 ± 0.01457 | 0.97076 ± 0.01340 | 0.99443 ± 0.00323 | 0.09379 ± 0.02571 | 0.00215 ± 0.00007 |
| decision_tree       | 0.94949 ± 0.01466 | 0.95322 ± 0.01340 | 0.95508 ± 0.01103 | 0.00388 ± 0.00070 | 0.00062 ± 0.00001 |
| gaussian_nb         | 0.94057 ± 0.01456 | 0.94444 ± 0.01340 | 0.98931 ± 0.00357 | 0.00165 ± 0.00002 | 0.00059 ± 0.00001 |
| dummy               | 0.38710 ± 0.00000 | 0.63158 ± 0.00000 | 0.50000 ± 0.00000 | 0.00160 ± 0.00003 | 0.00058 ± 0.00002 |

### B1 · mnist

| model               | Macro-F1          | Accuracy          | ROC-AUC           | Train (s)         | Predict (s)       |
|:--------------------|:------------------|:------------------|:------------------|:------------------|:------------------|
| random_forest       | 0.94132 ± 0.00404 | 0.94200 ± 0.00392 | 0.99622 ± 0.00063 | 0.91847 ± 0.26415 | 0.08571 ± 0.01468 |
| logistic_regression | 0.90694 ± 0.00186 | 0.90830 ± 0.00182 | 0.99132 ± 0.00050 | 0.25189 ± 0.01275 | 0.02759 ± 0.00130 |
| linear_svm          | 0.87988 ± 0.00093 | 0.88170 ± 0.00098 | 0.97561 ± 0.00125 | 9.95852 ± 0.35891 | 0.03077 ± 0.00338 |
| decision_tree       | 0.77423 ± 0.00896 | 0.77673 ± 0.00970 | 0.90638 ± 0.00059 | 0.37548 ± 0.04232 | 0.02999 ± 0.00112 |
| adaboost            | 0.71316 ± 0.01560 | 0.71117 ± 0.01552 | 0.94302 ± 0.00376 | 3.50594 ± 0.01239 | 0.32791 ± 0.00219 |
| gaussian_nb         | 0.56757 ± 0.02227 | 0.59453 ± 0.01272 | 0.92089 ± 0.00390 | 0.11786 ± 0.00539 | 0.08176 ± 0.01225 |
| dummy               | 0.02039 ± 0.00000 | 0.11350 ± 0.00000 | 0.50000 ± 0.00000 | 0.10765 ± 0.00126 | 0.02487 ± 0.00006 |

### B2 · breast_cancer

| model               |   Mẫu | Macro-F1          | Accuracy          | Train (s)         |
|:--------------------|------:|:------------------|:------------------|:------------------|
| logistic_regression |    50 | 0.97477 ± 0.01453 | 0.97661 ± 0.01340 | 0.00162 ± 0.00007 |
| gaussian_nb         |    50 | 0.93192 ± 0.00572 | 0.93567 ± 0.00506 | 0.00108 ± 0.00006 |
| logistic_regression |   100 | 0.97480 ± 0.00533 | 0.97661 ± 0.00506 | 0.00175 ± 0.00009 |
| gaussian_nb         |   100 | 0.94984 ± 0.01112 | 0.95322 ± 0.01013 | 0.00118 ± 0.00008 |
| logistic_regression |   200 | 0.98428 ± 0.00541 | 0.98538 ± 0.00506 | 0.00180 ± 0.00004 |
| gaussian_nb         |   200 | 0.94360 ± 0.01646 | 0.94737 ± 0.01519 | 0.00129 ± 0.00016 |
| logistic_regression |   300 | 0.97490 ± 0.01436 | 0.97661 ± 0.01340 | 0.00217 ± 0.00022 |
| gaussian_nb         |   300 | 0.94342 ± 0.00971 | 0.94737 ± 0.00877 | 0.00140 ± 0.00011 |
| logistic_regression |   455 | 0.97477 ± 0.00552 | 0.97661 ± 0.00506 | 0.00225 ± 0.00013 |
| gaussian_nb         |   455 | 0.94057 ± 0.01456 | 0.94444 ± 0.01340 | 0.00165 ± 0.00002 |

### B2 · mnist

| model               |   Mẫu | Macro-F1          | Accuracy          | Train (s)         |
|:--------------------|------:|:------------------|:------------------|:------------------|
| logistic_regression |   100 | 0.71261 ± 0.00775 | 0.71937 ± 0.00718 | 0.01166 ± 0.00202 |
| gaussian_nb         |   100 | 0.52481 ± 0.04295 | 0.52423 ± 0.03700 | 0.00525 ± 0.00008 |
| logistic_regression |   500 | 0.84813 ± 0.01261 | 0.85060 ± 0.01280 | 0.02409 ± 0.00504 |
| gaussian_nb         |   500 | 0.59730 ± 0.00488 | 0.60120 ± 0.00147 | 0.01275 ± 0.00016 |
| logistic_regression |  1000 | 0.87426 ± 0.00471 | 0.87603 ± 0.00450 | 0.04781 ± 0.00426 |
| gaussian_nb         |  1000 | 0.60853 ± 0.05584 | 0.62187 ± 0.04843 | 0.02272 ± 0.00105 |
| logistic_regression |  2000 | 0.88796 ± 0.00773 | 0.88980 ± 0.00724 | 0.08953 ± 0.01083 |
| gaussian_nb         |  2000 | 0.60282 ± 0.01923 | 0.62010 ± 0.01603 | 0.04718 ± 0.00239 |
| logistic_regression |  5000 | 0.90694 ± 0.00186 | 0.90830 ± 0.00182 | 0.25189 ± 0.01275 |
| gaussian_nb         |  5000 | 0.56757 ± 0.02227 | 0.59453 ± 0.01272 | 0.11786 ± 0.00539 |

### B3 · mnist

| model               | Đặc trưng   | Macro-F1          | Accuracy          | Train (s)         | Predict (s)       |
|:--------------------|:------------|:------------------|:------------------|:------------------|:------------------|
| logistic_regression | Original    | 0.90694 ± 0.00186 | 0.90830 ± 0.00182 | 0.25189 ± 0.01275 | 0.02759 ± 0.00130 |
| linear_svm          | Original    | 0.87988 ± 0.00093 | 0.88170 ± 0.00098 | 9.95852 ± 0.35891 | 0.03077 ± 0.00338 |
| logistic_regression | LDA-9       | 0.85059 ± 0.00166 | 0.85263 ± 0.00178 | 0.29159 ± 0.00205 | 0.02894 ± 0.00033 |
| linear_svm          | LDA-9       | 0.83677 ± 0.00330 | 0.83933 ± 0.00323 | 0.28848 ± 0.00308 | 0.02894 ± 0.00059 |
| logistic_regression | PCA-9       | 0.78412 ± 0.00175 | 0.78733 ± 0.00207 | 0.28145 ± 0.00234 | 0.02754 ± 0.00011 |
| linear_svm          | PCA-9       | 0.73836 ± 0.00159 | 0.74877 ± 0.00250 | 0.26063 ± 0.00141 | 0.02860 ± 0.00174 |

### B4 · breast_cancer

| model         | Nhiễu   | Macro-F1          | Accuracy          | ΔF1                |
|:--------------|:--------|:------------------|:------------------|:-------------------|
| linear_svm    | 0%      | 0.97799 ± 0.01438 | 0.97953 ± 0.01340 | 0.00000 ± 0.00000  |
| adaboost      | 0%      | 0.97148 ± 0.01676 | 0.97368 ± 0.01519 | 0.00000 ± 0.00000  |
| random_forest | 0%      | 0.96864 ± 0.01457 | 0.97076 ± 0.01340 | 0.00000 ± 0.00000  |
| decision_tree | 0%      | 0.94949 ± 0.01466 | 0.95322 ± 0.01340 | 0.00000 ± 0.00000  |
| random_forest | 5%      | 0.97174 ± 0.02495 | 0.97368 ± 0.02321 | -0.00311 ± 0.01410 |
| adaboost      | 5%      | 0.95581 ± 0.01456 | 0.95906 ± 0.01340 | 0.01566 ± 0.01157  |
| linear_svm    | 5%      | 0.94967 ± 0.03916 | 0.95322 ± 0.03652 | 0.02832 ± 0.04105  |
| decision_tree | 5%      | 0.92095 ± 0.03189 | 0.92690 ± 0.02820 | 0.02854 ± 0.02029  |
| linear_svm    | 10%     | 0.95898 ± 0.00508 | 0.96199 ± 0.00506 | 0.01902 ± 0.00971  |
| random_forest | 10%     | 0.94426 ± 0.01640 | 0.94737 ± 0.01519 | 0.02438 ± 0.00536  |
| adaboost      | 10%     | 0.93039 ± 0.01595 | 0.93567 ± 0.01340 | 0.04109 ± 0.02549  |
| decision_tree | 10%     | 0.91629 ± 0.05154 | 0.92105 ± 0.04884 | 0.03320 ± 0.04174  |
| linear_svm    | 20%     | 0.95298 ± 0.01614 | 0.95614 ± 0.01519 | 0.02501 ± 0.02357  |
| random_forest | 20%     | 0.93789 ± 0.02706 | 0.94152 ± 0.02532 | 0.03074 ± 0.01409  |
| adaboost      | 20%     | 0.91359 ± 0.00540 | 0.91813 ± 0.00506 | 0.05789 ± 0.01150  |
| decision_tree | 20%     | 0.91007 ± 0.01341 | 0.91520 ± 0.01340 | 0.03942 ± 0.02005  |
| linear_svm    | 30%     | 0.95929 ± 0.01404 | 0.96199 ± 0.01340 | 0.01870 ± 0.01858  |
| adaboost      | 30%     | 0.93459 ± 0.00815 | 0.93860 ± 0.00877 | 0.03688 ± 0.02423  |
| random_forest | 30%     | 0.85657 ± 0.02924 | 0.86257 ± 0.03081 | 0.11207 ± 0.01574  |
| decision_tree | 30%     | 0.79892 ± 0.12451 | 0.81871 ± 0.10968 | 0.15057 ± 0.13738  |

## Diễn giải

**B1.** Trên Breast Cancer, Linear SVM hơn Logistic 0,00322 Macro-F1, nhỏ so với SD của SVM. Cả hai ensemble vượt Tree. Trên MNIST, Forest hơn Tree 0,16709 nhưng AdaBoost dùng stump thấp hơn Tree 0,06107. Logistic kém Forest 0,03438 nhưng refit khoảng 0.252 s so với 0.918 s và predict 10.000 ảnh khoảng 0.028 s so với 0.086 s. Gaussian NB fit nhanh, song Macro-F1 thấp hơn cả hai mô hình tuyến tính trên cả hai nguồn.

**B2.** Không quan sát được lợi thế ít mẫu của NB ngay cả ở điểm đầu. Logistic tăng 0,19433 trên MNIST từ 100 đến 5.000 mẫu. NB đạt trung bình cao nhất ở 1.000 rồi giảm, nên thêm mẫu không đảm bảo điểm tăng. Các pixel gần nhau thường tương quan và có nhiều giá trị 0, gây khó cho giả định Gaussian độc lập theo lớp. Logistic học xác suất có điều kiện trực tiếp. Đây là cách giải thích khả dĩ, thí nghiệm không cô lập tác động của từng giả định. Trên Breast Cancer, Logistic đã đạt 0,97477 ở 50 mẫu và không tăng đều sau đó.

**B3.** Ở seed 42, chín trục PCA giữ 28,69% phương sai sau chuẩn hóa. LDA dùng nhãn để ưu tiên các hướng phân tách lớp và đạt cao hơn PCA 0,06647 với Logistic, 0,09841 với Linear SVM. Cả hai đều thấp hơn Original. Với LDA, thời gian refit SVM đổi từ 9.959 s thành 0.288 s. Với Logistic, thời gian đổi từ 0.252 s thành 0.292 s bao gồm fit phép chiếu. Inference vẫn phải biến đổi ảnh gốc. Hình 2D có cả toàn cảnh và vùng percentile 1–99% để thấy cụm khi có ngoại lệ.

**B4.** Tại 30% yêu cầu, lật 136/455 nhãn (29,89%). Linear SVM mất ít nhất, phù hợp với khả năng cho phép vi phạm margin và điều chỉnh C. Không có thí nghiệm hard margin riêng để suy ra quan hệ nhân quả. Tree mất nhiều nhất và dao động lớn giữa các seed. Forest giảm ít hơn Tree nhưng nhiều hơn AdaBoost ở 30%. Ở 20%, AdaBoost lại thấp hơn Forest về Macro-F1. Giả thuyết boosting luôn nhạy hơn bagging không được ủng hộ. Mask lồng nhau không buộc đường điểm giảm đơn điệu vì mô hình được chọn lại từng mức.

[Tổng quan, cấu hình và cách đo](../README.md) · [Cơ sở lý thuyết](THEORY.md)
