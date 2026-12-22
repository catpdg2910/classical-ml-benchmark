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

### 20261222-204546-c1908e 

| benchmark         | dataset       | model               | condition    |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:------------------|:--------------|:--------------------|:-------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| decision_boundary | blobs         | adaboost            | 500-none-0-0 |         0.89123 |        0.01263 |         0.89133 |        0.95430 |           0.02689 |            0.00370 |
| decision_boundary | blobs         | decision_tree       | 500-none-0-0 |         0.88352 |        0.01130 |         0.88367 |        0.94420 |           0.00136 |            0.00067 |
| decision_boundary | blobs         | gaussian_nb         | 500-none-0-0 |         0.89565 |        0.01445 |         0.89567 |        0.96207 |           0.00103 |            0.00061 |
| decision_boundary | blobs         | linear_svm          | 500-none-0-0 |         0.89265 |        0.01449 |         0.89267 |        0.96145 |           0.00165 |            0.00073 |
| decision_boundary | blobs         | logistic_regression | 500-none-0-0 |         0.89365 |        0.01446 |         0.89367 |        0.96147 |           0.00143 |            0.00070 |
| decision_boundary | blobs         | random_forest       | 500-none-0-0 |         0.88729 |        0.00762 |         0.88733 |        0.94902 |           0.01852 |            0.00271 |
| decision_boundary | blobs         | rbf_svm             | 500-none-0-0 |         0.88830 |        0.01305 |         0.88833 |        0.95260 |           0.00245 |            0.00404 |
| decision_boundary | circles       | adaboost            | 500-none-0-0 |         0.98533 |        0.00252 |         0.98533 |        0.99152 |           0.03047 |            0.00412 |
| decision_boundary | circles       | decision_tree       | 500-none-0-0 |         0.98200 |        0.00529 |         0.98200 |        0.98931 |           0.00123 |            0.00056 |
| decision_boundary | circles       | gaussian_nb         | 500-none-0-0 |         0.99100 |        0.00200 |         0.99100 |        0.99999 |           0.00102 |            0.00065 |
| decision_boundary | circles       | linear_svm          | 500-none-0-0 |         0.49699 |        0.00098 |         0.49700 |        0.49836 |           0.00119 |            0.00072 |
| decision_boundary | circles       | logistic_regression | 500-none-0-0 |         0.49665 |        0.00151 |         0.49667 |        0.49833 |           0.00147 |            0.00071 |
| decision_boundary | circles       | random_forest       | 500-none-0-0 |         0.99000 |        0.00265 |         0.99000 |        0.99926 |           0.02326 |            0.00257 |
| decision_boundary | circles       | rbf_svm             | 500-none-0-0 |         0.99867 |        0.00058 |         0.99867 |        1.00000 |           0.00173 |            0.00237 |
| decision_boundary | moons         | adaboost            | 500-none-0-0 |         0.96933 |        0.00924 |         0.96933 |        0.99384 |           0.02976 |            0.00404 |
| decision_boundary | moons         | decision_tree       | 500-none-0-0 |         0.97500 |        0.00300 |         0.97500 |        0.98086 |           0.00137 |            0.00061 |
| decision_boundary | moons         | gaussian_nb         | 500-none-0-0 |         0.86433 |        0.00709 |         0.86433 |        0.95246 |           0.00104 |            0.00059 |
| decision_boundary | moons         | linear_svm          | 500-none-0-0 |         0.86533 |        0.00513 |         0.86533 |        0.95267 |           0.00126 |            0.00064 |
| decision_boundary | moons         | logistic_regression | 500-none-0-0 |         0.86599 |        0.00500 |         0.86600 |        0.95254 |           0.00144 |            0.00066 |
| decision_boundary | moons         | random_forest       | 500-none-0-0 |         0.97867 |        0.00404 |         0.97867 |        0.99381 |           0.02266 |            0.00295 |
| decision_boundary | moons         | rbf_svm             | 500-none-0-0 |         0.97900 |        0.00557 |         0.97900 |        0.99734 |           0.00154 |            0.00145 |
| overall           | breast_cancer | adaboost            | 455-none-0-0 |         0.97148 |        0.01676 |         0.97368 |        0.99272 |           0.10289 |            0.00380 |
| overall           | breast_cancer | decision_tree       | 455-none-0-0 |         0.94949 |        0.01466 |         0.95322 |        0.95508 |           0.00414 |            0.00071 |
| overall           | breast_cancer | dummy               | 455-none-0-0 |         0.38710 |        0.00000 |         0.63158 |        0.50000 |           0.00171 |            0.00066 |
| overall           | breast_cancer | gaussian_nb         | 455-none-0-0 |         0.94057 |        0.01456 |         0.94444 |        0.98931 |           0.00160 |            0.00061 |
| overall           | breast_cancer | linear_svm          | 455-none-0-0 |         0.97799 |        0.01438 |         0.97953 |        0.99548 |           0.00192 |            0.00062 |
| overall           | breast_cancer | logistic_regression | 455-none-0-0 |         0.97477 |        0.00552 |         0.97661 |        0.99603 |           0.00243 |            0.00066 |
| overall           | breast_cancer | random_forest       | 455-none-0-0 |         0.96864 |        0.01457 |         0.97076 |        0.99443 |           0.09037 |            0.00219 |
| overall           | breast_cancer | rbf_svm             | 455-none-0-0 |         0.98421 |        0.00547 |         0.98538 |        0.99802 |           0.00256 |            0.00080 |

### 20261222-204621-14d423 

| benchmark         | dataset       | model               | condition    |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:------------------|:--------------|:--------------------|:-------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| sample_efficiency | breast_cancer | gaussian_nb         | 100-none-0-0 |         0.94984 |        0.01112 |         0.95322 |        0.98490 |           0.00115 |            0.00058 |
| sample_efficiency | breast_cancer | logistic_regression | 100-none-0-0 |         0.97480 |        0.00533 |         0.97661 |        0.99603 |           0.00173 |            0.00066 |
| sample_efficiency | breast_cancer | gaussian_nb         | 200-none-0-0 |         0.94360 |        0.01646 |         0.94737 |        0.99085 |           0.00137 |            0.00061 |
| sample_efficiency | breast_cancer | logistic_regression | 200-none-0-0 |         0.98428 |        0.00541 |         0.98538 |        0.99713 |           0.00188 |            0.00065 |
| sample_efficiency | breast_cancer | gaussian_nb         | 300-none-0-0 |         0.94342 |        0.00971 |         0.94737 |        0.99008 |           0.00156 |            0.00063 |
| sample_efficiency | breast_cancer | logistic_regression | 300-none-0-0 |         0.97490 |        0.01436 |         0.97661 |        0.99482 |           0.00216 |            0.00064 |
| sample_efficiency | breast_cancer | gaussian_nb         | 455-none-0-0 |         0.94057 |        0.01456 |         0.94444 |        0.98931 |           0.00162 |            0.00057 |
| sample_efficiency | breast_cancer | logistic_regression | 455-none-0-0 |         0.97477 |        0.00552 |         0.97661 |        0.99603 |           0.00228 |            0.00060 |
| sample_efficiency | breast_cancer | gaussian_nb         | 50-none-0-0  |         0.93192 |        0.00572 |         0.93567 |        0.98291 |           0.00116 |            0.00066 |
| sample_efficiency | breast_cancer | logistic_regression | 50-none-0-0  |         0.97477 |        0.01453 |         0.97661 |        0.99559 |           0.00174 |            0.00066 |

### 20261222-204622-d1af6c 

| benchmark                | dataset       | model               | condition    |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:-------------------------|:--------------|:--------------------|:-------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| dimensionality_reduction | breast_cancer | logistic_regression | 455-lda-1-0  |         0.96236 |        0.02473 |         0.96491 |        0.99416 |           0.00267 |            0.00093 |
| dimensionality_reduction | breast_cancer | random_forest       | 455-lda-1-0  |         0.94399 |        0.01618 |         0.94737 |        0.98187 |           0.03218 |            0.00235 |
| dimensionality_reduction | breast_cancer | rbf_svm             | 455-lda-1-0  |         0.96214 |        0.00961 |         0.96491 |        0.99151 |           0.00282 |            0.00101 |
| dimensionality_reduction | breast_cancer | logistic_regression | 455-none-0-0 |         0.97477 |        0.00552 |         0.97661 |        0.99603 |           0.00223 |            0.00067 |
| dimensionality_reduction | breast_cancer | random_forest       | 455-none-0-0 |         0.96864 |        0.01457 |         0.97076 |        0.99443 |           0.09411 |            0.00250 |
| dimensionality_reduction | breast_cancer | rbf_svm             | 455-none-0-0 |         0.98421 |        0.00547 |         0.98538 |        0.99802 |           0.00217 |            0.00084 |
| dimensionality_reduction | breast_cancer | logistic_regression | 455-pca-1-0  |         0.92460 |        0.01885 |         0.92982 |        0.97498 |           0.00251 |            0.00086 |
| dimensionality_reduction | breast_cancer | random_forest       | 455-pca-1-0  |         0.87185 |        0.00976 |         0.88012 |        0.95662 |           0.02319 |            0.00208 |
| dimensionality_reduction | breast_cancer | rbf_svm             | 455-pca-1-0  |         0.90980 |        0.03442 |         0.91520 |        0.96914 |           0.00311 |            0.00115 |
| dimensionality_reduction | breast_cancer | logistic_regression | 455-pca-10-0 |         0.98431 |        0.01078 |         0.98538 |        0.99658 |           0.00268 |            0.00093 |
| dimensionality_reduction | breast_cancer | random_forest       | 455-pca-10-0 |         0.95030 |        0.03710 |         0.95322 |        0.99289 |           0.03457 |            0.00217 |
| dimensionality_reduction | breast_cancer | rbf_svm             | 455-pca-10-0 |         0.98118 |        0.00933 |         0.98246 |        0.99769 |           0.00265 |            0.00112 |
| dimensionality_reduction | breast_cancer | logistic_regression | 455-pca-5-0  |         0.96567 |        0.01934 |         0.96784 |        0.99372 |           0.00261 |            0.00086 |
| dimensionality_reduction | breast_cancer | random_forest       | 455-pca-5-0  |         0.95329 |        0.04808 |         0.95614 |        0.99410 |           0.03565 |            0.00247 |
| dimensionality_reduction | breast_cancer | rbf_svm             | 455-pca-5-0  |         0.96888 |        0.02975 |         0.97076 |        0.99603 |           0.00259 |            0.00103 |

### 20261222-204638-43fdeb 

| benchmark   | dataset       | model         | condition       |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:------------|:--------------|:--------------|:----------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| label_noise | breast_cancer | adaboost      | 455-none-0-0    |         0.97148 |        0.01676 |         0.97368 |        0.99272 |           0.08641 |            0.00353 |
| label_noise | breast_cancer | decision_tree | 455-none-0-0    |         0.94949 |        0.01466 |         0.95322 |        0.95508 |           0.00421 |            0.00082 |
| label_noise | breast_cancer | linear_svm    | 455-none-0-0    |         0.97799 |        0.01438 |         0.97953 |        0.99548 |           0.00193 |            0.00066 |
| label_noise | breast_cancer | random_forest | 455-none-0-0    |         0.96864 |        0.01457 |         0.97076 |        0.99443 |           0.09438 |            0.00223 |
| label_noise | breast_cancer | rbf_svm       | 455-none-0-0    |         0.98421 |        0.00547 |         0.98538 |        0.99802 |           0.00224 |            0.00082 |
| label_noise | breast_cancer | adaboost      | 455-none-0-0.05 |         0.95581 |        0.01456 |         0.95906 |        0.98969 |           0.08767 |            0.00359 |
| label_noise | breast_cancer | decision_tree | 455-none-0-0.05 |         0.92095 |        0.03189 |         0.92690 |        0.95095 |           0.00372 |            0.00072 |
| label_noise | breast_cancer | linear_svm    | 455-none-0-0.05 |         0.94967 |        0.03916 |         0.95322 |        0.99162 |           0.00210 |            0.00062 |
| label_noise | breast_cancer | random_forest | 455-none-0-0.05 |         0.97174 |        0.02495 |         0.97368 |        0.99460 |           0.09481 |            0.00249 |
| label_noise | breast_cancer | rbf_svm       | 455-none-0-0.05 |         0.98118 |        0.00933 |         0.98246 |        0.99769 |           0.00272 |            0.00110 |
| label_noise | breast_cancer | adaboost      | 455-none-0-0.1  |         0.93039 |        0.01595 |         0.93567 |        0.98754 |           0.06095 |            0.00276 |
| label_noise | breast_cancer | decision_tree | 455-none-0-0.1  |         0.91629 |        0.05154 |         0.92105 |        0.95828 |           0.00374 |            0.00068 |
| label_noise | breast_cancer | linear_svm    | 455-none-0-0.1  |         0.95898 |        0.00508 |         0.96199 |        0.99592 |           0.00222 |            0.00072 |
| label_noise | breast_cancer | random_forest | 455-none-0-0.1  |         0.94426 |        0.01640 |         0.94737 |        0.99069 |           0.04822 |            0.00197 |
| label_noise | breast_cancer | rbf_svm       | 455-none-0-0.1  |         0.97474 |        0.01111 |         0.97661 |        0.99735 |           0.00289 |            0.00122 |
| label_noise | breast_cancer | adaboost      | 455-none-0-0.2  |         0.91359 |        0.00540 |         0.91813 |        0.97806 |           0.04608 |            0.00222 |
| label_noise | breast_cancer | decision_tree | 455-none-0-0.2  |         0.91007 |        0.01341 |         0.91520 |        0.91898 |           0.00367 |            0.00067 |
| label_noise | breast_cancer | linear_svm    | 455-none-0-0.2  |         0.95298 |        0.01614 |         0.95614 |        0.99284 |           0.00208 |            0.00072 |
| label_noise | breast_cancer | random_forest | 455-none-0-0.2  |         0.93789 |        0.02706 |         0.94152 |        0.98600 |           0.07139 |            0.00242 |
| label_noise | breast_cancer | rbf_svm       | 455-none-0-0.2  |         0.96530 |        0.01439 |         0.96784 |        0.99515 |           0.00326 |            0.00141 |
| label_noise | breast_cancer | adaboost      | 455-none-0-0.3  |         0.93459 |        0.00815 |         0.93860 |        0.97955 |           0.04564 |            0.00224 |
| label_noise | breast_cancer | decision_tree | 455-none-0-0.3  |         0.79892 |        0.12451 |         0.81871 |        0.85990 |           0.00368 |            0.00066 |
| label_noise | breast_cancer | linear_svm    | 455-none-0-0.3  |         0.95929 |        0.01404 |         0.96199 |        0.98854 |           0.00199 |            0.00071 |
| label_noise | breast_cancer | random_forest | 455-none-0-0.3  |         0.85657 |        0.02924 |         0.86257 |        0.94770 |           0.12139 |            0.00231 |
| label_noise | breast_cancer | rbf_svm       | 455-none-0-0.3  |         0.93729 |        0.01877 |         0.94152 |        0.98942 |           0.00397 |            0.00173 |

### 20261222-204736-012e29 

| benchmark   | dataset   | model               | condition     |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:------------|:----------|:--------------------|:--------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| overall     | adult     | logistic_regression | 5000-none-0-0 |         0.77974 |        0.00219 |         0.85128 |        0.90188 |           0.01642 |            0.01508 |

### 20261222-204747-e0e8cf 

| benchmark                | dataset   | model               | condition     |   macro_f1_mean |   macro_f1_std |   accuracy_mean |   roc_auc_mean |   training_s_mean |   inference_s_mean |
|:-------------------------|:----------|:--------------------|:--------------|----------------:|---------------:|----------------:|---------------:|------------------:|-------------------:|
| dimensionality_reduction | mnist     | logistic_regression | 5000-lda-2-0  |         0.49907 |        0.03193 |         0.52237 |        0.89605 |           0.30518 |            0.02971 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-lda-9-0  |         0.85059 |        0.00166 |         0.85263 |        0.97659 |           0.30618 |            0.03184 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-none-0-0 |         0.90694 |        0.00186 |         0.90830 |        0.99132 |           0.26190 |            0.03274 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-pca-2-0  |         0.29627 |        0.01003 |         0.34113 |        0.78058 |           0.27787 |            0.02901 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-pca-32-0 |         0.88299 |        0.00313 |         0.88483 |        0.98763 |           0.29682 |            0.02929 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-pca-64-0 |         0.89880 |        0.00093 |         0.90030 |        0.98943 |           0.29275 |            0.03014 |
| dimensionality_reduction | mnist     | logistic_regression | 5000-pca-9-0  |         0.78412 |        0.00175 |         0.78733 |        0.97198 |           0.30032 |            0.03310 |

[README](../README.md) · [Kết quả](RESULTS.md) · [Nguồn](REFERENCES.md)
