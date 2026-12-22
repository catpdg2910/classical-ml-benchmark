## Đọc và tái tạo kết quả

Mỗi results/RUN có config_snapshot.yaml gồm cả search spaces, environment.json, dataset_metadata.json, logs/run.log, jobs/*.json và predictions/*.npz. Dùng job nối CSV với tên file. Không đưa thư mục run lên Git.

* raw_metrics.csv có run_id, benchmark, dataset, model, seed, condition dạng train_size-method-components-noise, test_size, features_in/out, actual_noise, folds, candidates, best_params, cv_score, accuracy, macro_f1, roc_auc, auc_error, các thời gian giây, status và error. best_parameters.csv tách thông tin lựa chọn. Dùng JSON checkpoint nếu cần tham số có kiểu dữ liệu.
* NPZ có idx theo vị trí train trước lấy mẫu, train_y sau nhiễu, truth, pred, scores, classes. B3 lưu thêm points, a, b, region. B4 lưu variance cho PCA và projection cho k=2. Không cần tải model để vẽ lại.
* summary_metrics.csv ghi mean, std, count, min, max theo metric và rank. tables/valid.csv thêm delta_f1, retention. Bảng từng metric dùng mean ± SD. statistical_tests.csv có a, b, only_a, only_b, p, p_holm, difference, low, high. Ô khuyết không phải số 0.
* Từ gốc chạy `python -m mlbench report --run-dir results/20261222-204546-c1908e` hoặc thay bằng run của bạn. Lệnh đọc raw và NPZ, tạo lại summary, tables, statistical_tests, figures và report.md. Với run bị ngắt trước khi ghi raw, dùng run --resume trước. Đọc bằng `pandas.read_csv("results/20261222-204546-c1908e/summary_metrics.csv")`.

Xem [phương pháp](../docs/METHODOLOGY.md) và [README](../README.md).
