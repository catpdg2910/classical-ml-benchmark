# Review nghiên cứu và kỹ thuật · Classical Machine Learning: A Survey and Benchmark

**Ngày 23/12/2026** · Nhánh `main` · Commit `c530f184cabb38b50b960813cc9af976bdd9b80c` · Chỉ đánh giá

Trong báo cáo, WDBC là Breast Cancer Wisconsin Diagnostic, GNB là Gaussian Naive Bayes, LR là Logistic Regression. Đường dẫn và số dòng tham chiếu tới commit trên, trừ những chỗ ghi rõ mã commit khác.

[Đánh giá chung](#a-executive-summary) · [Điểm](#b-project-scorecard) · [Phát hiện](#c-detailed-findings) · [B1–B4](#d-benchmark-by-benchmark-assessment) · [Thiết kế](#e-recommended-experimental-design) · [Tổ chức mã](#f-suggested-repository-improvements) · [Lộ trình](#g-implementation-roadmap) · [Ưu tiên](#h-top-10-highest-impact-improvements) · [Bảo vệ](#i-potential-oral-defense-questions)

## A. Executive Summary

**7,5/10 · Có thể viết phần khảo sát và phương pháp. Cần hoàn thiện bằng chứng trước khi bảo vệ các kết quả định lượng như kết quả của phiên bản hiện tại.** Chưa tìm thấy P0 trong cấu hình mặc định. Ba vấn đề P1 là nguồn gốc kết quả, kiểm soát cảnh báo số học và giới hạn suy luận từ ba seed phụ thuộc. Không có bằng chứng trực tiếp về leakage từ test vào CV, sai dấu ΔF1 hay đếm trùng seed khi chạy chung.

Điểm mạnh nhất là một câu chuyện thực nghiệm có thể kiểm chứng. B1 lập mốc so sánh các pipeline. B2 thay lượng dữ liệu, B3 thay biểu diễn, B4 thay chất lượng nhãn. Các phép biến đổi nằm trong CV, các mô hình so sánh nhận cùng dữ liệu trong mỗi điều kiện và có thể truy ngược đến dự đoán nếu giữ các tệp đầu ra. Đóng góp học thuật phù hợp với đồ án là phân tích **khi nào thứ hạng và chi phí thay đổi**, cùng những phản ví dụ cho trực giác đơn giản về ít mẫu và boosting.

Sáu lựa chọn bao phủ mô hình sinh, xác suất có điều kiện, margin, phân hoạch theo trục, trung bình hóa và học tuần tự. Logistic và Linear SVM cùng tuyến tính nhưng cho đối chứng hữu ích về loss, multiclass và chi phí. Chưa khảo sát phương pháp cục bộ hay kernel phi tuyến. Chỉ cần ghi ranh giới đó. Hai case study đủ cho bốn câu hỏi đã giới hạn, quá ít để suy ra quy luật trên quần thể dataset. Từ WDBC sang MNIST, loại đặc trưng, số lớp, mức mất cân bằng, kích thước, độ khó và chính sách chia test cùng đổi (`README.md:5–14,31–44`).

**Trước lần chạy chính thức**, chốt câu hỏi, cặp so sánh và cách đọc thời gian, ghi cấu hình thực đã dùng, ID mẫu, phiên bản, cảnh báo và danh tính những lần fit dùng chung. Kiểm tra LDA trên validation, kiểm tra đủ số dòng và ghép cặp bằng test nhỏ. Nếu cần chứng minh số liệu của commit mới, chạy đồng bộ B1–B4 sau khi khóa giao thức. Có thể tiếp tục trích các bảng cũ với nhãn lịch sử rõ ràng.

### Phạm vi và mức xác minh

- Đã đọc cả 13 tệp được theo dõi ở HEAD, kiểm tra tệp cục bộ và lịch sử Git liên quan. Không tìm thấy `results/standard-v2/`, `latest/`, raw CSV, JSON từng job, NPZ hay hình thực nghiệm gốc. `.gitignore:5–6` bỏ qua thư mục con dữ liệu và kết quả. `README.md:162` và `docs/RESULTS.md:5` xác định nguồn bảng là lần chạy trước khi đơn giản hóa mã.
- **Đối chiếu trực tiếp** gồm phép tính từ bảng đã làm tròn, mã nguồn và tài liệu phiên bản 1.6.1. **Kiểm thử nhẹ** gồm dữ liệu thật cho split, mask, PCA và LDA, cùng dữ liệu tổng hợp cho pipeline và biểu đồ. Không chạy lại bộ benchmark thật. Không sửa dữ liệu, cấu hình, source hay tài liệu sẵn có.
- **Chưa xác minh** gồm mọi dự đoán lịch sử, từng best parameter, p-value và CI cũ, tốc độ cũ, khả năng tái lập trọn bộ trên máy khác. Mọi số đo hiệu năng trong phần D đều là số lịch sử. Các số kiểm tra tại C được ghi riêng.

## B. Project Scorecard

Thang điểm áp dụng cho đồ án đại học. 9–10 cần bằng chứng kiểm toán và khả năng tái tạo mạnh, 7–8,5 có nền tảng đúng với khoảng trống cụ thể, 5–6,5 còn thiếu bằng chứng quan trọng, dưới 5 cần sửa nền tảng. Các tiêu chí có trọng số bằng nhau. Đây là nhận định của reviewer, không phải ước lượng thống kê.

| Category | Score | Justification |
|---|---:|---|
| Research Direction | 8,5 | Bốn câu hỏi liên kết, có đối chứng rõ. Cần lượng hóa trước mức tăng, suy giảm và chi phí quan tâm. |
| Theoretical Correctness | 8,0 | Công thức chính đúng. Cần điều kiện của cặp NB–Logistic, dual và intercept của SVM, ngưỡng SAMME, giới hạn hạng. |
| Experimental Design | 7,5 | Chia test và lồng subset tốt. Khó tách fold, mask, tuning và thang đo sau chiếu. |
| Data Processing | 8,5 | Checksum, stratification và pipeline theo fold tốt. Thiếu ID gốc trong đầu ra và chẩn đoán pixel hiếm. |
| Model Implementation | 8,5 | Estimator, solver, stump và phép chiếu khớp mục tiêu. Thiếu dấu vết hội tụ và số vòng thực tế. |
| Hyperparameter Tuning | 7,0 | Scoring và refit nhất quán. Độ phủ rất khác nhau, chưa có hồ sơ ứng viên sát biên. |
| Evaluation Methodology | 8,0 | Macro-F1, AUC OvR và Δ đúng trong phạm vi hiện tại. Chi phí search và lỗi từng lớp chưa đi vào bảng chính. |
| Statistical Reliability | 6,0 | Có ghép cặp, Holm, SD mẫu. Ba seed, test chồng lặp và thiếu kết quả từng cặp hạn chế suy luận. |
| Code Quality | 7,0 | Module ngắn, luồng dễ lần theo. Thiếu test hồi quy, kiểm tra cấu hình và điều kiện tổng hợp. |
| Reproducibility | 5,5 | Ghim thư viện và seed. Không có gói kết quả đối chứng, snapshot muộn, khó phục hồi sau gián đoạn. |
| Visualization | 7,5 | Chấm mã dựng hình và hình smoke. Có PDF, SD, hình zoom. Cần phân biệt đường và chú thích khi tách khỏi README. |
| Documentation | 7,5 | README hướng dẫn đủ luồng. Còn mô tả checkpoint, JSON và tình trạng lần chạy không thống nhất. |
| Academic Value | 8,0 | Có giá trị khảo sát và so sánh có điều kiện, nhất là các kết quả trái trực giác ở B2/B4. |
| **Trung bình** | **7,5** | **97,5 / 13.** |

**N/A** cho độ khớp raw lịch sử với từng bảng, chất lượng bản in của hình gốc và độ lặp lại thời gian lịch sử. Không dùng điểm mặc định cho những phần này.

## C. Detailed Findings

P0 làm sai hoặc vô hiệu hóa kết quả. P1 ảnh hưởng lớn tới độ tin cậy hoặc kết luận. P2 cải thiện có căn cứ. P3 là tinh chỉnh tùy chọn. Mỗi mục ghi loại phát hiện, bằng chứng, tác động, giải pháp, lợi ích, công sức, rủi ro và phạm vi chạy lại. Công sức tính theo giờ làm việc của một người, chưa gồm giờ máy. `Partial` áp dụng cho nhánh bị ảnh hưởng hoặc khi thiếu tệp cần để tính lại.

### C.1. Danh sách vấn đề theo ưu tiên

#### F01 · P1 · Chưa chứng minh được nguồn gốc các bảng với mã hiện tại

- **Nhóm và loại** — Reproducibility, sai khác tài liệu đã xác nhận. **Bằng chứng** — `README.md:75,121,152–162`, `docs/RESULTS.md:5–9,23–38`, `src/main.py:44–55,94–107` (`save_results`, `run`), `.gitignore:5–6`.
- **Hiện trạng và hệ quả** — Sơ đồ còn JSON, RESULTS nhắc `reused_from` và checkpoint cho “run hiện tại”. Mã xuất CSV, NPZ và YAML, đổi `job` theo benchmark và không có `reused_from`. Câu về “lần chạy chính thức mới” thiếu mốc phiên bản, dễ bị đọc là HEAD đã được xác minh. Trong Git, `e13a737:src/mlbench/evaluation.py:59–95` dùng `refit=False` rồi tự đo, HEAD dùng `refit_time_`. Lưới SVM ở `e13a737:configs/models.yaml:3` cũng khác nhánh MNIST tại `src/models.py:49–51`. Không biết chính xác mã đã sinh `standard-v2`, nên không quy lưới cũ đó cho lần chạy này.
- **Đề xuất và lợi ích** — Gắn nhãn lịch sử, ghi commit/giao thức từng bảng, xuất manifest và liên kết gói CSV, NPZ, cảnh báo, môi trường, checksum theo run. Kiểm tra lại bằng dự đoán trước khi công bố. Nhờ đó phân biệt được việc tái tạo bảng cũ và đo phiên bản mới.
- **Công sức** 3–5 giờ · **Rủi ro** thấp nếu giữ nguyên bản cũ · **Chạy lại** Yes cho tuyên bố về HEAD khi chưa có bộ đầu ra tương ứng. Chỉ sửa nhãn lịch sử thì No.

#### F02 · P1 · Cảnh báo số học và ngoại lệ LDA chưa có tiêu chí xử lý

- **Nhóm và loại** — Numerical stability, hiện tượng đã xác nhận và rủi ro chưa định lượng. **Bằng chứng** — `src/preprocessing.py:41–61` (`build_pipeline`), `src/evaluation.py:43–87` (`evaluate`), `README.md:173`, `docs/RESULTS.md:38,136` và kiểm tra V3 bên dưới.
- **Hiện trạng và hệ quả** — `error_score="raise"` bắt ngoại lệ, không biến `ConvergenceWarning` thành lỗi. CV score và mảng cuối được kiểm tra hữu hạn, nhưng chỉ hai trục chiếu được lưu. Cảnh báo `matmul` tái hiện được. LDA seed 42 có giá trị tuyệt đối trên validation tới khoảng 2.484 trong khi train dưới 9. Tọa độ hữu hạn vẫn có thể tạo điểm quyết định cực đoan. Chưa có bằng chứng cảnh báo gây sai phân lớp hoặc solver đã không hội tụ.
- **Đề xuất và lợi ích** — Ghi loại, vị trí, job, giai đoạn cảnh báo, `n_iter_` của refit nếu có và số stump thực chạy. Với job có cảnh báo, dùng lại fold và ứng viên liên quan để định vị. Kiểm tra hữu hạn đủ chín trục, phân vị, độ lớn cực đại, độ nhạy dự đoán và một phép tính đối chứng. Nếu không ổn định, đánh dấu chưa đạt và điều tra trước khi gộp. Không âm thầm bỏ mẫu hay chọn ngưỡng theo test.
- **Công sức** 3–5 giờ · **Rủi ro** thấp khi thêm log, vừa nếu đổi tiền xử lý · **Chạy lại** Partial cho job có cảnh báo hoặc thiếu chẩn đoán, ưu tiên B3.

#### F03 · P1 · Ba seed không đủ để coi thứ hạng là kết luận ổn định

- **Nhóm và loại** — Statistical reliability, giới hạn thiết kế. **Bằng chứng** — `config.yaml:1–7`, `src/datasets.py:28–59`, `src/evaluation.py:113–118,139–209` (`paired`, `summarize`, `comparisons`), `docs/RESULTS.md:125–138`.
- **Hiện trạng và hệ quả** — MNIST lặp đúng test, WDBC chỉ có 284 ID test phân biệt trong 342 lượt. Chênh SVM–Logistic WDBC 0,00322 chưa có trong ba cặp định trước. So chênh đó với SD riêng của SVM không đánh giá được SD chênh lệch. SD của Δ Tree tại 30% là 0,13738 với ba seed. Dữ liệu hỗ trợ mô tả, chưa đủ cho tuyên bố thắng ổn định.
- **Đề xuất và lợi ích** — Công bố từng cặp theo seed, chênh lệch có dấu, số lỗi và ngưỡng hữu ích đã giải thích. Tách CI có điều kiện khỏi SD qua seed. Nếu cần khẳng định độ bền, ưu tiên thêm mask cho B4 và thêm subset cho B2 ở mức nhỏ theo kế hoạch trước. Không nhân số quan sát bằng cách ghép các bản sao test.
- **Công sức** 2–4 giờ · **Rủi ro** thấp · **Chạy lại** Partial nếu thêm lần lặp hoặc thiếu dự đoán. Thu hẹp kết luận thì No.

#### F04 · P2 · Bản ghi điều kiện chưa đủ để ghép cặp và truy vết độc lập

- **Nhóm và loại** — Data integrity, rủi ro. **Bằng chứng** — `src/datasets.py:28–38,52–59`, `src/evaluation.py:30–34,74–81,185–199`, `src/benchmarks.py:14–54`, `src/main.py:44–55,73–90`.
- **Hiện trạng và hệ quả** — `idx` là vị trí trong train đã chia. Với WDBC, mốc full là hoán vị của 0–454. Hai split khác nhau vẫn có thể cùng thứ tự nhãn. `comparisons` so `truth/idx/train_y`, chưa xác minh danh tính mẫu test. Mặc định `run` truyền chung một `Split` nên không thấy ghép nhầm. Khi ghép tệp thủ công, 180 dòng có thể bị hiểu nhầm thành 180 lần fit độc lập.
- **Đề xuất và lợi ích** — Lưu ID gốc theo thứ tự, kèm tên partition cho MNIST, dấu vết fold, `fit_id` chung cho cùng phép fit và `job` riêng cho từng dòng. Kiểm tra ngay cả khi hai mảng nhãn bằng nhau. Cho phép tính đúng chi phí và phát hiện lệch thứ tự.
- **Công sức** 2–3 giờ · **Rủi ro** thấp · **Chạy lại** Partial nếu không thể khôi phục và đối chiếu split cũ.

#### F05 · P2 · B4 thay cả phân chia CV khi tăng nhiễu

- **Nhóm và loại** — Experimental design, giới hạn đã đo. **Bằng chứng** — `src/preprocessing.py:30–38` (`flip_labels`), `src/evaluation.py:30–56`, `src/benchmarks.py:45–54`, `README.md:59–62,81`.
- **Hiện trạng và hệ quả** — `StratifiedKFold` nhận nhãn đã lật. Cùng seed cho cùng fold giữa các model ở một mức, nhưng từ 0 lên 30% có ít nhất 277/455 mẫu đổi fold ở seed 42 kể cả sau khi hoán vị tên fold. Δ gộp thay đổi dữ liệu học, nhãn validation, partition và model selection.
- **Đề xuất và lợi ích** — Giữ giao thức chính nếu câu hỏi là huấn luyện lại khi chỉ có nhãn nhiễu. Ghi rõ đại lượng này. Nếu cần tách cơ chế, cố định lịch fold lập trước khi lật, tiếp tục chấm trên nhãn nhiễu, hoặc giữ tham số từ train sạch trong một đối chứng có chủ đích. Phải ghi rõ thông tin sạch mà đối chứng sử dụng.
- **Công sức** 1 giờ cho mô tả, thêm 2–3 giờ cho đối chứng · **Rủi ro** vừa vì đổi câu hỏi · **Chạy lại** Partial chỉ cho B4 nếu thêm đối chứng.

#### F06 · P2 · Độ phủ tìm kiếm và thang đo sau chiếu ảnh hưởng so sánh

- **Nhóm và loại** — Tuning, giới hạn thiết kế. **Bằng chứng** — `src/models.py:10–30,34–52` (`get_model`), `src/evaluation.py:39–60,99–107`, `src/preprocessing.py:43–61` và bảng C.4.
- **Hiện trạng và hệ quả** — Forest xét 8/16 tổ hợp, SVM MNIST xét 3/3. PCA và LDA có độ lệch chuẩn đầu ra khác nhau, dùng cùng lưới C không bảo đảm cùng mức regularization hiệu dụng. Chưa biết nghiệm tốt nhất có thường chạm biên vì thiếu bảng ứng viên lịch sử.
- **Đề xuất và lợi ích** — Ghi ứng viên, mean/SD và điểm từng fold CV, kiểm tra biên bằng train. Chỉ mở một bậc lưới khi có lý do. Nếu muốn tách hiệu ứng thang đo, thử scale sau chiếu trong CV ở nhánh phụ. Kết luận chính vẫn là so sánh pipeline hoàn chỉnh.
- **Công sức** 2–3 giờ · **Rủi ro** vừa nếu thay lưới sau khi xem test · **Chạy lại** Partial cho tổ hợp thay đổi và các mốc dùng chung.

#### F07 · P2 · Bảng chi phí thiếu thời gian search và độ lặp của phép đo

- **Nhóm và loại** — Evaluation, thiếu sót đã xác nhận. **Bằng chứng** — `src/evaluation.py:54–73,105–126`, `src/visualization.py:60–77,109–143`, `docs/RESULTS.md:38–62,94–103`.
- **Hiện trạng và hệ quả** — `search_s` có trong raw, bị bỏ khỏi `METRICS`. Mỗi job đo một lượt `predict` toàn test, chưa gồm lấy score. Những khác biệt dưới một mili giây dễ phản ánh chi phí cố định. `n_jobs=1` và `threadpool_limits(1)` chưa tự chứng minh mọi backend đều dùng một luồng.
- **Đề xuất và lợi ích** — Tổng hợp cả search, refit, tổng hai phần và predict theo batch, thêm µs/mẫu kèm cỡ batch. Dùng warm-up và median của vài lượt lặp trên cùng estimator nếu so tốc độ. Ghi CPU, BLAS, giới hạn luồng quan sát được và thứ tự chạy. Giúp phân biệt chi phí chọn mô hình, học và phục vụ.
- **Công sức** 2–3 giờ · **Rủi ro** thấp · **Chạy lại** Partial nếu cần timing mới. Có raw thì tổng hợp search không cần fit.

#### F08 · P2 · Cấu hình có thể sai muộn và snapshot có thể khác cấu hình chạy

- **Nhóm và loại** — Validation, hành vi đã xác nhận và rủi ro. **Bằng chứng** — `src/main.py:24–41,58–71,92–107` (`read_config`, `run`), `src/benchmarks.py:16–27`, `config.yaml:4–13`.
- **Hiện trạng và hệ quả** — Đã thử riêng từng thay đổi trong bộ nhớ. `test_fraction=1.2`, seed âm, `folds=2.1`, LDA 10 chiều và `[455, full]` cho WDBC đều qua `read_config`. Lỗi chỉ lộ khi chia, fit hoặc lưu trùng. `run` sao chép YAML trên đĩa sau huấn luyện, nên nếu sửa YAML giữa chừng hoặc truyền dict khác qua API, snapshot có thể sai. Mặc định hiện tại hợp lệ.
- **Đề xuất và lợi ích** — Kiểm tra kiểu, miền, khóa bắt buộc, giao dataset/model và mốc sau quy đổi `full`. Xác minh số chiều theo fold nhỏ nhất và số lớp trước job tốn kém. Ghi dict hiệu lực lúc bắt đầu. Báo lỗi kèm khóa và giá trị.
- **Công sức** 2–3 giờ · **Rủi ro** thấp · **Chạy lại** No cho cấu hình đang hợp lệ.

#### F09 · P2 · Bảng thiếu cặp có thể tạo Δ trên ít seed hơn điểm tuyệt đối

- **Nhóm và loại** — Aggregation, lỗi đã tái hiện trên đầu vào thiếu. **Bằng chứng** — `src/evaluation.py:166–179` (`summarize`), `src/visualization.py:42–57` (`plot_results`), `src/main.py:120–125`.
- **Hiện trạng và hệ quả** — Khi bỏ một hàng sạch khỏi bản sao dữ liệu smoke, hàng SVM 30% có `macro_f1_count=2` nhưng `delta_f1_count=1`. `reindex` sinh NaN, pandas bỏ qua khi tính mean. `summarize` còn ghi cột Δ thẳng vào đối số, `run` dựa vào tác dụng phụ này để xuất raw. Luồng chạy đầy đủ mặc định chưa có bằng chứng gặp lỗi.
- **Đề xuất và lợi ích** — Kiểm tra duy nhất theo khóa và seed, đủ cặp sạch–nhiễu, đủ tập seed dự kiến trước xếp hạng và vẽ. Tách bước gắn Δ hoặc trả rõ raw đã cập nhật cùng summary. Không để biểu đồ che việc thiếu quan sát.
- **Công sức** 1–2 giờ · **Rủi ro** thấp · **Chạy lại** No nếu có thể phục hồi hàng bị thiếu, nếu mất vĩnh viễn chỉ chạy job đó.

#### F10 · P2 · Thiếu test hồi quy và khả năng phục hồi sau gián đoạn

- **Nhóm và loại** — Engineering, rủi ro vận hành. **Bằng chứng** — `src/main.py:44–55,92–108,128–145`, `README.md:127–152` và danh sách tệp HEAD. Git từng có `e13a737:tests/test_protocol.py` và `tests/test_benchmarks.py` cho kiến trúc trước.
- **Hiện trạng và hệ quả** — Có vùng tạm và rollback cho lỗi đổi tên thông thường, bảo vệ `latest` khi fit lỗi. Lỗi ở bước vẽ cũng có thể làm mất toàn bộ kết quả mới khi thoát vùng tạm. Chạy riêng thành công thay toàn bộ `latest` đúng như README. Chưa có resume bền vững hay test tự động của kiến trúc hiện tại.
- **Đề xuất và lợi ích** — Ưu tiên test nhỏ và thư mục run riêng có trạng thái hoàn thành. Lưu raw trước khi vẽ để vẽ lại độc lập. Chỉ thêm resume theo job nếu chi phí gián đoạn đáng kể, kiểm tra khớp giao thức trước khi dùng lại. Không cần khôi phục cả framework cũ.
- **Công sức** 3–5 giờ cho test và lưu run · **Rủi ro** vừa khi thay quy tắc lưu · **Chạy lại** No.

#### F11 · P2 · Lý thuyết và diễn giải còn thiếu điều kiện áp dụng

- **Nhóm và loại** — Theory, giới hạn trình bày. **Bằng chứng** — `README.md:22–29,55–62`, `docs/THEORY.md:7–22,30–40`, `docs/RESULTS.md:134–138`, `src/evaluation.py:74–109`.
- **Hiện trạng và hệ quả** — Tài liệu nêu đúng phần lớn công thức, nhưng “kiểm tra margin” không có phép đo margin. NB dùng phương sai riêng theo lớp, lý thuyết cặp sinh–phân biệt cần điều kiện khác. Tăng `min_samples_leaf` và tăng `max_depth` không điều chỉnh độ phức tạp cùng hướng. Cụm “giảm bias” của boosting cần diễn đạt như khả năng.
- **Đề xuất và lợi ích** — Bổ sung các điều kiện ở C.3, đổi diễn giải thành hiệu năng của classifier tuyến tính sau chiếu và giả thuyết cơ chế. Tránh biến kết quả thực nghiệm thành kiểm chứng định lý.
- **Công sức** 2–3 giờ · **Rủi ro** thấp · **Chạy lại** No.

#### F12 · P3 · Hình và trích dẫn cần đủ thông tin khi đứng độc lập

- **Nhóm và loại** — Visualization và documentation, cải tiến. **Bằng chứng** — `src/visualization.py:16–39,56–77,80–106,121–156,186–206`, `README.md:155–158,177–185`.
- **Hiện trạng và hệ quả** — Màu nhất quán nhưng mọi đường dùng `o-`. Hình tổng hợp thiếu chú thích số seed, SD và cỡ batch khi tách khỏi README. B3 lệch tâm nếu chỉ chọn một model. `README.md:182` dùng năm 1995 là năm hiến tặng, trong mục “Cite” [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) ghi 1993.
- **Đề xuất và lợi ích** — Bổ sung caption, dấu điểm và nét khác nhau, canh cụm theo số model, ghi tên lớp WDBC, chuẩn hóa trích dẫn. Giúp tái sử dụng PDF trong LaTeX.
- **Công sức** 1–2 giờ · **Rủi ro** thấp · **Chạy lại** No nếu có dữ liệu vẽ.

### C.2. Bằng chứng kiểm tra độc lập

Các kiểm tra dùng Python 3.13.17 trên macOS arm64, môi trường tạm ngoài repo, cài đúng tám pin ở `requirements.txt:1–8`. `pip check` thành công. Không suy rộng sang mọi hệ điều hành hoặc toàn dải Python 3.11–3.13. Mô tả dưới đây cho phép nhóm lặp lại phép kiểm tra mà không cần chạy toàn bộ benchmark.

**V1 · Dữ liệu và giao tập.** Gọi `load_dataset`, `stratified_subset` theo `config.yaml:1–10`, so ID gốc WDBC và so các hàng đặc trưng giữa các partition. URL và SHA-256 tệp [Keras MNIST](https://keras.io/2/api/datasets/mnist/) khớp `src/datasets.py:13–14,41–59`. Không phát hiện missing, vô cực hay trùng khớp chính xác hàng X trong hoặc giữa train/test ở hai nguồn. Kiểm tra này không loại trừ ảnh gần trùng hay phụ thuộc theo người viết. Loader gốc chỉ in missing và duplicates từng partition, không tự kiểm tra trùng chéo (`src/datasets.py:62–94`).

| Kiểm tra | Kết quả |
|---|---|
| WDBC, thứ tự 0 malignant và 1 benign | 455 train gồm 170/285, 114 test gồm 42/72 ở cả ba seed. Mốc 50 gồm 19/31. |
| WDBC, giao test của cặp 42–123, 42–666, 123–666 | 22, 21, 22 mẫu. Giao ba tập 7. Hợp có 284 ID. |
| MNIST, lớp 0 đến 9 | Train gốc 5.923, 6.742, 5.958, 6.131, 5.842, 5.421, 5.918, 6.265, 5.851, 5.949. Test 980, 1.135, 1.032, 1.010, 982, 892, 958, 1.028, 974, 1.009. |
| MNIST, subset 5.000 | 494, 562, 496, 511, 487, 452, 493, 522, 487, 496 ở mỗi seed. Giao từng cặp train theo thứ tự trên là 436, 390, 453. Test dùng chung cả 10.000. |
| Mốc nhỏ nhất B2 | MNIST 100 có 9–11 ảnh/lớp. Mọi mốc của hai nguồn đều là tiền tố đúng của mốc lớn nhất cho cả ba seed. |

**V2 · B4.** Tạo `y` theo đúng thứ tự `idx` của `evaluate`, dùng `seed+1` và so tập vị trí lật. Mask lồng nhau, số lật cho 0/5/10/20/30% là 0/23/46/91/136. `round(136.5)` trả 136. Ở 30%, số nhãn 0 sau lật lần lượt 214, 202, 196. Lật đối xứng không giữ nguyên tỷ lệ lớp. Dựng lại `StratifiedKFold` với nhãn trước và sau lật, kiểm tra cả 6 hoán vị tên fold. Số mẫu đổi fold nhỏ nhất là 277, 288, 296 cho seed 42, 123, 666.

**V3 · Chỉ fit phép biến đổi MNIST.** Với seed 42, lấy 5.000 mẫu, dùng `build_pipeline(... )[:-1]`, giữ median và scaler. Có 252 cột hằng ở mốc 100 và 126 ở mốc 5.000. Giá trị tuyệt đối lớn nhất sau scale trên 5.000 train khoảng 70,70. Tổng `explained_variance_ratio_` của PCA-9 bằng **0,28685624**, khớp 28,69% tại `docs/RESULTS.md:136`. Độ lệch chuẩn các trục PCA từ 3,33 đến 6,31, LDA từ 1,27 đến 2,37.

| Fit LDA-9 | Max tuyệt đối trên train | Max tuyệt đối trên phần giữ ra | Số hàng có ít nhất một tọa độ vượt 100 về trị tuyệt đối |
|---|---:|---:|---:|
| Fold 1 | 6,91 | 384,62 | 5 / 1.667 |
| Fold 2 | 7,39 | 2.483,92 | 4 / 1.667 |
| Fold 3 | 8,40 | 902,00 | 1 / 1.666 |
| Refit preprocessing trên 5.000 | 7,32 | 28.231,02 | 17 / 10.000 |

Mốc 100 chỉ để mô tả độ lớn, không dùng để lọc. Phân vị 99% của trị tuyệt đối toàn bộ tọa độ test là 5,73. Tại điểm cực trị, pixel có chỉ số 61 theo cách đánh số từ 0 chỉ khác 0 trên một ảnh train, đóng góp khoảng +30.784 vào trục thứ sáu trước khi cộng các số hạng khác. Tính lại phép chiếu cuối bằng `np.einsum` với `optimize=False` và cùng `xbar_`, `scalings_` khớp `transform` trong cả bốn trường hợp. Điều này xác nhận ngoại lệ trong phép chiếu đã fit, chưa xác minh bản thân quá trình ước lượng ma trận hoặc tác động lên F1. Cảnh báo chia 0, overflow và invalid trong `matmul` cũng xuất hiện. Không đủ căn cứ quy lỗi cho một thư viện cụ thể. Chỉ dùng validation để quyết định thay đổi sau chẩn đoán.

**V4 · Tái sử dụng và thống kê.** Thay `evaluate` bằng hàm đếm không fit cho cấu hình mặc định. Tính số ứng viên bằng `ParameterGrid`. Có 180 dòng, 150 khóa fit riêng, 150 lời gọi và 2.562 lượt fit pipeline dự kiến gồm CV và refit. Với dữ liệu tổng hợp 16 đặc trưng, 2/10 lớp, seed 42 và 123, 2 fold, budget 1, hai cỡ mẫu mỗi nguồn, noise 0/30%, gọi `run` chung rồi từng B. Giữ nguyên estimator, CV, lưu kết quả, tổng hợp và so sánh. Chạy chung gọi `evaluate` 52 lần, cho 72 dòng. B1/B2/B3/B4 riêng cho 28/16/12/16 dòng. **Cả 72 dòng khớp** sau bỏ ba cột thời gian, mọi mảng NPZ khớp, gồm dự đoán và score. Tính lại Macro-F1 từ NPZ khớp, AUC đa lớp của các model có xác suất khớp API OvR. Không ngoại suy tính bằng nhau tuyệt đối sang mọi phần cứng.

Smoke sinh 12 hàng so sánh, 30 cặp PNG/PDF. Đã xem sáu hình PNG đại diện cho bốn benchmark, confusion matrix và phép chiếu. Đã kiểm tra `holm([0.04,0.01,0.03])` cho `[0.06,0.03,0.06]`. Với 6 bất đồng cùng chiều, `paired` trả p = 0,03125. Hai dự đoán giống nhau cho p = 1, hiệu và hai đầu CI bằng 0. Vấn đề dữ liệu khuyết và các cấu hình bất hợp lệ được thử riêng như F08–F09.

**V5 · Kiểm toán bảng lịch sử.** Đọc 60 dòng tại `docs/RESULTS.md:44–128`. Cộng kiểm kê dòng 13–21 được 501, số dùng lại 120. Các tổng 120 + 141 + 240 = 501 và 102 + 15 + 24 + 9 = 150 đúng. Kiểm tra 10 mốc tương ứng ở tất cả cột chung gồm mean và SD. Cặp dòng B1–B2 là 45–76, 49–77, 57–91, 61–92. B1–B3 là 57–98, 58–99. B1–B4 là 44–109, 46–110, 47–111, 48–112. Đều khớp.

Với mỗi dòng, kiểm tra có tồn tại ba số lỗi nguyên trên test 114 hoặc 10.000 sao cho mean và SD mẫu Accuracy khớp tới 5 chữ số thập phân. Cả 60 dòng đạt. Với 37 dòng WDBC, phân bổ số lỗi từng lần giữa 42 mẫu lớp 0 và 72 mẫu lớp 1 rồi tính Macro-F1 từ các ma trận khả dĩ. Cả 37 có ít nhất một bộ ba phù hợp mean và SD của cả hai metric. Với 20 dòng B4, tồn tại cách ghép tương thích mean và SD của Δ theo từng dòng. Sai khác lớn nhất khi trừ trực tiếp các mean đã làm tròn là 0,00001, trong biên 0,000015 của ba lần làm tròn. **Đây là kiểm tra tính khả thi số học.** Không khôi phục được thứ tự seed, dự đoán thật, tính đúng đắn của từng phép ghép, Macro-F1 đa lớp, AUC hay timing từ các tổng này.

**V6 · Phạm vi lựa chọn kết quả.** `e13a737:docs/RESULTS.md:127–132` từng ghi Macro-F1 Logistic trên MNIST với PCA-32 là 0,88299 và PCA-64 là 0,89880, cao hơn LDA-9 trong cùng bảng cũ (0,85059). `docs/RESULTS.md:19,23–34` hiện ghi rõ chỉ lấy các điều kiện đúng thiết kế mới. Chọn q = 9 có cơ sở từ giới hạn hạng của LDA và phù hợp câu hỏi so sánh cùng số chiều. Chưa có bằng chứng nhóm cố tình chọn kết quả thuận lợi. Tuy nhiên, mốc khác đã được quan sát và có thể làm thay đổi cách người đọc hiểu kết luận. Nên ghi rõ lịch sử thu hẹp phạm vi, kể cả kết quả bất lợi cho một phát biểu rộng như “LDA tốt hơn PCA”. Không nhập các số của commit trước vào bảng mới và không xem q = 32, 64 là lựa chọn hoàn toàn chưa từng thử.

### C.3. Kiểm tra lý thuyết và đối chiếu implementation

Quy ước $n$ mẫu, $d$ chiều đầu vào, $K$ lớp, $T$ cây hoặc vòng, $h$ độ sâu, $q$ chiều chiếu. Chi phí dưới đây là xấp xỉ với dữ liệu dense cho một lần fit, không nhân CV. Bias–variance mô tả xu hướng phụ thuộc dữ liệu, không suy ra trực tiếp từ SD của ba điểm F1. Tham khảo nền tảng [James và cộng sự, An Introduction to Statistical Learning](https://www.statlearning.com/) và [khảo sát được README dẫn](https://www.mdpi.com/1999-4893/19/1/37). Các chi tiết implementation bên dưới ưu tiên đúng phiên bản thư viện.

**Gaussian Naive Bayes** · `docs/THEORY.md:5–11`, `README.md:22`, `src/models.py:11,37`.

- Công thức posterior và log-score đúng nếu hiểu phương sai trong score là phương sai sau làm trơn. Ước lượng tần suất, mean và variance theo lớp bằng thống kê mẫu kiểu MLE. Đặt $\tilde\sigma^2_{kj}=\hat\sigma^2_{kj}+\epsilon$ với $\epsilon=\text{var_smoothing}\max_j\widehat{\mathrm{Var}}(X_j)$ trên dữ liệu fit sau biến đổi. Đây là một số chung, không tỷ lệ riêng theo từng lớp. Nếu toàn bộ cột hằng thì $\epsilon$ có thể bằng 0. Xem [GaussianNB 1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.naive_bayes.GaussianNB.html).
- Giả định độc lập **có điều kiện theo lớp**. Tương quan biên không tự bác bỏ giả định. Phương sai khác lớp cho biên bậc hai không có hạng tương tác, bằng nhau theo lớp cho biên tuyến tính. Cả nhị phân và đa lớp dùng argmax. Tính cấu trúc mạnh giảm số tham số so với covariance đầy đủ, nhưng GNB vẫn học cả mean lẫn variance và có thể rất nhạy khi lớp chỉ có vài mẫu. Pixel thường bằng 0, cột hiếm và dữ liệu tương quan có thể làm score quá tự tin. Fit $O(nd)$, dự đoán $O(Kd)$, lưu $O(Kd)$.

**Logistic Regression** · `docs/THEORY.md:13–15`, `README.md:23`, `src/models.py:12–16,38`.

- Sigmoid nhị phân và softmax đa lớp đúng. Với loss dạng tổng, mục tiêu tương đương $\min_{W,b}-\sum_i\log p_{i,y_i}+\lVert W\rVert_F^2/(2C)$. Với loss trung bình, hệ số phạt là $1/(2nC)$ khi không có sample weight. Intercept của L-BFGS không bị phạt. C nhỏ làm co hệ số mạnh hơn, thường tăng bias và giảm variance. Nghiệm có phạt là ước lượng regularized. Dạng Maximum Entropy cần ràng buộc moment thích hợp, không phải bước tối ưu riêng trong code.
- `lbfgs` dùng xấp xỉ độ cong từ lịch sử gradient, giới hạn 3.000 vòng. Với 1.6.1 và 10 lớp đây là multinomial, không phải mười logistic nhị phân. Log-odds từng cặp tuyến tính, không đòi đặc trưng Gaussian hay độc lập. Một gradient tốn $O(ndK)$, dự đoán $O(dK)$, tổng fit phụ thuộc số đánh giá hàm và điều kiện số. `random_state` không tạo nhiều khởi tạo khác nhau với solver này. Xem [Linear models](https://scikit-learn.org/1.6/modules/linear_model.html).

**Linear SVM** · `docs/THEORY.md:17–22`, `README.md:24`, `src/models.py:17,39,49–51`.

- Bề rộng hai mặt đỡ $2/\lVert w\rVert$ đúng khi $w\ne0$ và chuẩn hóa mức ±1. Hard margin cần dữ liệu phân tách tuyến tính. Primal hinge cổ điển viết đúng. Với intercept tự do, dual cổ điển cực đại $\mathbf1^T\alpha-\frac12\alpha^TQ\alpha$ dưới $0\le\alpha_i\le C$, $y^T\alpha=0$, $Q_{ij}=y_iy_j x_i^Tx_j$.
- Thực tế `LinearSVC` dùng LIBLINEAR, L2, squared hinge và mặc định `intercept_scaling=1`. Gộp $\tilde x=(x,1)$, $\tilde w=(w,b)$, tối thiểu $\lVert\tilde w\rVert^2/2+C\sum_i[1-y_i\tilde w^T\tilde x_i]_+^2$. Dual tương ứng thay $Q$ bằng $\tilde Q+I/(2C)$, giữ $\alpha\ge0$, không còn trần C hay ràng buộc intercept tự do. Điểm vi phạm lớn chịu phạt bình phương. Soft margin không đảm bảo bền với nhãn sai.
- `dual="auto"` chọn theo kích thước và tổ hợp hỗ trợ. Cấu hình chuẩn B1/B3/B4 có $n_{\rm fold}>d$ và dùng primal cho loss này, giới hạn 20.000 vòng. OvR cho đa lớp, chọn score cao nhất. `SVC(kernel="linear")` dùng LIBSVM, C-SVC hinge, xử lý đa lớp bằng OvO kể cả khi trả score dạng OvR. Không đồng nhất hai estimator. Một lượt qua ma trận dense cho mỗi bài toán tuyến tính cỡ $O(nd)$, tổng phụ thuộc solver, số vòng và số lớp. Dự đoán $O(Kd)$. Xem [SVM 1.6](https://scikit-learn.org/1.6/modules/svm.html), [LinearSVC](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html) và [mã chọn dual 1.6.1](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.6.1/sklearn/svm/_classes.py).

**Decision Tree** · `docs/THEORY.md:24–26`, `src/models.py:18–22,40`.

- CART tham lam tối đa giảm Gini có trọng số kích thước con tại một nút. Công thức đúng cho so sánh split cùng nút không có sample weight. Với stump có trọng số cần thay số đếm bằng tổng trọng số. Lá giữ phân phối lớp, dự đoán argmax cho 2 hoặc K lớp. Miền song song trục, ít giả định phân phối, dễ học tương tác nhưng cây sâu có phương sai cao.
- `max_depth` nhỏ, `min_samples_leaf` hoặc `min_samples_split` lớn là pre-pruning. Post-pruning theo cost-complexity dùng `ccp_alpha`, hiện mặc định 0, không cần thêm vào lưới nếu chưa có bằng chứng. Chi phí $O(dn\log n)$ là xấp xỉ thường dùng khi cân bằng và tìm split hiệu quả, không phải cận mọi trường hợp. Cây lệch có thể gần bậc hai theo n. Đi một đường $O(h)$ cộng đọc K xác suất. Xem [Decision Trees](https://scikit-learn.org/1.6/modules/tree.html).

**Random Forest** · `docs/THEORY.md:28–30`, `README.md:26`, `src/models.py:23–28,41`.

- Bootstrap theo hàng và xét tập feature ngẫu nhiên **ở từng nút**. `max_features` là số ứng viên thông thường, có thể xét thêm để tìm phân hoạch hợp lệ. Cây tối ưu từng split, không tối ưu đồng thời F1 của rừng. Với cả hai bài toán, sklearn lấy argmax trung bình xác suất lá. Kết quả có thể khác đa số phiếu cứng. Xem [RandomForestClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.RandomForestClassifier.html) và [Breiman, 2001](https://link.springer.com/article/10.1023/A:1010933404324).
- $\sigma^2[\rho+(1-\rho)/T]$ đúng cho trung bình các đại lượng vô hướng cùng variance và tương quan cặp chung hoặc trung bình thích hợp. Không áp thẳng cho lỗi 0–1 hay F1. Nhiều cây giảm phần variance do ngẫu nhiên hóa, không loại bias chung. Cây sâu tăng sức biểu diễn, lá tối thiểu lớn làm trơn. Với $m$ feature cân nhắc mỗi nút, xấp xỉ cân bằng $O(Tmn\log n)$, dự đoán $O(T(h+K))$, bộ nhớ tăng theo tổng số nút và số lớp.

**AdaBoost** · `docs/THEORY.md:32–34`, `README.md:27`, `src/models.py:29,42–45`, `requirements.txt:4`.

- Đúng phiên bản. [AdaBoostClassifier 1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) chỉ thực hiện SAMME rời rạc. Tham số `algorithm` đã deprecated, bỏ đối số là hợp lý. SAMME.R dùng thông tin xác suất, không phải thuật toán của run này. [Zhu và cộng sự](https://web.stanford.edu/~hastie/Papers/samme.pdf) trình bày tối ưu tuần tự gắn với exponential loss đa lớp.
- Học stump sâu 1 với trọng số ban đầu đều. Khi $0<e_t<1-1/K$, $\alpha_t=\eta[\log((1-e_t)/e_t)+\log(K-1)]$, $w_i'\propto w_i\exp(\alpha_t\mathbf1[h_t(x_i)\ne y_i])$. Với nhị phân số hạng $\log(K-1)$ bằng 0. Dự đoán theo phiếu trọng số. Lỗi 0 dừng sớm, lỗi không tốt hơn ngẫu nhiên bị loại, nếu cây đầu không đạt có thể phát sinh lỗi fit. Có thể kiểm tra `sklearn/ensemble/_weight_boosting.py:530–615` của bản đã ghim.
- Tổng các stump tạo biên dạng bậc thang, có thể giảm bias của một stump nhưng khó biểu diễn tương tác phức tạp. Nhãn sai có thể tăng trọng số qua nhiều vòng. Chi phí fit khoảng $T_{\rm thực}$ lần học stump có trọng số, dự đoán cần đi qua các stump và tổng hợp điểm lớp. Số vòng thực có thể thấp hơn `n_estimators`.

**PCA và LDA** · `docs/THEORY.md:36–40`, `src/preprocessing.py:41–61`, `src/evaluation.py:60–63,82–87`.

- PCA không dùng nhãn. Với Z đã tâm hóa, $S=Z^TZ/(n-1)$, tối đa $\mathrm{tr}(W^TSW)$ dưới $W^TW=I$. Trục là eigenvector của S, eigenvalue bằng bình phương singular value chia $n-1$. Tỷ lệ trong THEORY đúng nếu mẫu số gồm **toàn bộ** phổ. Số trục có phương sai dương tối đa $\min(n-1,d)$, có thể ít hơn khi cột phụ thuộc. `svd_solver="full"` không cần lập S hay seed ngẫu nhiên. StandardScaler thay đổi đại lượng variance PCA ưu tiên. [PCA 1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html).
- LDA dùng nhãn. $S_W$ là tổng tích ngoài độ lệch so với tâm từng lớp, $S_B$ dùng độ lệch tâm lớp so với tâm chung có trọng số $n_k$. Công thức trong THEORY đúng. Rayleigh quotient cần $w^TS_Ww>0$. Nhiều trục có thể mô tả bằng cực đại trace giữa lớp dưới $W^TS_WW=I$ trên không gian hữu hiệu. $\mathrm{rank}(S_B)\le K-1$, $\mathrm{rank}(S_W)\le n-K$. Nhị phân tối đa một trục, MNIST tối đa chín, hạng số có thể thấp hơn. Giả định Gaussian cùng covariance phục vụ cách diễn giải classifier LDA, không cần để tính tiêu chuẩn Fisher mẫu.
- [LDA với SVD](https://scikit-learn.org/1.6/modules/lda_qda.html) tránh nghịch đảo trực tiếp và dùng ngưỡng hạng. [Mã 1.6.1](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.6.1/sklearn/discriminant_analysis.py) ở `_solve_svd:561–634` còn chuẩn hóa độ phân tán trong lớp. Đổi thang tuyến tính khả nghịch có thể triệt tiêu trong Fisher lý tưởng. Hạng số, cột hiếm và mức phạt của classifier sau chiếu vẫn đáng kiểm tra. PCA có thể bỏ tín hiệu yếu, LDA có thể khớp nhiễu nhãn hay hướng ước lượng kém. Cả hai làm giảm số hệ số ở bước cuối. Fit dense bị chi phối bởi SVD cỡ $O(nd\min(n,d))$ trong bối cảnh này, LDA thêm phân rã trên tâm lớp. Chiếu một điểm $O(dq)$. Sau chiếu tuyến tính, hai classifier vẫn tạo các biên tuyến tính trong không gian gốc đã tiền xử lý với hệ số bị giới hạn vào không gian con.

**DummyClassifier** · `src/models.py:30,46`, `README.md:29`. Chọn lớp mode train, bỏ qua thông tin từ X, một ứng viên. Với tỷ lệ lớp được chọn là $p$ trên test, Accuracy bằng $p$, Macro-F1 bằng $2p/[K(1+p)]$ nếu tất cả lớp có mặt, AUC bằng 0,5 vì score hằng. WDBC có $p=72/114$ và MNIST $p=1135/10000$, cho 0,38710 và 0,02039 như dòng 50 và 62 của RESULTS. Đây là mốc bỏ qua feature, không phải cận dưới toán học.

### C.4. Dữ liệu, tuning và công bằng

**Luồng thực tế** — `main.run` chọn dataset/seed → `load_dataset` chia trước → `stratified_subset` chọn vị trí train → lật nhãn nếu B4 → tạo pipeline → CV trên subset → refit tốt nhất → chấm test → lưu NPZ từng dòng → `summarize`, `comparisons` và `plot_results`. Việc đọc test để kiểm tra dữ liệu hay vẽ sau fit khác với dùng test để chọn tham số. Không tìm thấy đường truyền nhãn test vào `fit`. Cần giữ ranh giới này khi con người xem kết quả rồi muốn mở lưới. [Common pitfalls](https://scikit-learn.org/1.6/common_pitfalls.html) giải thích vì sao phép biến đổi phải fit trong fold.

**Tiền xử lý** — Median trong pipeline hợp lệ và không thay thế ô nào trong dữ liệu kiểm tra. Có overhead, nhất là Dummy. Nếu một feature toàn missing trong fold, `SimpleImputer` mặc định có thể bỏ cột, cần kiểm tra số chiều khi thay dữ liệu. Cột hằng sau standardization thường bằng 0 trên train, không đồng nghĩa luôn bằng 0 trên test.

| Họ | WDBC | MNIST và quyết định |
|---|---|---|
| Logistic, Linear SVM | Giữ scaler để phạt hệ số trên thang so sánh được | Giữ làm baseline. Pixel ít xuất hiện có thể được khuếch đại. Chia 255 giữ tỷ lệ tương đối là đối chứng tùy chọn, cần tuning C lại trong train. |
| Gaussian NB | Đổi đơn vị riêng từng cột triệt tiêu trong tỷ số mật độ lý tưởng nếu variance dương và không có smoothing | Với epsilon chung, scaling thay đổi mức làm trơn tương đối. Kiểm tra variance bằng 0 trong lớp và smoothing được chọn trước khi quy nguyên nhân cho tương quan. |
| Tree, Forest, AdaBoost | Đổi thang đơn điệu bảo toàn thứ tự ngưỡng trong số học chính xác, không bắt buộc scale | Có thể giữ để đo pipeline chung. Sai số biểu diễn, tie và overhead vẫn có thể khác. Không coi thời gian đo được là chi phí cây thuần. |
| Dummy, PCA, LDA | Dummy chịu cùng overhead. Không dùng hai phép chiếu trên WDBC | Dummy làm mốc chi phí cố định. PCA rất nhạy thang đo. LDA cần chẩn đoán như V3. |

**Giới hạn 5.000** — Tỷ lệ 1/12 giúp giữ được CV, cùng tập con và ngân sách cho các phương pháp tốn kém. Mỗi lớp chỉ có khoảng 452–562 mẫu, với 784 cột. Phân bố lớp được bảo toàn gần đúng, độ đa dạng chữ viết chưa chắc được bảo toàn. Không gọi đây là benchmark huấn luyện đủ 60.000 ảnh. Không suy ra thứ hạng ở quy mô đầy đủ.

**Độ phủ lưới** — `src/models.py:10–52`, `src/evaluation.py:35–57`. Đếm bằng `ParameterGrid` và kiểm tra `ParameterSampler` của 1.6.1 trên ba seed. Vì tất cả miền là danh sách, [RandomizedSearchCV](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.RandomizedSearchCV.html) lấy không hoàn lại. “Chung/có mặt” là kích thước giao/hợp các tập ứng viên qua ba seed, không phải số fold.

| Model | Miền | Đã xét / có thể mỗi seed | Chung / có mặt | Nhận định |
|---|---|---:|---:|---|
| Gaussian NB | smoothing 1e−11, 1e−9, 1e−7, 1e−5 | 4/4 | 4/4 | Bao phủ rộng theo log, bước thô. Xem chạm biên trên pixel thưa. |
| Logistic | C 0,01 / 0,1 / 1 / 10, L2, lbfgs | 4/4 | 4/4 | Đủ cho baseline. C nhỏ hơn có lý nếu thắng sát biên ở mốc nhỏ. |
| Linear SVM WDBC | C 0,001 đến 10, bước ×10 | 5/5 | 5/5 | Đủ bậc để khảo sát, lưu C theo mức nhiễu. |
| Linear SVM MNIST | C 0,0001 / 0,001 / 0,01 | 3/3 | 3/3 | Lý do runtime rõ. Có nguy cơ quá hẹp sau nén. |
| Tree | depth 3/8/không chặn, leaf 1/4, split 2/10 | 8/12 | 4/11 | Các ràng buộc leaf và split có thể cho cây tương đương. |
| Forest | 50/100 cây, depth 8/không chặn, features sqrt/0,5, leaf 1/3 | 8/16 | 4/12 | Độ phủ thấp nhất, xét một nửa số cột mỗi nút có thể đắt trên MNIST. |
| AdaBoost | 25/50/100 stump, learning rate 0,1/0,5/1 | 8/9 | 7/9 | Gần vét cạn. Đọc đồng thời learning rate và số vòng thực. |
| Dummy | Không có hyperparameter | 1/1 | 1/1 | CV dư về lý thuyết nhưng đơn giản và đồng nhất giao thức. |

Ngân sách là **trần số tổ hợp**, khác số phép tính, độ rộng không gian và thời gian. Không cần ép đủ tám lượt hay đổi sang Grid Search cho miền đã vét hết. Giữ 3-fold stratified, CV Macro-F1 trung bình không trọng số, refit trên toàn subset. Nếu hòa, thứ tự ứng viên có thể quyết định người thắng. Nên báo các ứng viên gần nhau và cách xử lý hòa. Nếu muốn tách ngẫu nhiên tìm kiếm, cố định danh sách ứng viên cho từng họ qua seed hoặc thay riêng seed tìm kiếm trong kiểm tra độ nhạy.

Điểm CV tốt nhất thường lạc quan vì chọn cực đại có nhiễu. Test tách riêng vẫn đánh giá được quy trình chọn trên train nếu giao thức đã cố định. [Cawley và Talbot, 2010](https://jmlr.org/papers/v11/cawley10a.html) phân tích hiện tượng này. Chưa cần nested CV cho toàn dự án. Chỉ cân nhắc outer CV trên WDBC khi mục tiêu đổi thành hiệu năng kỳ vọng của quy trình chọn mô hình qua nhiều split và nguồn lực cho phép. Một lần chạy lại trên chính test đã xem không tạo test mới độc lập.

### C.5. Metrics, chi phí và đơn vị suy luận

**Điểm phân loại** — `src/evaluation.py:17–25,65–85`. Accuracy đúng, dễ chuyển thành số lỗi. Macro-F1 là trung bình F1 từng lớp, không phải F1 của hai trung bình precision và recall. Mỗi lớp một trọng số phù hợp cả hai bài toán. Macro-F1 vẫn phụ thuộc tỷ lệ lớp, threshold và cách mô hình đưa ra nhãn. Hiện không xuất riêng precision/recall. Nên thêm precision, recall, support cho malignant = 0 từ `truth/pred`, ghi rõ quy tắc mẫu số 0. Có thể thêm confusion matrix chuẩn hóa theo hàng bên cạnh số đếm để chỉ ra lớp bị bỏ sót. Không cần biến mọi metric phụ thành tiêu chí tuning.

**ROC-AUC** — Nhị phân chấm cột `classes_[1]`, ở đây benign = 1. Đổi sang malignant cần đảo cả nhãn và hướng score, với hai xác suất bù nhau hoặc hai margin đối dấu sẽ giữ AUC. Với MNIST, tính mười AUC nhị phân $1[y=k]$ theo đúng thứ tự lớp rồi lấy trung bình đều. Cách này hợp lệ cho score OvR của SVM. `[-s,s]` của SVM nhị phân đúng hướng. Các model còn lại dùng `predict_proba`. [API ROC-AUC](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.roc_auc_score.html) yêu cầu hàng xác suất tổng 1 khi gọi trực tiếp chế độ multiclass. Đoạn mã gọi bài toán nhị phân từng lớp nên không vi phạm. AUC đánh giá xếp hạng, không chứng minh calibration hay F1 tốt ở quyết định mặc định.

**Thời gian** — `search_s` xấp xỉ thời gian `search.fit` trừ `refit_time_`, gồm cả quản lý CV, fit và chấm fold. `training_s` là refit toàn pipeline, gồm impute, scale, fit/transform giảm chiều và classifier. `inference_s` gồm biến đổi và predict toàn batch, không gồm tải dữ liệu, ghi đĩa, tính score AUC riêng hay vẽ. Không cần cộng lại PCA/LDA lần nữa. Với pipeline không bật cache, CV lặp fit reducer theo từng ứng viên. `threadpool_info()` trên máy review nhận ra OpenMP, NumPy báo Accelerate trong build, chưa đo được số luồng Accelerate thực thi. Xem [thảo luận của threadpoolctl](https://github.com/joblib/threadpoolctl/issues/135). Đối chiếu chi phí trong một dataset trên cùng máy. Tránh so trực tiếp 114 với 10.000 quan sát.

**Nguồn biến thiên** — `src/main.py:62–90`, `src/evaluation.py:30–53,166–179`. Báo $\bar x$ và $s=\sqrt{\sum_s(x_s-\bar x)^2/(S-1)}$ là mô tả phù hợp. Với ba lần lặp chỉ có hai bậc tự do cho SD, ước lượng rất dao động. Một seed cho SD trống là đúng. Độc lập của các phép rút ngẫu nhiên có điều kiện trên bộ dữ liệu có sẵn khác với có ba tập quan sát mới độc lập.

| Nguồn | Hiện thay đổi gì | Cách khảo sát riêng nếu cần |
|---|---|---|
| Mẫu train | WDBC đổi split, B2 đổi prefix. MNIST đổi subset | Giữ test và seed thuật toán, thay thứ tự lấy mẫu. |
| Ngẫu nhiên estimator | Bootstrap, chọn feature và tie của cây. L-BFGS và full SVD không có khởi tạo ngẫu nhiên do seed này | Giữ train, tham số và fold, đổi riêng seed estimator có ngẫu nhiên. |
| Mẫu test | WDBC đổi test cùng với train, MNIST cố định | Ghép cặp theo ID, bootstrap test có điều kiện trên các estimator đã fit. |
| Chọn hyperparameter | Fold, ứng viên một phần và nhãn validation cùng thay | Trên một train, thay riêng seed CV hoặc danh sách ứng viên. |
| Mask nhãn sai | Mỗi split một hoán vị, các mức lồng nhau | Nhiều mask trong cùng split, lấy trung bình trong split trước khi so split. |

**Ghép cặp và kiểm định** — `src/evaluation.py:113–118,129–163,182–225` và `src/main.py:101–102`.

1. Hiệu chính cần báo là $F1_A-F1_B$ trên cùng test, kèm dấu và đơn vị điểm F1. Với B4 báo $F1_{s,0}-F1_{s,r}$ trước khi tổng hợp. Nếu so độ bền giữa A và B, tính tiếp $\Delta_{A,s,r}-\Delta_{B,s,r}$. SD của hiệu cần covariance, không được trừ hai SD.
2. `paired` tái lấy mẫu cùng chỉ số test cho truth, A, B trong 1.000 lần, tính phân vị 2,5 và 97,5%. [Nguyên tắc paired bootstrap](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.stats.bootstrap.html) phù hợp nếu đơn vị test là các quan sát đủ độc lập và đại diện. Đây là CI từng cặp cho mô hình đã fit, không chứa biến thiên train/tuning và không đồng thời cho mọi cặp. Nếu mục tiêu cố định tỷ lệ lớp có thể bootstrap phân tầng theo truth. Nếu có nhóm phụ thuộc cần resample theo nhóm. WDBC nhỏ và ít lỗi có thể cho CI rời rạc. Tăng số bootstrap chỉ giảm nhiễu Monte Carlo.
3. Hàm score dùng confusion matrix qua `k*y+pred`, đúng với nhãn liên tiếp từ 0 và đầy đủ lớp của hai nguồn. Mẫu bootstrap thiếu lớp cả thật lẫn dự đoán nhận F1 lớp đó bằng 0 theo tập lớp cố định. Khi so với sklearn cần `labels=classes, zero_division=0`. Dữ liệu mới có mã lớp không liên tiếp cần mã hóa trước.
4. [McNemar exact](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) dùng $u$ đúng riêng A, $v$ đúng riêng B. Dưới giả thuyết hai xác suất bất đồng bằng nhau và các cặp mẫu độc lập, $u\mid(u+v)\sim\mathrm{Binom}(u+v,1/2)$. `binomtest` hai phía đúng, không bất đồng thì p = 1. Kiểm định này nói về xác suất **đúng/sai** biên, kể cả khi phân loại 10 lớp. Không kiểm định Macro-F1, AUC hay thời gian. Nên đặt tên rõ các cột p cạnh CI của F1.
5. [Holm](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) sắp p tăng, nhân $m-i+1$ cho thứ hạng i từ 1, lấy cực đại tích lũy, chặn ở 1 rồi hoàn thứ tự. Mã đúng. Family hiện là NB–Logistic, Tree–Forest, Tree–AdaBoost trong mỗi dataset × condition × seed B1. Mặc định 6 family, tối đa 18 p-value. Không kiểm soát chung việc chọn cặp hoặc seed thuận lợi sau khi xem cả báo cáo. Nếu phát biểu chung, chốt trước family tương ứng hoặc giữ mô tả thăm dò. Không chọn riêng p nhỏ nhất.
6. [Demšar, 2006](https://jmlr.org/papers/v7/demsar06a.html) bàn về so sánh trên nhiều dataset. Hai nguồn và ba seed phụ thuộc không tạo sáu dataset độc lập. Tránh t-test trên ba seed, gộp 30.000 dòng MNIST thành mẫu độc lập hay dùng Friedman/Nemenyi theo các mốc lồng nhau. Nếu cần CI cho **trung bình hiệu có điều kiện trên ba cặp fit MNIST**, resample cùng ID test một lần cho cả ba seed ở mỗi lượt rồi lấy trung bình hiệu. Với WDBC nên giữ kết quả từng split trừ khi thiết kế lại đơn vị lấy mẫu.
7. Ý nghĩa thực tế nên diễn đạt bằng điểm F1, số lỗi trên cùng batch, recall lớp quan tâm và chi phí bổ sung. Một p nhỏ không bảo đảm chênh lệch có giá trị thực tế. CI chứa 0 không chứng minh tương đương. Chỉ đặt biên tương đương khi nhóm có lý do học thuật hoặc ứng dụng cụ thể.

## D. Benchmark-by-Benchmark Assessment

Các giả thuyết dưới đây là cách cụ thể hóa RQ cho lần đánh giá tiếp theo. Nhóm đã thấy bảng lịch sử, vì vậy cần ghi nhận chúng là giả thuyết đề xuất sau khi xem dữ liệu. Những kiểm tra tiếp theo trên cùng test là kiểm tra độ lặp lại, không phải xác nhận độc lập.

### B1 · Overall Performance — Minor revision

**RQ1.** Với cùng tập con, fold, pipeline tiền xử lý và trần tuning, mỗi phương pháp đạt Macro-F1 bao nhiêu và tốn bao lâu để chọn cấu hình, refit và dự đoán trên từng nguồn?

- **Động cơ và H1** — Trung bình hóa cây có thể giảm thành phần phương sai riêng của cây. Kỳ vọng Forest cao hơn Tree về Macro-F1 trung bình trong mỗi nguồn, với chi phí refit lớn hơn. AdaBoost với stump là đối chiếu riêng. Không giả định mọi ensemble luôn tốt hơn.
- **Biến** — Độc lập là pipeline classifier. Phụ thuộc là F1, Accuracy, AUC, lỗi theo lớp và thời gian. Phân tích theo từng dataset. Kiểm soát subset 455/5.000, test 114/10.000, fold, score và giới hạn luồng yêu cầu. Dummy mode train là đối chứng cần giữ. Xem `src/benchmarks.py:6–11`, `README.md:46–53`.
- **Quan sát** — `docs/RESULTS.md:40–62,132`. WDBC SVM 0,97799, Logistic 0,97477. Accuracy làm tròn tương ứng tổng 7 và 8 lượt lỗi trên 342 lượt đánh giá có chồng lặp. Đây **không** phải số bất đồng cần cho McNemar. Forest hơn Tree 0,01915 trên WDBC và 0,16709 trên MNIST. AdaBoost hơn Tree 0,02199 trên WDBC nhưng kém 0,06107 trên MNIST. MNIST Forest hơn Logistic 0,03438, refit 0,91847 so với 0,25189 giây, predict 0,08571 so với 0,02759 giây.
- **Giải thích và giới hạn** — Kết quả phù hợp với lợi ích của trung bình hóa và giới hạn biểu diễn stump trên pixel, nhưng độ sâu, random feature, bootstrap, trọng số, số vòng, lưới và số lớp đều khác. AUC MNIST của AdaBoost 0,94302 cao hơn Tree 0,90638 trong khi F1 thấp hơn, có thể do xếp hạng từng lớp khác argmax. Không đủ để suy ra xác suất được hiệu chuẩn tốt.
- **Kiểm tra tiếp** — Báo ba cặp dự kiến và chênh lệch theo seed. Đọc confusion matrix và scatter F1–chi phí cùng bảng search. Chỉ khi muốn kết luận về một cơ chế mới cần đối chứng thay đúng một yếu tố với base learner phù hợp. Giữ thiết kế hiện tại cho so sánh pipeline.

### B2 · Sample Efficiency — Minor revision

**RQ2.** Ở mỗi cỡ $n$, $D_s(n)=F1_{\rm GNB,s}(n)-F1_{\rm LR,s}(n)$ có dấu gì và mỗi pipeline tăng bao nhiêu điểm từ mốc nhỏ nhất tới mốc lớn nhất?

- **Động cơ và H2** — Kiểm tra kỳ vọng ban đầu $D(n_{\min})>0$ và mức tăng từ đầu đến cuối của Logistic lớn hơn NB. Phân biệt lợi thế ở cùng n, tốc độ tiến tới hiệu năng riêng và giới hạn tiệm cận. Điểm cuối đo được không đại diện chắc chắn cho giới hạn đó.
- **Biến** — Thay model và cỡ WDBC 50/100/200/300/455, MNIST 100/500/1.000/2.000/5.000. Theo dõi F1, chênh lệch, Accuracy, refit. Giữ test, thứ tự lấy mẫu stratified và ngân sách mỗi model. `src/benchmarks.py:14–27` cùng `src/preprocessing.py:11–27` bảo đảm lồng theo prefix. Tuning lại mỗi mốc là đúng để tránh lấy cấu hình học từ các hàng ngoài subset. Fold thay theo n, hai điểm liền kề có tương quan.
- **Điều kiện lý thuyết** — [Ng và Jordan, NeurIPS 2001, mục 2–3 và định lý 4](https://papers.nips.cc/paper/2001/file/7b7a53e239400a13bd6be6c91c4f6c4e-Paper.pdf) xét phân loại nhị phân, sai số 0–1 và điều kiện để tiếp cận sai số tiệm cận của chính mô hình. Phân tích liên tục có đầu vào bị chặn, phương sai từng chiều chung giữa hai lớp, prior và variance không suy biến, cùng điều kiện kiểm soát khối lượng gần biên. Các tốc độ theo chiều thường trích không bảo đảm NB thắng ở một n cụ thể. Ở đây GNB có variance riêng theo lớp, Logistic có L2 được chọn bằng CV, MNIST có 10 lớp, metric chính là Macro-F1. [Zheng và cộng sự, 2023](https://proceedings.mlr.press/v202/zheng23f.html) mở rộng phân tích multiclass với điều kiện riêng, cũng không cho ngưỡng giao nhau của hai đường này.
- **Quan sát** — `docs/RESULTS.md:64–92,134`. D ở mốc đầu WDBC là −0,04285 và MNIST −0,18780. Logistic cao hơn ở cả 10 mốc khi so trung bình. MNIST Logistic tăng 0,19433, NB tăng 0,04276, đỉnh NB 0,60853 ± 0,05584 ở 1.000 rồi còn 0,56757 ở 5.000. WDBC Logistic 0,97477 ở cả 50 và 455 sau làm tròn nhưng SD 0,01453 và 0,00552 khác nhau. Mức tăng WDBC của NB là 0,00865, lớn hơn mức tăng hiển thị của Logistic. H2 không được ủng hộ ở mốc đầu, vế mức tăng chỉ phù hợp MNIST.
- **Giải thích và giới hạn** — Tín hiệu tuyến tính mạnh, hiệu ứng trần trên WDBC, mật độ pixel nhiều số 0, tương quan trong lớp, smoothing hoặc việc chọn C có thể góp phần. Ba prefix không cô lập các nguyên nhân. Không tuyên bố thêm dữ liệu làm NB kém đi trong kỳ vọng hay Logistic đã bão hòa.
- **Kiểm tra tiếp** — Vẽ từng đường seed và D theo n, log số cột variance bằng 0 trong lớp và ứng viên được chọn. Nếu cần tăng độ chính xác ở mốc nhỏ, thêm thứ tự lấy mẫu trên cùng split. Không cần đổi model hoặc thêm mốc quá nhỏ khi số mẫu mỗi lớp trong fold đã ít.

### B3 · Dimensionality Reduction — Minor revision cho so sánh ở 9 chiều

**RQ3a.** Cùng 9 chiều, LDA và PCA chênh nhau bao nhiêu F1 và chi phí với mỗi classifier? Mỗi lựa chọn mất bao nhiêu so với Original? **RQ3b tùy chọn.** Với mục tiêu chi phí định trước, PCA cần bao nhiêu chiều để đạt mức chất lượng chấp nhận được?

- **Động cơ và H3** — LDA sử dụng nhãn, kỳ vọng LDA-9 cao hơn PCA-9 trên hai classifier tuyến tính. Giảm chiều có thể rút ngắn fit bộ phân loại nhưng tổng refit còn phụ thuộc chi phí học phép chiếu. Kỳ vọng lợi ích runtime khác nhau theo solver.
- **Biến** — Biểu diễn Original 784, PCA-9, LDA-9 và classifier Logistic/SVM. Đo F1, Accuracy, search/refit/predict, số chiều thực, tỷ lệ variance PCA như chẩn đoán. Cố định train/test, fold, xử lý trước chiếu và lưới từng classifier (`src/benchmarks.py:30–42`, `src/preprocessing.py:41–61`). Fit LDA và PCA bên trong fold là đúng. Phép chiếu supervised có thêm thông tin nhãn hợp lệ. Chín là ngân sách đầu ra bằng nhau, không bằng nhau về thông tin, chi phí hay số bậc tự do.
- **Quan sát** — `docs/RESULTS.md:94–103,136`. LDA hơn PCA 0,06647 với Logistic và 0,09841 với SVM. So với Original, LDA mất 0,05635 và 0,04311, PCA mất 0,12282 và 0,14152. SVM refit 9,95852 → 0,28848 giây với LDA, Logistic 0,25189 → 0,29159. Predict Logistic 0,02759 → 0,02894 giây. PCA-9 giữ 28,69% variance ở seed 42, đã kiểm chứng riêng ở V3.
- **Giải thích và giới hạn** — Hướng nhiều variance không nhất thiết tách lớp tốt. LDA tối ưu tiêu chuẩn có nhãn khác PCA, đồng thời thay scale, conditioning, C hiệu dụng và độ nhạy ngoại lệ. Hình 2D chỉ chứa hai tọa độ đầu. Chưa đo margin, số bước hay chi phí từng bước của solver. Chưa thể kết luận số chiều tối ưu, nén luôn nhanh hơn hoặc LDA luôn hơn PCA.
- **Kiểm tra tiếp** — Giữ RQ3a làm chính, kiểm tra F02 và F06. Nếu nhận RQ3b, khảo sát thêm một vài mốc PCA định trước như 32 và 64, giữ Original. Chọn q và C trong train theo tiêu chí đã công bố, thí dụ q nhỏ nhất thỏa mức giảm F1 cho phép và ngân sách thời gian. Nếu không có ngưỡng có căn cứ, báo đường đánh đổi trên validation. Không chọn q từ cực đại trên test.

### B4 · Label Noise Robustness — Minor revision cho đánh giá quy trình huấn luyện lại

**RQ4.** Khi chỉ có nhãn train và validation bị lật đối xứng, từng pipeline sau tuning mất bao nhiêu Macro-F1 trên test sạch và còn đạt bao nhiêu F1 tuyệt đối?

- **Động cơ và H4** — Cây đơn có thể khớp nhãn sai. Kỳ vọng $\Delta_{\rm Forest}<\Delta_{\rm Tree}$ tại mốc chính 30%. Kỳ vọng phụ $\Delta_{\rm AdaBoost}>\Delta_{\rm Forest}$ do cập nhật trọng số là giả thuyết có thể bị bác bỏ bằng quan sát trái chiều. Với SVM, theo dõi C và mức giảm, không gán tính bền cho riêng soft margin.
- **Biến** — Thay model và tỷ lệ yêu cầu 0/5/10/20/30%. Đo tỷ lệ thật, F1 sạch và nhiễu, Δ theo seed, Accuracy và độ phân tán. Giữ X, test sạch, cùng thứ tự, mask và nhãn giữa model tại mỗi mức. Lấy cố định số điểm không hoàn lại, xác suất biên mỗi mẫu như nhau, các sự kiện lật không độc lập Bernoulli. Không áp dụng cho noise phụ thuộc lớp, đặc trưng hoặc người gán nhãn. Xem `src/benchmarks.py:45–54`, `src/preprocessing.py:30–38`, `src/evaluation.py:30–42,166–175`.
- **Quan sát** — `docs/RESULTS.md:105–128,138`. Ở 30%, thứ tự F1 / Δ là SVM 0,95929 / 0,01870, AdaBoost 0,93459 / 0,03688, Forest 0,85657 / 0,11207, Tree 0,79892 / 0,15057. SD Δ Tree 0,13738. Ở 20% AdaBoost mất 0,05789 so với Forest 0,03074. Forest 5% có Δ −0,00311 ± 0,01410. SVM mất 0,02832 ở 5%, lớn hơn mức mất ở 30%. Không chọn riêng endpoint để mô tả cả đường.
- **Giải thích và giới hạn** — Giá trị âm chỉ nói điểm nhiễu cao hơn mốc sạch trong mẫu. Mức nền khác nhau cho khoảng suy giảm khác nhau. H4 chính phù hợp mean ở 30%, kỳ vọng phụ đảo chiều tại đó. Bootstrap cây, khả năng fit sai nhãn, thay C, learning rate, tập validation và ngẫu nhiên chọn model đều có thể góp phần. Một mask mỗi split không tách các hiệu ứng này. Không có đối chứng hard margin, bagging thuần hay mô hình chỉ thay cơ chế trọng số.
- **Kiểm tra tiếp** — Báo đường F1 và Δ với baseline, từng seed và số nhãn lật. Ưu tiên thêm mask trong split nếu robustness là kết luận trọng tâm. Phân tích C, depth, số stump được chọn. Đối chứng giữ fold hoặc tham số theo F05 chỉ cần cho câu hỏi cơ chế. Không dùng test sạch để chọn hyperparameter.

## E. Recommended Experimental Design

**Thiết kế tối thiểu để công bố kết quả của phiên bản mới** giữ `config.yaml:1–13`, hai nguồn và estimator. Một “lượt đánh giá” gồm tìm tham số và refit. Chi phí dưới đây là phần tăng thêm nếu chạy chung theo thứ tự B1 → B4, không phải số giây ước đoán. Mỗi lượt có $3c+1$ lần fit pipeline nếu có c ứng viên và mọi fold thành công. Tính đúng cả fit CV của Dummy.

| Benchmark | Research Question | Dataset | Models | Variables | Controls | Metrics | Expected Cost |
|---|---|---|---|---|---|---|---|
| B1 | RQ1, chênh điểm và chi phí theo nguồn | WDBC, MNIST-5k | Sáu model và Dummy | Classifier | Cùng train, test, fold trong seed, trần 8 | Macro-F1 chính, Accuracy, AUC, lỗi từng lớp, search/refit/predict | 42 lượt, 708 fit |
| B2 | RQ2, D(n) và mức tăng đầu–cuối | Cả hai | GNB, Logistic | 5 cỡ mỗi nguồn × model | Prefix cùng seed, cùng test, tuning từng cỡ | Macro-F1, D, Accuracy, refit | 60 dòng, thêm 48 lượt, 624 fit |
| B3 | RQ3a, nén còn 9 chiều | MNIST-5k | Logistic, Linear SVM | Original, PCA-9, LDA-9 | Cùng subset, fold, lưới theo model, projection trong CV | Macro-F1, hiệu theo cặp, Accuracy, thời gian, chẩn đoán projection | 18 dòng, thêm 12 lượt, 138 fit, mỗi SVD đắt |
| B4 | RQ4, mức mất và điểm còn lại khi retrain | WDBC | Linear SVM, Tree, Forest, AdaBoost | 5 mức × model | Test sạch, cùng mask trong seed, noisy CV | Macro-F1, Δ theo seed, Accuracy, actual noise | 60 dòng, thêm 48 lượt, 1.092 fit trên bảng nhỏ |

**Kiểm tra kế toán** — 42 + 60 + 18 + 60 = 180 dòng. Mỗi seed dùng lại 4 endpoint B2, 2 Original B3 và 4 baseline B4. Các bản sao chỉ phục vụ các câu hỏi tương ứng. Tổng 150 lượt, 2.412 fit CV và 150 refit. Chạy bốn lệnh riêng sẽ làm 180 lượt đánh giá và thay `latest` sau mỗi lệnh. Khi ghép phải phân biệt phép fit thật và dòng báo cáo, không cộng các bản sao thời gian vào chi phí chạy chung. `summarize` có benchmark trong khóa, `comparisons` chỉ dùng B1 nên không có nhân đôi mặc định. `rank` tính trong condition. Ở B3, mỗi không gian có condition khác, rank so model trong không gian đó, không xếp hạng các phép chiếu cho cùng model.

### E.1. Việc cần làm trước khi chốt số

1. Lập bảng kế hoạch trước khi xem thêm test. Ghi rõ RQ, biến chính, chiều tính hiệu, cặp chính, 30% là mốc đã được nhấn mạnh trong tài liệu cũ, các mức còn lại vẫn phải báo. Phân biệt giả thuyết ban đầu và phân tích sau khi xem bảng. Chốt tiêu chí practical significance theo bài toán, hoặc chỉ báo độ lớn nếu chưa có ngưỡng.
2. Lưu cấu hình đã chuẩn hóa, commit, thư viện, CPU/BLAS, ID split và fold, ứng viên, tham số tốt, warning, `fit_id`, `job`. Không chấp nhận lỗi không hữu hạn, chiều sai hoặc cặp thiếu. Điều tra cảnh báo có khả năng đổi nghiệm trước khi xác nhận job.
3. Giữ test ngoài tuning. Dùng một lần chọn theo CV Macro-F1, report test cho toàn bộ điều kiện định trước kể cả kết quả bất lợi. Nếu đo tốc độ là kết luận chính, nêu quy trình đo lặp, cùng máy và tải tương đương. Giữ các mốc B1 dùng chung khi mọi thuộc tính fit khớp.
4. Đối chiếu số lượng job và ID, tính lại metrics từ dự đoán, mean/SD/Δ từ raw. Báo từng seed bên cạnh bảng chính. Giữ McNemar riêng cho correctness và CI riêng cho Macro-F1. Không yêu cầu mọi nghiên cứu mô tả phải có kiểm định.
5. Phát hành kèm gói kết quả bất biến hoặc đường dẫn có checksum. Nếu chỉ lưu nội bộ, ít nhất phải có bản đối chiếu để giảng viên kiểm tra. Chỉ gắn nhãn “kết quả phiên bản mới” sau khi xác nhận gói này.

### E.2. Mở rộng tùy chọn có giới hạn

| Câu hỏi bổ sung | Thay đổi có kiểm soát | Chi phí tăng với ba seed và lưới hiện tại |
|---|---|---|
| B4 phụ thuộc mask bao nhiêu? | Thêm một hoán vị độc lập trong mỗi split, giữ nguyên baseline, fold theo giao thức B4 và cùng mask giữa model. Vẫn xem split là cấp tổng hợp cao hơn. | 48 lượt bổ sung, 1.092 fit WDBC. Có thể chỉ làm 30% nếu ghi trước mục tiêu này, 12 lượt, 273 fit. |
| B2 có nhạy ở mốc nhỏ nhất? | Thêm một prefix độc lập theo thứ tự rút khác trên mỗi split cho hai model ở mốc đầu. | 12 lượt, 156 fit nhỏ. |
| B3 có cần nhiều chiều PCA hơn? | Thêm q = 32 và 64 cho hai model nếu nhận RQ3b. Không thay LDA-9. | 12 lượt, 138 fit nếu đánh giá từng q như điều kiện riêng. Chọn q trong CV chung cần tính lại số refit. |
| B3 có phụ thuộc scale? | Trên train so pipeline thêm scaler sau projection, cùng CV và ngân sách. Không chọn kiểu chuẩn hóa bằng điểm test. | Tối đa thêm 12 lượt và 138 fit nếu lặp cả hai phép chiếu và model. |

Không cần thực hiện đồng thời các nhánh này. Ưu tiên B4 nếu bảo vệ tính bền, B2 nếu bảo vệ sample efficiency. Chưa có lý do bắt buộc tăng số dataset, thêm thuật toán hoặc viết lại sklearn.

## F. Suggested Repository Improvements

**Giữ cấu trúc phẳng hiện tại.** Các tên hàm thể hiện khá rõ luồng. `Split` có type hints, phần lớn hàm điều phối và tuple `(row, arrays)` chưa mô tả đầy đủ kiểu và khóa. Tập trung chú thích hợp đồng ở ranh giới module. Không cần chia thành package cho từng estimator hoặc thêm hệ thống theo dõi bên ngoài.

| Tệp | Quyết định và lý do |
|---|---|
| `src/main.py:24–55,58–108,111–145` | Sửa validation, snapshot lúc bắt đầu, lưu metadata và trạng thái từng run. Giữ CLI loại trừ lẫn nhau, lọc dataset B3/B4, vùng tạm và cơ chế phục hồi. Nếu tách, chỉ tách phần lưu/xác thực run khi thêm resume làm hàm quá dài. |
| `src/datasets.py:17–38,41–94` | Giữ dataclass, split, URL và checksum. Ghi ID có partition, kiểm tra chéo một lần và lưu class counts. File cache hỏng hiện báo lỗi đúng, nên hướng dẫn cách tải lại. Tránh tải lại và quét trùng toàn bộ MNIST mỗi seed nếu profiling cho thấy đáng kể. |
| `src/models.py:10–52` | Giữ estimator và grid mặc định. Khi xuất manifest, lấy lưới hiệu lực từ `get_model` vì `PARAMETERS` không chứa ngoại lệ MNIST. Việc tạo các estimator chưa fit trong một dict có chi phí nhỏ, chưa cần factory phức tạp. |
| `src/preprocessing.py:11–61` | Giữ prefix, mask, median, scale và reducer trong pipeline. Thêm test bất biến. Chỉ thay biểu diễn khi có kết quả đối chứng. |
| `src/benchmarks.py:6–54` | Giữ bốn hàm riêng dễ giải thích. Bổ sung kiểm tra khóa fit trước reuse nếu cấu hình từng B bắt đầu khác nhau. Ba nhánh dùng lại ngắn, chưa cần cache tổng quát. |
| `src/evaluation.py:17–110,113–225` | Tách rõ tạo Δ khỏi tổng hợp, kiểm tra đủ cặp, thêm search và log hội tụ. Nếu phần thống kê tăng đáng kể, chuyển `holm`, `paired`, `comparisons` sang `src/statistics_utils.py`. Hiện chưa bắt buộc tách. |
| `src/visualization.py:34–57,60–206` | Giữ Agg, bảng màu, PDF/PNG và dựng lại từ tệp. Dùng chung kiểm tra schema với tổng hợp. Cải thiện caption, marker, đơn vị và xử lý một model. |
| `config.yaml:1–13` | Giữ giá trị chuẩn. Xác thực schema ở Python. Chỉ thêm khóa seed riêng, mức cao hoặc số lần đo nếu thực sự sử dụng. `high_noise.csv` hiện cố định 0,3 tại `main.py:103–105`, nên ghi rõ là bảng 30% thay vì mặc định đó là mức lớn nhất ở mọi cấu hình. |
| `requirements.txt:1–8`, `.gitignore:1–7` | Giữ pin trực tiếp và bỏ qua cache. Thêm thông tin phiên bản bắc cầu thực tế trong manifest. Không cần commit dataset hay mọi NPZ vào Git. |
| `README.md:64–83,121–162,175–185` | Chỉnh sơ đồ, lệnh chạy riêng, vị trí gói kết quả, cách vẽ và trích dẫn. Hướng dẫn venv từ root dùng được trong môi trường review. `--plot-only` còn cần đọc config hợp lệ và NPZ cho chẩn đoán. Không hứa đọc mọi schema cũ qua fallback `standard-v2` khi chưa thử. |
| `docs/THEORY.md:3–42`, `docs/RESULTS.md:3–38,130–140` | Giữ hai tệp. Thêm nguồn ngay cạnh luận điểm, điều kiện ở C.3, kết quả từng seed, bảng chênh lệch và giới hạn. Chuyển kiểm kê lịch sử xuống phụ lục để độc giả thấy nguồn bảng chính trước. |
| Thêm `tests/test_protocol.py` và `tests/test_results.py` | Test trên dữ liệu nhỏ, kiểm tra split, CV, reuse, Δ, bất đồng, Holm, thiếu cặp và vẽ lại. Có thể dùng `unittest` sẵn có. |
| Thêm vào đầu ra từng run | `manifest.json` hoặc YAML tương đương, bảng ứng viên CV, log cảnh báo, raw, summary, predictions và checksum. Chỉ giữ một nguồn sự thật cho fit, dùng ánh xạ khi cần. |

**Không đề xuất xóa tệp được theo dõi nào.** Bộ nhớ hiện phù hợp 5.000 mẫu, riêng một ma trận float64 5.000 × 784 xấp xỉ 31,36 MB trước các bản sao và workspace SVD. MNIST 60.000 × 784 ở uint8 xấp xỉ 47 MB. Refit và CV lặp lại full SVD có thể chiếm phần lớn tài nguyên B3. Không tăng `n_jobs` hoặc thêm cache biến đổi khi chưa đo được nút thắt. Không cache phép chiếu fit trên toàn train để dùng trong các fold. Bản sao NPZ cho mốc dùng chung là chi phí đĩa có thể chấp nhận ở quy mô này nếu có `fit_id`.

### F.1. Hình và tài liệu dùng trong báo cáo

`save` xuất PDF và PNG 300 DPI với tight layout, có thể dùng PDF qua `\includegraphics[width=\linewidth]{...}` trong LaTeX. Sáu ảnh smoke xem được nhãn, trục và legend ở kích thước xem thử. Chưa kiểm tra bản biên dịch bằng hình lịch sử. Dùng một caption mẫu như “Macro-F1 trên test MNIST 10.000 ảnh, train 5.000 ảnh. Điểm biểu diễn trung bình ba seed, thanh sai số là một SD mẫu. Ba seed dùng chung test.” Ghi rõ hình chẩn đoán lấy seed đầu theo thứ tự CSV, mặc định 42. Không diễn giải hình đó là kết quả trung bình.

| RQ | Hình nên ưu tiên | Cải thiện cụ thể |
|---|---|---|
| B1 | Biểu đồ điểm F1–chi phí và confusion matrix của cặp cần giải thích | Trục thời gian log khi chênh nhiều bậc, đơn vị s/batch hoặc µs/mẫu. Tên lớp WDBC thay 0/1. Trục màu chung khi so ma trận cùng chuẩn hóa. |
| B2 | Hai đường F1 theo số mẫu trên từng nguồn và điểm D(n) theo seed | Giữ tick đúng số mẫu, cân nhắc trục log cho MNIST. Không nối hai dataset. Tách SD và quan sát thật khi n nhỏ. |
| B3 | Original, PCA-9, LDA-9 theo model, cạnh bảng refit và predict | Với một model tính offset theo số series. Hình variance ghi rõ chỉ chín thành phần. Giữ toàn cảnh và zoom 1–99% từng trục, chú thích zoom không cắt dữ liệu chấm điểm. |
| B4 | Hai panel F1 và Δ, đường ngang ở Δ = 0 | Trục x là phần trăm yêu cầu, chú thích số lật thật. Marker và nét khác nhau để phân biệt khi in đen trắng, thể hiện từng seed khi chồng thanh SD. |

Thanh SD có thể vượt miền [0,1] khi vẽ F1. Không diễn giải chúng là khoảng xác suất, tránh cắt thanh làm mất thông tin. Với chỉ ba lần lặp, điểm rời từng seed thường hữu ích hơn thêm dải CI. Không cần đưa cả 30 hình vào báo cáo chính.

## G. Implementation Roadmap

Các phase là kế hoạch cho giai đoạn sau review. Mỗi task có tiêu chí nghiệm thu riêng. Các ước lượng có phần việc chung với mục C, không cộng hai lần. “No” vẫn cho phép dùng smoke test ngắn. Tất cả đường dẫn Python dưới đây thuộc `src/` nếu không ghi thư mục khác.

### Phase 1 · Correctness and Critical Fixes

Không có P0 đã chứng minh ở cấu hình chuẩn. Ưu tiên ngăn nhận nhầm bằng chứng và lỗi âm thầm.

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T01 | Tách số cũ và mới trong `README.md`, `docs/RESULTS.md`, sửa mô tả JSON và reuse | P1 | — | 1–2 giờ | Mỗi bảng có nguồn, trạng thái, giao thức timing hoặc ghi rõ chưa biết | So sơ đồ và tên trường với `save_results` | No |
| T02 | Chặn cấu hình lỗi trong `main.py`, `benchmarks.py` và lưu snapshot sớm | P2 | — | 2–3 giờ | Nhận cấu hình chuẩn, từ chối các biến thể F08 trước fit | Test YAML nhỏ và thay dict khác tệp trên đĩa | No |
| T03 | Ghi và xử lý cảnh báo, kiểm tra toàn projection trong `evaluation.py`, `preprocessing.py` | P1 | T02 | 3–5 giờ | Có log theo job, không nhận nonfinite, nêu cách xử lý khi chưa hội tụ hoặc projection cực đoan | Lặp V3 trên train/validation, dùng case ép solver dừng sớm, đối chiếu phép chiếu | Partial |
| T04 | Chống thiếu cặp, trùng seed và phụ thuộc vào sửa DataFrame tại chỗ trong `evaluation.py`, `main.py` | P2 | T02 | 1–2 giờ | Từ chối hàng thiếu/trùng, raw và summary có Δ đúng | Test tay bảng 2 seed có Δ âm, bỏ một baseline như F09 | No |

### Phase 2 · Experimental Design

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T05 | Ghi RQ, contrast, giả thuyết, endpoint, biến kiểm soát và tiêu chí thực tế trong `README.md`, `docs/RESULTS.md` | P1 | T01 | 2 giờ | Mỗi RQ ánh xạ tới biến và bảng, ghi rõ B4 dùng noisy CV và B3 chỉ q = 9 | Đối chiếu D với `config.yaml` và `benchmarks.py` | No |
| T06 | Ghi lịch sử tuning, số vòng, thời gian và batch trong `models.py`, `evaluation.py` | P2 | T03, T05 | 2–4 giờ | Có điểm từng fold, cờ sát biên, search/refit/predict riêng và thời gian đo lặp nếu cần | Đối chiếu C.4, kiểm tra score chọn khớp CV và đơn vị thời gian | Partial nếu thêm phép đo |
| T07 | Lưu ID train/test, fold, mask và `fit_id` trong `datasets.py`, `evaluation.py`, `main.py` | P2 | T02, T05 | 2–3 giờ | Cùng fit có cùng ID, không ghép hai thứ tự mẫu khác nhau | Hoán đổi hai ID cùng nhãn, kiểm tra phát hiện sai cặp | Partial nếu thiếu ID |

### Phase 3 · Statistical Reliability

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T08 | Xuất hiệu theo seed, cột p McNemar và CI F1 phân biệt, family Holm rõ trong `evaluation.py`, `docs/RESULTS.md` | P1 | T04, T05, T07 | 2–4 giờ | Có đơn vị mẫu, chiều A−B, số bất đồng, CI có điều kiện, không gộp test lặp | Test V4, hoán A/B, xác nhận p bất biến và hiệu đổi dấu | No với NPZ |
| T09 | Thêm recall, precision malignant và bảng chi phí trong `evaluation.py`, `visualization.py` | P2 | T06, T08 | 1–2 giờ | Lớp 0 đúng hướng, mức noise thật và số seed có mặt | Đối chiếu ma trận nhầm lẫn và count CSV | No với raw/NPZ |

### Phase 4 · Code Quality and Reproducibility

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T10 | Thêm manifest bất biến và tách lưu khỏi vẽ trong `main.py` | P1 | T02, T03, T07 | 2–4 giờ | Ghi commit, config, thư viện, CPU, backend, ID và trạng thái. Lỗi vẽ không mất số đã lưu | Giả lập lỗi vẽ, vẽ lại từ run, kiểm tra giữ run trước | No |
| T11 | Thêm `tests/test_protocol.py`, `tests/test_results.py` cho bốn B và tính tương đương | P2 | T04, T07–T10 | 3–5 giờ | Subset và mask lồng nhau, không fit ngoài fold, chạy chung/riêng khớp bỏ timing, có test một seed | Dữ liệu tổng hợp như V4, đánh dấu ID hàng fit, chạy test offline | No |
| T12 | Nếu công bố số mới, khóa commit và chạy một lượt chuẩn tới thư mục riêng qua `main.py`, `config.yaml` | P1 | T01–T11 | 1–2 giờ giám sát và giờ máy | 180 job, 150 fit ID, 60 dòng summary, 18 hàng so sánh, đủ NPZ, không còn cảnh báo chưa phân loại | Tính lại metrics, Δ, rank, SD, đối chiếu mốc reuse và checksum | Yes, B1–B4 trong giai đoạn sau |

### Phase 5 · Visualization and Documentation

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T13 | Sửa công thức và nguồn tại `docs/THEORY.md`, `README.md` | P2 | T05 | 2–3 giờ | Nêu đúng điều kiện NB, mục tiêu SVM, SAMME, hạng LDA, đúng trích dẫn | Đọc đối chiếu C.3 và tài liệu 1.6.1 | No |
| T14 | Chỉnh biểu đồ, caption và bảng theo F.1 trong `visualization.py`, `docs/RESULTS.md` | P2 | T08, T09, T10, T12 nếu dùng số mới | 2–4 giờ | Hiểu độc lập seed/SD, lớp, đơn vị, đủ cả quan sát trái giả thuyết | Vẽ lại từ tệp, xem PDF ở khổ in và kiểm tra tick một model | No |

### Phase 6 · Optional Research Extensions

| ID | Mục tiêu, tệp và thay đổi | Priority | Phụ thuộc | Công sức | Nghiệm thu | Xác minh | Chạy lại |
|---|---|---|---|---|---|---|---|
| T15 | Tách biến thiên mask B4 hoặc prefix B2 trong `config.yaml`, `benchmarks.py`, `evaluation.py` | P2 nếu cần suy luận mạnh | T05, T07, T08, T11 | 3–5 giờ | Giữ split, thay đúng một nguồn, không nhân bản baseline thành quan sát | Kiểm tra ID, mask chung giữa model và trung bình trong split | Partial, chỉ nhánh chọn |
| T16 | Trả lời RQ3b trong `config.yaml`, `benchmarks.py`, `evaluation.py`, `visualization.py` | P3 | T03, T05, T06, T11 | 3–5 giờ | q chọn trên train, công bố quy tắc chi phí, không chọn q bằng test | Kiểm tra fold của reducer, bảng F1–chi phí từng q | Partial, B3 |

## H. Top 10 Highest-Impact Improvements

Thứ tự ưu tiên cân đối rủi ro kết luận sai, lợi ích học thuật, giá sửa và chi phí tính toán. Không yêu cầu triển khai các nhánh tùy chọn để đạt mức đồ án tốt.

| Hạng | Cải tiến | Giá trị và chi phí |
|---:|---|---|
| 1 | Phân biệt bảng lịch sử, ghi nguồn và khóa giao thức mới, T01/T05 | Ngăn gán nhầm thành tích. Chi phí thấp, không fit. |
| 2 | Điều tra warning và LDA bằng validation, T03 | Bằng chứng ngoại lệ đã có. Chi phí vừa, chỉ cần kiểm tra nhánh liên quan trước. |
| 3 | Bảo toàn ID, config, môi trường, cảnh báo và gói kết quả, T07/T10 | Giúp tái tạo và xác nhận cặp. Chi phí thấp hơn chạy lại vì mất tệp. |
| 4 | Kiểm tra thiếu cặp, trùng mốc, tính tương đương và cấu hình, T02/T04/T11 | Loại lỗi âm thầm, test nhỏ chạy offline. |
| 5 | Báo hiệu từng seed và giới hạn suy luận cùng p, CI đúng nghĩa, T08 | Tăng giá trị học thuật, không cần train lại nếu còn NPZ. |
| 6 | Ghi độ phủ lưới, hội tụ và tổng chi phí, T06 | Phân biệt lợi ích thuật toán và ngân sách, không mở rộng lưới mặc định. |
| 7 | Chốt một gói kết quả mới nếu cần bảo vệ số của mã hiện tại, T12 | Bằng chứng trực tiếp mạnh nhất, chi phí máy cao nên làm sau các kiểm tra trước. |
| 8 | Bổ sung điều kiện lý thuyết và giới hạn cơ chế, T13 | Giải quyết câu hỏi phản biện bằng tài liệu, không tốn giờ máy. |
| 9 | Bổ sung lỗi theo lớp, caption và hình theo RQ, T09/T14 | Tận dụng dữ liệu đã lưu, giúp đọc và bảo vệ bảng. |
| 10 | Lặp mask B4 trong split nếu cần khẳng định độ bền, T15 | Giá trị cao khi Tree dao động lớn, nhưng cần thêm fit. Ưu tiên sau khi xác định trọng tâm. |

## I. Potential Oral Defense Questions

Các câu trả lời dưới đây dùng đúng mức bằng chứng hiện có. Khi có một run đã xác nhận, thay số lịch sử bằng số kèm mã run tương ứng.

| # | Câu hỏi và lý do có thể được hỏi | Câu trả lời đề xuất | Điểm yếu còn lại | Bằng chứng nên mang theo |
|---:|---|---|---|---|
| 1 | **Vì sao chọn đúng sáu model?** Kiểm tra sự gắn kết giữa survey và thực nghiệm. | Sáu model giúp so sánh ước lượng mật độ, xác suất có điều kiện, biên tối đa, cây đơn, trung bình hóa và boosting. Mỗi cặp có vai trò trong ít nhất một RQ. | Chưa bao quát kernel phi tuyến và mô hình cục bộ. | Bản đồ model–RQ ở `README.md:9–29` và C.3. |
| 2 | **Hai dataset có chứng minh ảnh hưởng số chiều không?** Phát hiện confounding. | Chỉ so sánh theo từng bối cảnh. Khi đổi dataset, cả số lớp, n và loại tín hiệu đều đổi. B3 mới là so sánh có kiểm soát hơn trên cùng MNIST. | B3 cũng thay hướng và scale. | Bảng controls phần E. |
| 3 | **Vì sao dùng 5.000 ảnh?** Kiểm tra khả năng khái quát. | Đây là giới hạn tính toán nhằm chạy CV và nhiều điều kiện trên cùng subset phân tầng. Test chính thức vẫn có 10.000 ảnh. | Không xác định được thứ hạng với 60.000 ảnh train. | Class counts V1, lưới và số fit phần E. |
| 4 | **Vì sao chuẩn hóa cả cây và pixel?** Kiểm tra tính công bằng. | Mục tiêu là so sánh pipeline dùng tiền xử lý chung. Cây ít cần scale, còn mô hình có phạt và PCA chịu tác động rõ. | Chi phí cố định và khuếch đại pixel hiếm. | V3, timing Dummy, nếu cần đối chứng chia 255 trên train. |
| 5 | **CV có nhìn thấy test hay nhãn validation khi fit LDA không?** Kiểm tra leakage. | Reducer nằm trong pipeline được clone và fit từ train fold cùng nhãn train fold. Sau chọn mới refit toàn subset, test chỉ dùng để chấm và chẩn đoán. | Quyết định của người làm sau xem test vẫn có thể gây thiên lệch. | `src/preprocessing.py:41–61`, `src/evaluation.py:39–73`, test ID của T11. |
| 6 | **Budget 8 có công bằng không?** Kiểm tra chi phí chọn model. | Cùng trần, score và fold. GNB xét 4/4, Forest 8/16, SVM MNIST 3/3. Chỉ kết luận trong các miền này. | Khác độ phủ, thời gian, khả năng nghiệm sát biên. | C.4, bảng ứng viên CV, `search_s`. |
| 7 | **Tại sao không nested CV?** Kiểm tra selection bias. | Có test tách riêng cho quy trình tuning đã chốt. Nested CV hữu ích nếu cần phân phối hiệu năng của cả quy trình qua outer split. | Dùng đi dùng lại test để thay giao thức sẽ làm giảm tính độc lập. | Sơ đồ split và nhật ký quyết định trước chạy. |
| 8 | **Tại sao chọn Macro-F1? Lớp dương WDBC là gì?** Kiểm tra cách hiểu metric. | Mỗi lớp đóng góp như nhau. AUC đang chấm benign = 1. Nếu quan tâm lỗi bỏ sót malignant, báo recall lớp 0 kèm support 42. | Macro-F1 không biểu diễn mọi chi phí lỗi. | Confusion matrix, nhãn loader, công thức Dummy ở C.3. |
| 9 | **LinearSVC không có predict_proba, vì sao có AUC đa lớp?** Kiểm tra API và score. | Mỗi lớp tạo bài toán nhị phân so với phần còn lại, dùng margin đúng cột rồi trung bình mười AUC. | Không suy ra xác suất đã hiệu chuẩn. | `src/evaluation.py:17–25,68–80` và kiểm tra OvR V4. |
| 10 | **Vì sao SVM và Logistic đều tuyến tính mà thời gian khác nhau?** Kiểm tra hiểu biết solver. | Logistic dùng L-BFGS multinomial. SVM dùng LIBLINEAR, squared hinge và OvR. Bài toán tối ưu và điều kiện dừng khác nhau. | Từ timing tổng chưa biết riêng tác động của số chiều, số bước hay backend. | `src/models.py:34–52`, `n_iter_`, CPU/BLAS và đo lặp. |
| 11 | **NB không thắng ít mẫu có bác bỏ Ng và Jordan?** Kiểm tra điều kiện định lý. | Không. Tiệm cận riêng, cặp giả định, variance theo lớp, loss, số lớp và metric khác thiết kế hiện tại. | Chỉ quan sát năm mốc mỗi nguồn, ba seed. | Bài gốc dẫn ở phần D, mục B2 và đường D(n) theo seed. |
| 12 | **Vì sao tuning lại mỗi mốc B2?** Kiểm tra rò rỉ thông tin giữa cỡ mẫu. | Dùng tham số đã chọn trên 5.000 ảnh cho mốc 100 sẽ dùng thông tin từ ngoài ngân sách 100. Tuning riêng mô phỏng lượng dữ liệu thực có. | Learning curve gồm cả biến thiên chọn tham số. | Prefix ID, fold và bảng C hoặc smoothing theo n. |
| 13 | **PCA giữ 28,69% variance có nghĩa mất 71,31% thông tin nhãn?** Kiểm tra diễn giải B3. | Tỷ lệ chỉ đo phương sai sau chuẩn hóa ở seed 42. Nó không đo tỷ lệ thông tin phân lớp. | Một q không cho điểm tối ưu. | V3 và bảng Original–PCA–LDA, RQ3b nếu có. |
| 14 | **Vì sao LDA tối đa 9 trục, và ngoại lệ có làm hỏng kết quả?** Kiểm tra đại số và số học. | Mười vector lệch tâm lớp có một phụ thuộc tuyến tính có trọng số. Hạng hữu hiệu còn có thể thấp hơn 9. Đã thấy ngoại lệ trên validation, chưa chứng minh sai dự đoán. | Chưa kiểm chứng nghiệm trên backend khác hay độ nhạy score. | V3, kiểm tra toàn bộ trục, hạng và score trên validation. |
| 15 | **Vì sao đúng 136 nhãn và vì sao đường không đơn điệu?** Kiểm tra thiết kế B4. | Làm tròn 136,5 về số chẵn được 136. Mask lồng nhau, nhưng train, nhãn validation, fold và tham số được chọn có thể đổi. | Một hoán vị cho mỗi split. | V2, class counts sau lật và tham số từng mức. |
| 16 | **Có thể nói boosting bền hơn bagging hay soft margin gây ra kết quả không?** Kiểm tra suy luận nhân quả. | Ở 30% AdaBoost giảm ít hơn Forest, ở 20% thứ tự ngược lại. SVM giảm ít tại 30% trong bảng cũ. Các pipeline khác nhau nhiều thuộc tính. | Không cô lập base learner, C, mask hay cơ chế ensemble. | Đồ thị đủ năm mức, hiệu ghép cặp và đối chứng F05 nếu muốn kiểm tra cơ chế. |
| 17 | **Ba seed có cho ba mẫu test độc lập không?** Kiểm tra pseudo-replication. | Không. MNIST dùng chung 10.000 ảnh. WDBC chỉ có 284 ID test duy nhất. SD mô tả độ dao động có điều kiện theo quy trình. | Chưa tách biến thiên train, test, fold và mask. | V1, bảng nguồn biến thiên C.5 và kết quả từng split. |
| 18 | **McNemar, bootstrap và Holm trả lời gì?** Kiểm tra giá trị p và CI. | McNemar xét bất đồng đúng/sai. Bootstrap ghép cùng ID cho hiệu Macro-F1 của cặp đã fit. Holm điều chỉnh p trong ba cặp B1 mỗi dataset và seed. | Không có p tổng quát cho mọi seed và cặp, CI chưa đồng thời. | Bảng `only_a/only_b`, ví dụ V4, dấu A−B, family đã chốt. |
| 19 | **Vì sao 180 dòng chỉ cần 150 lượt đánh giá?** Kiểm tra reuse và nguy cơ đếm trùng. | Mỗi seed có 4 endpoint B2, 2 Original B3, 4 baseline B4 dùng lại B1. Khóa tổng hợp tách theo benchmark, thống kê so cặp chỉ dùng B1. | Tệp hiện chưa ghi fit ID chung, timing chạy riêng có thể khác. | Bảng E, kết quả smoke V4, ánh xạ `job` sang `fit_id` sau T07. |
| 20 | **Làm sao chứng minh các con số do mã này tạo ra?** Kiểm tra khả năng tái lập. | Hiện chỉ chứng minh được tính nhất quán các bảng cũ và các kiểm tra giới hạn. Muốn gắn số với phiên bản mới cần run có manifest, raw và NPZ đối chiếu. | Thiếu đầu ra `standard-v2` và liên kết đến mã sinh bảng. | V5, T10–T12, script tính lại bảng hoặc biên bản đối chiếu từ tệp thật. |

**Kết luận cho nhóm** — Giữ bốn benchmark và sáu mô hình. Giá trị lớn nhất của vòng tiếp theo là làm cho từng con số có thể truy nguyên, từng so sánh có đơn vị quan sát rõ và từng giải thích có giới hạn kiểm chứng được. Phạm vi review kết thúc tại đây.
