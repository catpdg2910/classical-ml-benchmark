## Cơ sở lý thuyết

Ký hiệu $n$ mẫu, $d$ chiều, $K$ lớp, $T$ cây, $h$ độ sâu. Phân nhóm theo Alshammari và cộng sự, đối chiếu cách triển khai với scikit-learn. Chi phí dưới đây cho một lần fit, chưa nhân số ứng viên và số fold.

### Gaussian Naive Bayes

Theo Bayes, $P(k|x)=P(k)p(x|k)/p(x)$. Giả định độc lập có điều kiện biến likelihood thành tích các mật độ Gaussian đơn biến. Đếm tần suất lớp, ước lượng trung bình và phương sai riêng từng cột trong lớp. Cộng số hạng ổn định tỷ lệ với var_smoothing vào phương sai để tránh chia cho 0. Chọn lớp cực đại của

$$\log P(k)-\frac12\sum_j[\log(2\pi\sigma^2_{kj})+(x_j-\mu_{kj})^2/\sigma^2_{kj}].$$

Fit $O(nd)$, dự đoán $O(Kd)$ mỗi điểm. Ít tham số có thể giúp B2 với ít mẫu. Cột tương quan dễ đếm lặp bằng chứng, đặc biệt khi các pixel lân cận cùng sáng.

### Logistic Regression

Mô hình discriminative học trực tiếp $p=\sigma(w^Tx+b)=1/(1+e^{-w^Tx-b})$, mở rộng bằng softmax. MLE tương đương tối thiểu hóa cross-entropy $-\sum_i\log p_{i,y_i}$. Thêm phạt $\|w\|^2/(2C)$ cho L2. Theo góc nhìn Maximum Entropy, cực đại entropy có điều kiện dưới ràng buộc moment đặc trưng cho dạng log-linear, còn regularization làm mềm việc khớp. L-BFGS lặp cập nhật theo gradient, chọn xác suất cao nhất. Chi phí mỗi lượt gradient khoảng $O(ndK)$. Dễ đọc hệ số trên cùng thang đo, nhưng log-odds tuyến tính khó mô tả quan hệ phi tuyến. B2 khảo sát số mẫu, B3 kiểm tra mất tín hiệu khi chiếu.

### Linear SVM

Với $y_i\in\{-1,1\}$, chuẩn hóa hai mặt đỡ về ±1 thì bề rộng margin là $2/\|w\|$. Hard margin yêu cầu mọi $y_if_i\ge1$. Soft margin cho phép vi phạm $\xi_i\ge0$, thay vế phải bằng $1-\xi_i$. Primal cổ điển tối thiểu $\|w\|^2/2+C\sum_i\xi_i$, tương đương hinge $\max(0,1-y_if_i)$. C lớn tăng giá vi phạm, có thể làm nhãn sai ảnh hưởng mạnh ở B4.


LinearSVC thực tế dùng squared hinge, L2, dual tự chọn và one-vs-rest. LinearSVC học trọng số, dự đoán $O(Kd)$, phù hợp khi đặc trưng đã tách gần tuyến tính. B3 kiểm tra ảnh hưởng của phép chiếu lên margin.

### Decision Tree

CART chọn feature và ngưỡng tham lam để tối đa $G(P)-\sum_{j=L,R}n_jG(j)/n_P$ với $G=1-\sum_k p_k^2$. Lặp đến khi lá thuần hoặc chạm max_depth, min_samples_split, min_samples_leaf. Lá dự đoán lớp nhiều nhất. Các miền chữ nhật song song trục dễ diễn giải và học tương tác, nhưng cần nhiều lá để xấp xỉ đường cong. Fit cây cân bằng thường khoảng $O(dn\log n)$, dự đoán $O(h)$. B1 và B4 dùng cây đơn làm mốc phương sai cao.

### Random Forest

Bagging huấn luyện n_estimators cây trên các mẫu bootstrap. Mỗi nút chỉ xét tập cột ngẫu nhiên theo max_features để giảm tương quan. Giữ max_depth và min_samples_leaf đủ lớn để cân đối bias và variance. Trung bình xác suất lá rồi lấy argmax. Với phương sai cây bằng nhau và tương quan cặp $\rho$, phương sai trung bình là $\sigma^2[\rho+(1-\rho)/T]$. Giảm phương sai khó sửa bias chung. Chi phí bộ nhớ và dự đoán tăng theo T, khoảng $O(Th)$ bước mỗi mẫu. B4 kiểm tra liệu giảm phương sai có giúp khi lật nhãn.

### AdaBoost

Khởi đầu trọng số đều. Tại bước t, fit stump sâu 1 theo trọng số và đo lỗi có trọng số $e_t$. SAMME dùng $\alpha_t=\eta[\log((1-e_t)/e_t)+\log(K-1)]$ với learning_rate $\eta$. Nhân trọng số điểm sai với $\exp(\alpha_t)$ rồi chuẩn hóa. Dừng sớm khi hoàn hảo hoặc không còn weak learner phù hợp, tối đa n_estimators vòng. Dự đoán bằng biểu quyết có trọng số. Boosting tuần tự giảm bias của stump, có thể tập trung quá nhiều vào nhãn sai. Fit tốn T lần học stump, dự đoán tuyến tính theo số stump. B4 so sánh trực tiếp với bagging.

### PCA và LDA projection

PCA tâm hóa Z, lập covariance $S=Z^TZ/(n-1)$ và cực đại $tr(W^TSW)$ dưới $W^TW=I$. Các eigenvector ứng với eigenvalue lớn nhất cho tọa độ $ZW$. Tỷ lệ phương sai từng trục là $\lambda_j/\sum_i\lambda_i$. Full SVD ổn định nhưng tốn khoảng $O(nd\min(n,d))$. Một trục nhiễu phương sai lớn có thể che trục phân lớp phương sai nhỏ.

LDA sử dụng nhãn. Đặt $S_W=\sum_k\sum_{i:y_i=k}(x_i-\mu_k)(x_i-\mu_k)^T$ và $S_B=\sum_k n_k(\mu_k-\mu)(\mu_k-\mu)^T$. Fisher tối đa $w^TS_Bw/(w^TS_Ww)$, dẫn tới $S_Bw=\lambda S_Ww$. Hạng giữa lớp tối đa K−1. SVD tránh nghịch đảo trực tiếp, nhưng hướng phương sai nội lớp rất nhỏ có thể khuếch đại ngoại lệ. Mô hình Gaussian hiệp phương sai chung cho diễn giải phân biệt tuyến tính. LDA dễ mất ổn định khi d lớn và n nhỏ. Cả hai tốn $O(dk)$ cho phép chiếu một điểm sang k chiều, có thể tiết kiệm ở classifier nhưng tăng tổng thời gian. B3 kiểm tra đồng thời chất lượng và chi phí.

[README](../README.md) · [Kết quả](RESULTS.md) · [Nguồn](../README.md#tài-liệu-tham-khảo)
