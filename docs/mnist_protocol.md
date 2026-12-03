# Giao thức thực nghiệm MNIST (VADE-01)

Tài liệu này chốt giao thức dữ liệu, cấu hình huấn luyện, quy tắc đánh giá và hợp đồng bàn giao giữa ba thành viên cho toàn bộ thực nghiệm MNIST của Nhóm 4. Mọi mục đều ghi rõ phần lấy từ bài báo gốc [Jiang et al., IJCAI 2017](../paper/VaDE_IJCAI2017.pdf) và phần nhóm tự quy ước để đảm bảo tính tái lập.

---

## 1. Dữ liệu và tiền xử lý

| Hạng mục | Quy ước nhóm | Nguồn gốc |
| --- | --- | --- |
| Nguồn dữ liệu | `torchvision.datasets.MNIST` (60.000 ảnh train + 10.000 ảnh test) | Paper §4.1, Bảng 1 |
| Kích thước đầu vào | Ảnh xám `28 × 28`, làm phẳng thành vector `D = 784` (`float32`) | Paper §4.1 |
| Chuẩn hóa pixel | Chia cho `255.0` về đoạn `[0.0, 1.0]` (không chuẩn hóa z-score, không nhị phân hóa cứng) | Paper §4.2 (Bernoulli decoder) |
| Sử dụng nhãn thật `y` | **Cấm** dùng nhãn trong pretraining, fit GMM, huấn luyện VaDE và chọn checkpoint. Chỉ dùng nhãn ở bước tính ACC, NMI, ARI và vẽ phân tích sau huấn luyện | Yêu cầu đồ án + Paper §4.3 |
| Số cụm mặc định | `K = 10` cho benchmark Bảng 2; `K ∈ {7, 10, 14}` cho thực nghiệm Hình 6 | Paper §4.2, §4.6 |

---

## 2. Hai chế độ chạy chuẩn

### 2.1. Chế độ chạy thử (Smoke Test — Phase 1 & kiểm tra tích hợp Phase 2)

Dùng để TV1, TV2, TV3 kiểm tra nhanh pipeline từ đầu đến cuối trên cả CPU lẫn GPU (RTX 3050 Ti 4 GB) trong dưới 1–2 phút:

| Tham số | Giá trị | Ghi chú |
| --- | --- | --- |
| Tập dữ liệu | **2.000 ảnh** lấy ngẫu nhiên không hoàn lại từ tập train MNIST (60.000 ảnh) | Nhóm tự chọn để kiểm tra nhanh |
| Seed chọn mẫu & huấn luyện | `42` | Cố định chỉ số ảnh cho cả 3 thành viên |
| Số cụm `K` | `10` | Khớp benchmark |
| Kích thước latent `J` | `10` | Paper §4.2 |
| Batch size `B` | `100` | Paper §4.2 |
| Pretrain Autoencoder | `2` epoch | Chỉ để xác minh loss giảm và không `NaN` |
| Fit GMM khởi tạo | `GaussianMixture(n_components=10, covariance_type='diag', n_init=3, random_state=42)` | Kiểm tra đầu vào/ra khởi tạo |
| Huấn luyện VaDE | `2` epoch | Chỉ để kiểm tra ELBO hữu hạn và tổng $\gamma_c = 1$ |

### 2.2. Chế độ Benchmark đầy đủ (Tái hiện Bảng 2 — Phase 2)

| Tham số | Giá trị | Nguồn gốc |
| --- | --- | --- |
| Tập dữ liệu | **70.000 ảnh MNIST** (gộp `train` + `test`) | Paper §4.1, Bảng 1 |
| Kiến trúc Encoder $g(x;\phi)$ | `784 → 500 → 500 → 2000 → (10, 10)` ($\tilde{\mu}$ và $\log \tilde{\sigma}^2$) | Paper §4.2 |
| Kiến trúc Decoder $f(z;\theta)$ | `10 → 2000 → 500 → 500 → 784` (Sigmoid ở lớp cuối cho Bernoulli) | Paper §4.2 |
| Optimizer | Adam, `lr = 2e-3`, giảm theo `StepLR(step_size=10, gamma=0.9)` | Paper §4.2 |
| Batch size `B` | `100` | Paper §4.2 |
| Pretrain Autoencoder | `50` epoch (Adam `lr = 1e-3`, loss MSE hoặc BCE; chốt cụ thể sau thử nghiệm ở VADE-06) | Nhóm tự chọn (Paper §4.2 dùng Stacked AE "few epochs") |
| Fit GMM khởi tạo | `GaussianMixture(n_components=K, covariance_type='diag', n_init=20, random_state=seed)` trên latent embedding toàn bộ tập | Paper §4.2 |
| Huấn luyện VaDE | `100–300` epoch (chốt ngân sách cuối dựa trên tốc độ RTX 3050 Ti và đường cong ELBO) | Paper Hình 2–3 (hội tụ rõ từ ~120–300 epoch) |
| Danh sách seed chính | `[42, 123, 2026]` (mục tiêu **3 seed**, báo `mean ± std`; nếu thiếu thời gian GPU, chạy đủ 1 lượt `seed=42` cho cả 4 notebook trước rồi mới mở rộng) | Nhóm tự chọn |
| Chọn checkpoint | Chọn checkpoint có **ELBO cao nhất** (không giám sát, không nhìn nhãn thật) | Paper §4.3 |

> **Khác biệt giao thức cần ghi rõ khi đối chiếu mốc 94,46% của paper:** Paper chạy **10 lần khởi tạo ngẫu nhiên** và chọn kết quả có giá trị hàm mục tiêu tốt nhất (§4.3). Nhóm chạy 3 seed và báo trung bình ± độ lệch chuẩn (kèm giá trị tốt nhất theo ELBO nếu cần đối chiếu sát giao thức paper).

---

## 3. Độ đo đánh giá và mốc đối chiếu Bảng 2

### 3.1. Công thức độ đo

1. **Clustering Accuracy (ACC):**
   $$\text{ACC} = \max_{m \in \mathcal{M}} \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\{l_i = m(c_i)\}$$
   với $l_i$ là nhãn thật, $c_i \in \{0, \dots, K-1\}$ là nhãn cụm dự đoán, và ánh xạ song ánh tối ưu $m$ tìm bằng thuật toán Kuhn–Munkres / Hungarian (`scipy.optimize.linear_sum_assignment` trên ma trận chi phí `-confusion_matrix`).
2. **NMI (Normalized Mutual Information):** `sklearn.metrics.normalized_mutual_info_score(y_true, y_pred)`.
3. **ARI (Adjusted Rand Index):** `sklearn.metrics.adjusted_rand_score(y_true, y_pred)`.
4. **Sai lệch tương đối so với paper (%):**
   $$\delta_{\text{rel}}(\%) = \frac{|\text{ACC}_{\text{nhóm}} - \text{ACC}_{\text{paper}}|}{\text{ACC}_{\text{paper}}} \times 100$$

### 3.2. Mốc đối chiếu từ Bảng 2 (MNIST, K = 10)

| Phương pháp | ACC Paper (%) | Nhóm tự chạy | Ghi chú |
| --- | ---: | :---: | --- |
| GMM (trên pixel gốc 784 chiều) | 53.73 | Có | Baseline cơ bản |
| AE+GMM | 82.18 | Có | Dùng chung kiến trúc AE với VaDE |
| VAE+GMM | 72.94 | Có | VAE chuẩn prior $\mathcal{N}(0, I)$, sau đó fit GMM |
| VaDE | **94.46** | Có | Mô hình chính cần tái hiện |
| DEC | 84.30† | Chỉ trích dẫn | Ghi rõ nguồn Xie et al. (2016) / Bảng 2 |
| AAE | 83.48 | Chỉ trích dẫn | Ghi rõ nguồn Bảng 2 |
| LDMGI | 84.09† | Chỉ trích dẫn | Ghi rõ nguồn Bảng 2 |

*(NMI và ARI không có trong Bảng 2 của paper — chỉ báo kết quả của nhóm trên 4 phương pháp nhóm tự chạy.)*

---

## 4. Hợp đồng bàn giao giữa các thành viên

- **TV1 — Lý Huỳnh Minh Đăng (`24127272`):** Giao thức (`#1`), đặc tả mô hình (`#2`), repo & môi trường (`#3`), mô hình VaDE (`#6`), Ablation (`#9`).
- **TV2 — Trần Minh Tiến (`24127130`):** Data loader & metrics (`#4`), marimo mẫu & W&B (`#5`), Benchmark MNIST Bảng 2 (`#7`).
- **TV3 — Trương Lê Trung Hiếu (`24127169`):** Tiếp nhận toàn bộ hạ tầng, loader, metrics, mô hình VaDE và checkpoint `K=10` từ Đăng & Tiến để chạy Hình 6 (`#8`), Fashion-MNIST (`#10`), ghép báo cáo (`#11`) và nộp bài (`#12`).

### 4.1. Đầu vào/đầu ra kỳ vọng từ Tiến — TV2 (`#4`, `#5` — Loader, Metrics, W&B)

- **Module dữ liệu** (`src/vade/data.py`):
  - `load_mnist(mode: Literal["smoke", "full"], data_dir: str = "data", seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]`
  - `load_fashion_mnist(mode: Literal["smoke", "full"], data_dir: str = "data", seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]`
  - `make_dataloader(X: torch.Tensor, batch_size: int = 100, shuffle: bool = True, seed: int = 42) -> DataLoader` (chỉ đưa ảnh `X` vào batch huấn luyện, không truyền nhãn `y`).
  - Trả về `X` dạng `float32`, shape `(2000, 784)` với `smoke` hoặc `(70000, 784)` với `full`, giá trị nằm trong `[0.0, 1.0]`.
  - Trả về `y` dạng `int64`, shape `(N,)` — chỉ truyền vào bước đánh giá.
- **Module độ đo & baseline** (`src/vade/metrics.py`, `src/vade/baselines.py`):
  - `clustering_accuracy(y_true, y_pred) -> float` (trả về trong `[0.0, 1.0]`; kiểm thử bắt buộc: hoán vị ngẫu nhiên nhãn cụm không làm thay đổi ACC).
  - `evaluate_clustering(y_true, y_pred) -> dict[str, float]` trả về `{"acc": ..., "nmi": ..., "ari": ...}`.
  - `relative_error_pct(measured: float, reference: float) -> float` và `count_active_clusters(y_pred) -> int`.
  - `run_gmm_baseline(X, n_clusters: int = 10, covariance_type: str = "diag", n_init: int = 3, seed: int = 42)`.
- **Khung W&B & marimo** (`#5` — `src/vade/tracking.py`, `notebooks/00_smoke_template.py`):
  - Helper `init_wandb_run`, `log_epoch_metrics`, `log_final_metrics` (hỗ trợ `mode="disabled"`/`"offline"` khi chạy thử cục bộ) và hỗ trợ upload/download checkpoint Artifact.
  - Mỗi run W&B bắt buộc log tối thiểu: `experiment`, `dataset`, `mode`, `model`, `k_clusters`, `latent_dim`, `seed`, `batch_size`, `pretrain_epochs`, `vade_epochs`, `lr`, `device`, cùng metrics cuối `acc`, `nmi`, `ari`, `final_elbo`.
  - Đường cong theo epoch log các khóa chuẩn: `epoch`, `elbo`, `recon_loss`, `kl_loss`, `active_clusters` (và `eval_acc` chỉ để theo dõi kiểu Hình 2, **không** dùng để chọn checkpoint).

### 4.2. Đầu ra Đăng — TV1 bàn giao ở Phase 1–2 (`#3`, `#6` — Hạ tầng & Mô hình VaDE)

- Môi trường chuẩn `uv` (`pyproject.toml`, `.gitignore`, `README.md`, khung `src/vade/`, `notebooks/`, `tests/`).
- Module mô hình trong `src/vade/` có docstring đầy đủ, hỗ trợ:
  - `pretrain_ae(...)`
  - `init_gmm_params(...)`
  - `fit_vade(...)`
  - `predict_proba(x) -> Tensor[B, K]` và `predict(x) -> Tensor[B]` (dùng trung bình $\tilde{\mu}$ xác định để đảm bảo tái lập khi đánh giá).
- Checkpoint chuẩn `.pt` chứa `state_dict` + `config` + `seed` + `best_elbo` để Tiến (Notebook 01) và Hiếu (Notebook 02, Notebook 04) nạp lại trực tiếp.
