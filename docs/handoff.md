# Quy trình làm việc và Tài liệu bàn giao — Nhóm 4 (VaDE)

Tài liệu này quy định quy trình nhánh/PR, cơ chế trao đổi checkpoint và nội dung bàn giao theo từng chặng để **Đăng (TV1)** và **Tiến (TV2)** hoàn thiện toàn bộ nền tảng ở Phase 1–2 trước khi **Hiếu (TV3)** bước vào thực nghiệm mở rộng và tổng hợp báo cáo.

---

## 1. Quy trình Git, Nhánh và Pull Request

1. **Không push trực tiếp tính năng lên `main`.** Mỗi issue làm trên một nhánh riêng tách từ `main` mới nhất:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/issue-4-data-metrics
   ```
   Quy ước tên nhánh:
   - `feat/issue-<số>-<mô-tả-ngắn>` cho mã nguồn và notebook (ví dụ: `feat/issue-4-data-metrics`, `feat/issue-5-marimo-wandb`, `feat/issue-6-vade-model`).
   - `docs/<mô-tả-ngắn>` cho tài liệu.
2. **Kiểm tra trước khi mở PR:**
   ```bash
   uv run pytest
   uv run ruff check src tests
   ```
   Nếu có notebook marimo mới/chỉnh sửa, chạy xác nhận sạch từ đầu đến cuối (`uv run python notebooks/<ten_notebook>.py` hoặc `Run All` trên marimo).
3. **Mở Pull Request vào `main`:**
   - Tiêu đề rõ ràng theo issue (ví dụ: `feat(data): implement MNIST/Fashion-MNIST loaders and clustering metrics (#4)`).
   - Trong mô tả PR ghi `Closes #<số-issue>` để GitHub tự động đóng issue sau khi merge.
   - Đính kèm đầu ra kiểm thử (`pytest` / số liệu smoke test / link W&B nếu có).
4. **Tránh conflict trên file dùng chung:**
   - Không tự ý sửa `pyproject.toml` hoặc `uv.lock` trừ khi thực sự cần thêm gói; nếu thêm gói, ghi rõ trong mô tả PR.
   - Chỉ cập nhật dòng của mình trong bảng ánh xạ `README.md` sau khi notebook và link W&B/Molab đã chạy xong.

---

## 2. Quy ước trao đổi dữ liệu và checkpoint

Thư mục `data/`, `checkpoints/`, `wandb/`, `outputs/` và mọi file `*.pt` đều nằm trong `.gitignore` để giữ repo nhẹ.

- **Dữ liệu (`MNIST`, `Fashion-MNIST`):** tự động tải vào `data/` thông qua `torchvision` bên trong `src/vade/data.py`. Không commit dữ liệu lên GitHub.
- **Checkpoint mô hình (`.pt`):**
  - Lưu cục bộ theo quy ước `checkpoints/<dataset>_<model>_k<K>_seed<seed>.pt` (ví dụ: `checkpoints/mnist_vade_k10_seed42.pt`, `checkpoints/mnist_ae_seed42.pt`).
  - Chia sẻ giữa thành viên qua **W&B Artifacts** (hoặc link tải công khai trong phần ghi chú release/W&B nếu cần).
  - Mọi file checkpoint VaDE phải chứa cấu trúc `dict` thống nhất:
    ```python
    {
        "model_state_dict": ...,   # state_dict của mô hình VaDE
        "config": {                # toàn bộ hyperparameter
            "dataset": "mnist",
            "input_dim": 784,
            "latent_dim": 10,
            "n_clusters": 10,
            "seed": 42,
            ...
        },
        "best_elbo": float,        # giá trị ELBO tốt nhất (tiêu chí chọn checkpoint)
        "epoch": int,
        "git_commit": str,         # commit SHA tạo ra checkpoint
    }
    ```

---

## 3. Phiếu bàn giao Chặng 1: Đăng (TV1) → Tiến (TV2)

**Thời điểm:** Ngay sau khi PR tài liệu bàn giao được merge vào `main` (`#1`, `#2`, `#3` đã đóng).

### 3.1. Những gì Đăng đã hoàn thiện và bàn giao cho Tiến

- [x] Repo công khai `CSC14004-group4-vade-clustering` và 12 GitHub Issues (`#1`–`#12`).
- [x] Bài báo gốc tại [`paper/VaDE_IJCAI2017.pdf`](../paper/VaDE_IJCAI2017.pdf).
- [x] Giao thức MNIST (`smoke` + `full`), mốc Bảng 2 và hợp đồng API tại [`docs/mnist_protocol.md`](mnist_protocol.md).
- [x] Đặc tả kiến trúc VaDE, ELBO dạng đóng và 5 tiêu chí kiểm tra tại [`docs/vade_method.md`](vade_method.md).
- [x] Môi trường `uv` (`pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `README.md`, khung `src/vade/`, `notebooks/`, `tests/`), đã kiểm chứng PyTorch CUDA 12.6 + RTX 3050 Ti.

### 3.2. Các bước Tiến cần thực hiện ngay (thứ tự ưu tiên)

1. **Cài môi trường trên máy:**
   ```bash
   git clone https://github.com/DankDaPancake/CSC14004-group4-vade-clustering.git
   cd CSC14004-group4-vade-clustering
   uv sync --extra cu126 --extra dev   # dùng --extra cpu nếu máy không có GPU NVIDIA
   ```
2. **Ưu tiên 1 — Issue `#4` (`feat/issue-4-data-metrics`) — *chặn đường cho `#6` của Đăng*:**
   - Tạo `src/vade/data.py`:
     - `load_mnist(mode: Literal["smoke", "full"], data_dir: str = "data", seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]`
     - `load_fashion_mnist(mode: Literal["smoke", "full"], data_dir: str = "data", seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]`
     - `make_dataloader(X: torch.Tensor, batch_size: int = 100, shuffle: bool = True, seed: int = 42) -> DataLoader` (chỉ đưa ảnh `X` vào batch huấn luyện, tuyệt đối không đưa nhãn `y`).
   - Tạo `src/vade/metrics.py`:
     - `clustering_accuracy(y_true, y_pred) -> float` (Hungarian matching với `scipy.optimize.linear_sum_assignment`).
     - `evaluate_clustering(y_true, y_pred) -> dict[str, float]` trả về `{"acc", "nmi", "ari"}`.
     - `relative_error_pct(measured: float, reference: float) -> float`.
     - `count_active_clusters(y_pred) -> int`.
   - Tạo `src/vade/baselines.py`:
     - `run_gmm_baseline(X, n_clusters: int = 10, covariance_type: str = "diag", n_init: int = 3, seed: int = 42)` trả về `(y_pred, gmm_model)`.
   - Tạo `tests/test_data_and_metrics.py` kiểm thử:
     - Tính bất biến của `clustering_accuracy` khi hoán vị bất kỳ ID cụm.
     - `load_mnist("smoke")` trả đúng shape `(2000, 784)`, `float32`, miền `[0.0, 1.0]`, tái lập theo `seed=42`.
     - `run_gmm_baseline` trên tập `smoke` chạy sạch và xuất ACC/NMI/ARI hợp lệ.
   - Chạy `uv run pytest && uv run ruff check src tests`, mở PR vào `main` (`Closes #4`) để Đăng merge và bắt đầu `#6`.
3. **Ưu tiên 2 — Issue `#5` (`feat/issue-5-marimo-wandb`) — *làm ngay sau khi `#4` xong*:**
   - Tạo `src/vade/tracking.py`: helper W&B dùng chung (`init_wandb_run`, `log_epoch_metrics`, `log_final_metrics`, hỗ trợ `mode="disabled"`/`"offline"` khi test cục bộ, và helper upload/download checkpoint Artifact).
   - Tạo project W&B công khai của nhóm và cập nhật link vào `README.md`.
   - Tạo `notebooks/00_smoke_template.py` (marimo): chạy `load_mnist("smoke")` → `run_gmm_baseline` → `evaluate_clustering`, hiển thị bảng độ đo + 1 hình minh họa cụm và log 1 run mẫu công khai lên W&B.
   - Mở PR vào `main` (`Closes #5`).

### 3.3. Chặng tiếp theo của Đăng & Tiến (Phase 2)

- Sau khi PR `#4` được merge, **Đăng** triển khai **`#6`** (`src/vade/` mô hình AE + VaDE + 5 sanity checks + checkpoint MNIST `K=10`) và mở PR.
- Sau khi `#5` và `#6` được merge, **Tiến** triển khai **`#7`** (`notebooks/01_mnist_benchmark.py`: chạy VaDE, GMM, AE+GMM, VAE+GMM trên 70.000 ảnh MNIST, so sánh Bảng 2 và đối chiếu mã tác giả `slim1017/VaDE`).

---

## 4. Phiếu bàn giao Chặng 2: Đăng (TV1) + Tiến (TV2) → Hiếu (TV3)

**Thời điểm:** Cuối Phase 2 (khi `#1`–`#7` đều đã merge vào `main`).

### 4.1. Đồ nghề Hiếu nhận sẵn trước khi chạy thực nghiệm

| Thành phần | Nguồn bàn giao | Hiếu dùng để làm gì |
| --- | --- | --- |
| `src/vade/data.py` | Tiến (`#4`) | Nạp trực tiếp `load_mnist("full")` cho `#8` và `load_fashion_mnist("full")` cho `#10`. |
| `src/vade/metrics.py`, `baselines.py` | Tiến (`#4`) | Tính ACC/NMI/ARI, số cụm active, và chạy baseline GMM trên Fashion-MNIST (`#10`). |
| `src/vade/tracking.py` & W&B project | Tiến (`#5`) | Log toàn bộ run `#8` và `#10` vào cùng project W&B công khai theo đúng schema. |
| `src/vade/` (AE + VaDE + suy luận) | Đăng (`#6`) | Gọi huấn luyện VaDE với `K=7, 14` (`#8`) và Fashion-MNIST `K=10` (`#10`), không phải viết lại ELBO. |
| Checkpoint MNIST `K=10` + Bảng 2 | Đăng (`#6`) & Tiến (`#7`) | Dùng làm mốc đối chiếu `K=10` trong `#8` (Hình 6) và ghép vào báo cáo `#11`. |

### 4.2. Các đầu việc Hiếu chủ trì ở Phase 3–4

1. **`#8` (`notebooks/02_mnist_cluster_count.py`):** Tái hiện Hình 6 trên MNIST với `K=7` và `K=14` (so với mốc `K=10`), xuất lưới ảnh theo cụm và bảng phân bố nhãn thật theo cụm để phân tích gộp/tách chữ số.
2. **`#10` (`notebooks/04_fashion_mnist.py`):** Huấn luyện VaDE (`K=10`) trên Fashion-MNIST, so sánh với GMM và AE+GMM, xuất ảnh đại diện và phân tích các cặp lớp quần áo dễ bị gộp.
3. **`#11` (`Report.pdf` IEEE 10–15 trang):** Dựng khung IEEE (LaTeX/Overleaf), viết phần Bối cảnh (≥2 tiền nhiệm GMM & DEC), Phê bình (≥3 điểm mạnh, ≥2 hạn chế, giả định, ≥2 hướng mở rộng), kết quả Hình 6 & Fashion-MNIST, Kết luận, Tài liệu tham khảo (paper gốc + ≥5 nguồn liên quan); ghép cùng phần Phương pháp/Ablation của Đăng và Benchmark/Sai lệch của Tiến.
4. **`#12` (Kiểm tra bản nộp):** Tổ chức kiểm tra chéo 4 notebook Run All sạch (`Đăng → Hiếu → Tiến → Đăng`), xuất bản Molab công khai, kiểm tra link Molab/W&B ẩn danh, hoàn thiện `README.md` và nộp link GitHub public trên Moodle.
