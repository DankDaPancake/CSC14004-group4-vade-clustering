# Task và issue đồ án VaDE

Danh sách dưới đây ánh xạ trực tiếp sang **GitHub Issues** của repo công khai [CSC14004-group4-vade-clustering](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues).

## Thành viên phụ trách

- **TV1 — Lý Huỳnh Minh Đăng (`24127272`):** Giao thức, đặc tả ELBO, thiết lập repo/môi trường, cài đặt mô hình VaDE (`#1`, `#2`, `#3`, `#6`, `#9`).
- **TV2 — Trần Minh Tiến (`24127130`):** Data loader, độ đo đánh giá, notebook mẫu & W&B, Benchmark MNIST Bảng 2 (`#4`, `#5`, `#7`).
- **TV3 — Trương Lê Trung Hiếu (`24127169`):** Tiếp nhận toàn bộ nền tảng từ Đăng & Tiến để chạy Hình 6 (`#8`), Fashion-MNIST (`#10`), tổng hợp báo cáo IEEE (`#11`) và kiểm tra bản nộp/Molab (`#12`).

## Kết quả kiểm tra cấu hình

| Hạng mục | Trạng thái hiện tại | Việc cần làm tiếp |
| --- | --- | --- |
| Git và GitHub | Đã khởi tạo Git (nhánh `main`), tạo repo public [DankDaPancake/CSC14004-group4-vade-clustering](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering), bật GitHub Issues và tạo đủ 12 issue (`#1`–`#12`). | Tiếp tục làm việc theo issue và đóng issue qua commit/PR. |
| Python và phụ thuộc | Máy có Python 3.12.10 và `uv` 0.9.27. Đã tạo `pyproject.toml`, `.python-version`, `.gitignore` và đồng bộ môi trường `.venv` với PyTorch CUDA, `torchvision`, `scikit-learn`, `scipy`, `matplotlib`, `marimo`, `wandb`, `pytest`. | Tiến (`#4`, `#5`) và Hiếu chạy `uv sync --extra cu126` (GPU) hoặc `uv sync --extra cpu` (CPU) để đồng bộ môi trường giống nhau. |
| CPU và GPU | Driver 591.86 (CUDA 13.1) nhận NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM). | Đã xác minh CUDA trong PyTorch ở `#3`; đo thời gian thực tế khi bắt đầu `#6`. |
| Tài liệu và cấu trúc | Đã có `README.md`, `.gitignore`, `pyproject.toml`, `paper/VaDE_IJCAI2017.pdf`, `docs/mnist_protocol.md`, `docs/vade_method.md`, khung `src/vade/`, `notebooks/`, `tests/`. | Tiến triển khai `#4` và `#5`; sau đó Đăng làm `#6`. |

## Phase 1 — Chuẩn bị & Nền tảng (Đăng & Tiến hoàn thiện prerequisite)

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-01 — Chốt giao thức MNIST** | [#1](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/1) | Xong | **Đăng (TV1)** | — | Đã hoàn thành tại [`docs/mnist_protocol.md`](docs/mnist_protocol.md): chốt chế độ smoke test (2.000 ảnh, seed 42, K=10, batch 100, 2+2 epoch), benchmark 70.000 ảnh, mốc Bảng 2 và hợp đồng bàn giao. |
| **VADE-02 — Đặc tả mô hình và ELBO** | [#2](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/2) | Xong | **Đăng (TV1)** | — | Đã hoàn thành tại [`docs/vade_method.md`](docs/vade_method.md): đối chiếu trực tiếp §3 và §4.2 của [`paper/VaDE_IJCAI2017.pdf`](paper/VaDE_IJCAI2017.pdf), gồm sơ đồ, tensor shapes, ELBO dạng đóng, $\gamma_c$, 3 bước huấn luyện, độ phức tạp và 5 tiêu chí sanity check. |
| **VADE-03 — Thiết lập repo và môi trường** | [#3](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/3) | Xong | **Đăng (TV1)** | — | Tạo `README.md`, `.gitignore`, `pyproject.toml`, `.python-version`, khung `src/vade/`, `notebooks/`, `tests/`. Cài sạch bằng `uv`, xác minh import các gói chính và chạy tensor trên CUDA RTX 3050 Ti. |
| **VADE-04 — Loader, độ đo và GMM thử** | [#4](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/4) | Sẵn sàng | **Tiến (TV2)** | #1, #3 | Viết `src/vade/data.py` (MNIST smoke/full + Fashion-MNIST + `make_dataloader`), `src/vade/metrics.py` (ACC Hungarian, NMI, ARI, sai lệch tương đối, số cụm active), `src/vade/baselines.py` (GMM thử) và `tests/test_data_and_metrics.py` (`uv run pytest` pass). *Ưu tiên làm trước để mở khóa `#6` cho Đăng.* |
| **VADE-05 — Notebook marimo mẫu và W&B công khai** | [#5](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/5) | Chờ `#4` | **Tiến (TV2)** | #1, #3, #4 | Viết `src/vade/tracking.py` (helper log W&B & Artifacts, hỗ trợ offline/disabled), dựng `notebooks/00_smoke_template.py` chạy end-to-end với cấu hình nhỏ, tạo project W&B công khai và cập nhật link vào `README.md`. |

## Phase 2 — Cài VaDE và tái hiện Bảng 2 (Đăng & Tiến hoàn thiện cốt lõi cho Hiếu)

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-06 — Huấn luyện và suy luận VaDE** | [#6](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/6) | Chờ | **Đăng (TV1)** | #2, #3, #4 | Tự cài Autoencoder, khởi tạo GMM và tối ưu ELBO trong `src/vade/`. Qua đủ 5 tiêu chí sanity check trên cấu hình nhỏ. Bàn giao cấu hình, API suy luận và checkpoint MNIST `K=10` nạp lại được. |
| **VADE-07 — Benchmark MNIST (Bảng 2)** | [#7](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/7) | Chờ | **Tiến (TV2)** | #4, #5, #6 | Chủ trì `notebooks/01_mnist_benchmark.py`. Chạy VaDE, GMM, AE+GMM và VAE+GMM trên 70.000 ảnh MNIST. Có ACC/NMI/ARI, mốc paper, sai lệch tương đối, đối chiếu mã tác giả và link W&B. |

## Phase 3 — Thực nghiệm mở rộng (Hiếu vào việc chính trên nền tảng đã hoàn thiện; Đăng làm Ablation)

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-08 — Tái hiện Hình 6 (`K=7, 10, 14`)** | [#8](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/8) | Chờ | **Hiếu (TV3)** | #5, #6, #7 | Chủ trì `notebooks/02_mnist_cluster_count.py`. Chạy VaDE với `K=7` và `K=14`, dùng checkpoint `K=10` làm mốc. Xuất lưới ảnh theo cụm và bảng phân bố nhãn để giải thích cụm gộp/tách. |
| **VADE-09 — Ablation khởi tạo tâm cụm** | [#9](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/9) | Chờ | **Đăng (TV1)** | #5, #6 | Chủ trì `notebooks/03_gmm_init_ablation.py`. Giữ cùng AE checkpoint, $\pi$, $\sigma^2$ và ngân sách huấn luyện; đổi cách lấy tâm ban đầu (GMM vs ngẫu nhiên) và báo ACC, NMI, ARI, ELBO, số cụm có mẫu. |
| **VADE-10 — Thực nghiệm Fashion-MNIST** | [#10](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/10) | Chờ | **Hiếu (TV3)** | #4, #5, #6 | Chủ trì `notebooks/04_fashion_mnist.py`. Dùng lại loader của Tiến và mô hình VaDE của Đăng để chạy VaDE, GMM, AE+GMM trên Fashion-MNIST; báo 3 độ đo, ảnh đại diện, lớp bị gộp và link W&B. |

## Phase 4 — Báo cáo và nộp (Hiếu chủ trì tổng hợp; Đăng & Tiến hoàn thiện phần phụ trách)

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-11 — Tổng hợp báo cáo IEEE** | [#11](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/11) | Chờ | **Hiếu (TV3)** chủ trì; Đăng & Tiến đóng góp | #7 đến #10 | `Report.pdf` ở root, chuẩn IEEE 10–15 trang chính. Đăng rà phương pháp, độ phức tạp & ablation; Tiến dò số liệu theo W&B & benchmark; Hiếu ghép báo cáo, viết phê bình, Hình 6, Fashion-MNIST, kết luận & tài liệu tham khảo. |
| **VADE-12 — Kiểm tra bản nộp và vấn đáp** | [#12](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/12) | Chờ | **Hiếu (TV3)**, cả nhóm kiểm tra chéo | #11 | Bốn notebook Run All sạch trong môi trường sạch. Xuất bản Molab công khai, hoàn thiện `README.md`, xác nhận `paper/VaDE_IJCAI2017.pdf` và `Report.pdf`. Cả nhóm tập vấn đáp; Hiếu nộp link GitHub public trên Moodle. |

**Thứ tự triển khai hiện tại.** Đăng đã hoàn tất `#1`, `#2`, `#3`. **Tiến (TV2)** có thể bắt đầu ngay **`#4` (loader + metrics + GMM thử)** và **`#5` (marimo mẫu + W&B + khung IEEE)**. Sau khi `#4` có loader và metrics, **Đăng (TV1)** triển khai **`#6` (mô hình VaDE)** rồi **Tiến** chạy **`#7` (Bảng 2)** — hoàn chỉnh toàn bộ nền tảng để **Hiếu (TV3)** bước vào Phase 3 (`#8`, `#10`) và Phase 4 (`#11`, `#12`).

[Đề đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/) · [Paper VaDE](https://ijcai.org/proceedings/2017/0273.pdf) · [PDF nội bộ](paper/VaDE_IJCAI2017.pdf)
