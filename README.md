# CSC14004 — Nhóm 4: Tái hiện và Đánh giá Thực nghiệm Variational Deep Embedding (VaDE)

Đồ án môn **Khai thác dữ liệu và Ứng dụng (CSC14004)** — Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

- **Bài báo gốc:** Zhuxi Jiang, Yin Zheng, Huachun Tan, Bangsheng Tang, Hanning Zhou, *Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering*, IJCAI 2017 ([PDF trong repo](paper/VaDE_IJCAI2017.pdf) · [IJCAI 2017](https://ijcai.org/proceedings/2017/0273.pdf)).
- **Yêu cầu đồ án:** [CSC14004 Lab Book — Clustering Paper](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/).
- **W&B Project công khai:** [`csc14004-group4-vade`](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade)

---

## Thành viên nhóm và phân công

| Vai trò | MSSV | Họ và tên | Phân công chính |
| --- | --- | --- | --- |
| **TV1** | `24127272` | **Lý Huỳnh Minh Đăng** | Chốt giao thức MNIST (`#1`), đặc tả VaDE & ELBO (`#2`), dựng repo & môi trường (`#3`), tự cài đặt mô hình VaDE (`#6`), Notebook 03 — Ablation khởi tạo tâm cụm (`#9`), phần Phương pháp & Độ phức tạp trong báo cáo. |
| **TV2** | `24127130` | **Trần Minh Tiến** | Data loader MNIST & Fashion-MNIST, bộ độ đo ACC/NMI/ARI & GMM thử (`#4`), helper W&B & notebook marimo mẫu (`#5`), Notebook 01 — Benchmark Bảng 2 & đối chiếu mã tác giả (`#7`), phần Benchmark & Sai lệch tương đối trong báo cáo. |
| **TV3** | `24127169` | **Trương Lê Trung Hiếu** | Nhận bàn giao nền tảng từ Đăng & Tiến để chạy Notebook 02 — Tái hiện Hình 6 (`#8`) và Notebook 04 — Fashion-MNIST (`#10`); dựng khung IEEE, chủ trì tổng hợp `Report.pdf` (`#11`), xuất bản Molab & nộp Moodle (`#12`). |

Xem chi tiết kế hoạch 4 tuần tại [Ke_hoach_do_an_VaDE.md](Ke_hoach_do_an_VaDE.md), bảng theo dõi công việc tại [Task_va_issue_VaDE.md](Task_va_issue_VaDE.md), và quy trình bàn giao PR/nhánh tại [docs/handoff.md](docs/handoff.md).

---

## Cấu trúc thư mục

```text
CSC14004-group4-vade-clustering/
├── docs/
│   ├── handoff.md               # Quy trình Git/PR, định dạng checkpoint & phiếu bàn giao theo chặng
│   ├── mnist_protocol.md        # Giao thức chạy thử, benchmark 70k ảnh & hợp đồng bàn giao
│   └── vade_method.md           # Đặc tả kiến trúc VaDE, ELBO dạng đóng, 3 bước huấn luyện & sanity checks
├── notebooks/                   # Các notebook marimo cho 4 thực nghiệm chính
├── paper/
│   └── VaDE_IJCAI2017.pdf       # Bản PDF gốc của bài báo IJCAI 2017
├── src/
│   └── vade/                    # Mã nguồn tự cài (data, metrics, models, training)
├── tests/                       # Unit tests & sanity checks (pytest)
├── Ke_hoach_do_an_VaDE.md       # Kế hoạch 4 phase và phân công thành viên
├── Task_va_issue_VaDE.md        # Bảng ánh xạ 12 issue với GitHub Issues
├── pyproject.toml               # Khai báo phụ thuộc và cấu hình uv
└── README.md
```

*(Các thư mục `data/`, `checkpoints/`, `wandb/`, `outputs/` được loại trừ qua `.gitignore`; dữ liệu MNIST và Fashion-MNIST sẽ được tải tự động qua `torchvision` khi chạy.)*

---

## Hướng dẫn cài đặt và chạy

Yêu cầu: **Python 3.12** (hỗ trợ `3.10–3.12`) và trình quản lý gói **[uv](https://docs.astral.sh/uv/)**.

### 1. Cài đặt môi trường

- **Máy có GPU NVIDIA (CUDA 12.6 — khuyến nghị, đã kiểm thử trên RTX 3050 Ti 4 GB):**

```bash
uv sync --extra cu126 --extra dev
```

- **Máy chỉ dùng CPU (hoặc macOS):**

```bash
uv sync --extra cpu --extra dev
```

### 2. Kiểm tra nhanh môi trường & GPU

```bash
uv run python -c "import torch, torchvision, sklearn, scipy, marimo, wandb; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
```

### 3. Chạy kiểm thử và mở notebook marimo

```bash
# Chạy unit tests
uv run pytest

# Mở notebook marimo ở chế độ tương tác
uv run marimo edit notebooks/01_mnist_benchmark.py

# Hoặc chạy toàn bộ notebook như script
uv run python notebooks/01_mnist_benchmark.py
```

---

## Bảng ánh xạ thực nghiệm (Notebook ↔ Molab ↔ W&B)

| # | Notebook marimo | Thực nghiệm | Phụ trách | Molab công khai | W&B Run / Group | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | `notebooks/01_mnist_benchmark.py` | Tái hiện Bảng 2 trên MNIST (`K=10`) | Tiến (`24127130`) | *(Chờ `#12`)* | [Tag `table2`](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade) (12 run, link từng run trong notebook) | Xong (3 seed). VaDE `K=10`: Artifact `mnist_vade_k10_seed{42,123,2026}_full`, alias `best` = seed 2026 |

**Mốc `K=10` cho `#8`:** tải checkpoint VaDE bằng `download_checkpoint_artifact("tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/mnist_vade_k10_seed2026_full:best")` (trong `vade.tracking`) rồi nạp bằng `vade.training.load_vade_checkpoint(path)`. Kết quả từng seed nằm ở `results/01_mnist_benchmark/full/`.
| 02 | `notebooks/02_mnist_cluster_count.py` | Tái hiện Hình 6 trên MNIST (`K=7, 10, 14`) | Hiếu (`24127169`) | *(Chờ `#12`)* | [K=7](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ypf5xn6r) · [K=10](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/evl5ma8n) · [K=14](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/p1p89hjr) (tag `cluster-count`) | Xong (seed 2026). Mốc `K=10` nạp từ Artifact `mnist_vade_k10_seed2026_full:best` của `#7`; `K=7, 14` và một lượt `K=10` đối chứng huấn luyện chung AE. Lệnh chạy trong notebook; kết quả ở `results/02_mnist_cluster_count/full/` |
| 03 | `notebooks/03_gmm_init_ablation.py` | Ablation khởi tạo tâm cụm GMM vs ngẫu nhiên | Đăng (`24127272`) | *(Chờ `#12`)* | [6 run theo seed](docs/gmm_init_ablation.md#kết-quả-full) | Xong (3 seed, 2 nhánh) |
| 04 | `notebooks/04_fashion_mnist.py` | Đánh giá dữ liệu mới Fashion-MNIST (`K=10`) | Hiếu (`24127169`) | *(Chờ `#12`)* | VaDE [s42](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/wh1okstg) · [s123](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/92mp94pg) · [s2026](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/7zenavsn) (tag `fashion-mnist`, 9 run, link từng run trong notebook) | Xong (3 seed, VaDE / AE+GMM / GMM). Kết quả ở `results/04_fashion_mnist/full/` |
