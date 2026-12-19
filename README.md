# VaDE trên MNIST và Fashion-MNIST · CSC14004, Nhóm 4

Khai thác dữ liệu và Ứng dụng · Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM

**[Báo cáo IEEE](Report.pdf)** · [Bài báo gốc](paper/VaDE_IJCAI2017.pdf) · [Dự án W&B công khai](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade) · [Đề đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)

Nhóm tự cài đặt [Variational Deep Embedding của Jiang và cộng sự, IJCAI 2017](https://ijcai.org/proceedings/2017/0273.pdf) bằng PyTorch. Bản huấn luyện của nhóm đạt **82,02% ACC trung bình trên MNIST**. Phép kiểm tra độc lập bằng trọng số tác giả công bố đạt 94,46%. Trên Fashion-MNIST, VaDE đạt 54,31% so với 54,53% của AE+GMM. Xem phân tích theo seed và giới hạn của phép so sánh ở mục IV của báo cáo.

## Thành viên và phân công

| Thành viên | MSSV | Công việc phụ trách |
| --- | --- | --- |
| Lý Huỳnh Minh Đăng | 24127272 | Giao thức MNIST, môi trường, mô hình VaDE, ELBO, độ phức tạp, kiểm tra checkpoint và notebook 03 |
| Trần Minh Tiến | 24127130 | Dữ liệu, ACC/NMI/ARI, baseline, W&B, notebook 01, benchmark và phân tích sai lệch |
| Trương Lê Trung Hiếu | 24127169 | Notebook 02 và 04, phân tích gộp/tách cụm, Fashion-MNIST, phụ trách tổng hợp báo cáo và kiểm tra bản nộp |

## Bốn thực nghiệm

Mở Molab để đọc mã trực tiếp từ nhánh `main`. [Bản xem trước của marimo](https://docs.marimo.io/guides/publishing/github/) sử dụng tệp phiên chạy trong `notebooks/__marimo__/session/` để hiển thị đầu ra. Chạy lại toàn bộ từ thư mục gốc của bản clone để có đủ mã nguồn, cấu hình và dữ liệu. Mỗi liên kết W&B trong bảng dẫn đến một lượt cụ thể. [Danh mục đầy đủ 30 lượt](docs/runs.md) và Phụ lục A của báo cáo cho phép tra theo seed.

| Mã nguồn | Câu hỏi | Molab công khai | W&B theo thực nghiệm |
| --- | --- | --- | --- |
| [01 · MNIST](notebooks/01_mnist_benchmark.py) | Tái hiện Bảng 2 với bốn phương pháp | [Mở 01](https://molab.marimo.io/github/DankDaPancake/CSC14004-group4-vade-clustering/blob/main/notebooks/01_mnist_benchmark.py) | [VaDE 2026](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/im1120jg) · [12 lượt](docs/runs.md#01) |
| [02 · Số cụm](notebooks/02_mnist_cluster_count.py) | Tái hiện Hình 6 với K bằng 7, 10, 14 | [Mở 02](https://molab.marimo.io/github/DankDaPancake/CSC14004-group4-vade-clustering/blob/main/notebooks/02_mnist_cluster_count.py) | [K=7](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ypf5xn6r) · [3 lượt và mốc 01](docs/runs.md#02) |
| [03 · Khởi tạo](notebooks/03_gmm_init_ablation.py) | Giữ tâm GMM hay lấy ngẫu nhiên từ embedding | [Mở 03](https://molab.marimo.io/github/DankDaPancake/CSC14004-group4-vade-clustering/blob/main/notebooks/03_gmm_init_ablation.py) | [Tâm GMM 42](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ocf144et) · [6 lượt](docs/runs.md#03) |
| [04 · Fashion-MNIST](notebooks/04_fashion_mnist.py) | Đánh giá trên tập dữ liệu mới | [Mở 04](https://molab.marimo.io/github/DankDaPancake/CSC14004-group4-vade-clustering/blob/main/notebooks/04_fashion_mnist.py) | [VaDE 42](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/wh1okstg) · [9 lượt](docs/runs.md#04) |

## Chạy lại từ bản clone sạch

Cài [uv](https://docs.astral.sh/uv/) và Git. Dùng Python 3.12 theo `.python-version`. Máy CPU chạy các lệnh sau.

```bash
git clone https://github.com/DankDaPancake/CSC14004-group4-vade-clustering.git
cd CSC14004-group4-vade-clustering
uv sync --frozen --extra cpu --extra dev
uv run --no-sync pytest -q
uv run --no-sync marimo edit notebooks/01_mnist_benchmark.py
```

Nếu dùng CUDA 12.6 trên Windows hoặc Linux, thay lệnh đồng bộ bằng `uv sync --frozen --extra cu126 --extra dev`. Chỉ chọn một trong hai cấu hình. Mở từng tệp ở bảng trên và chọn **Run All** hoặc chạy tuần tự bằng lệnh sau.

```bash
uv run --no-sync python notebooks/01_mnist_benchmark.py
uv run --no-sync python notebooks/02_mnist_cluster_count.py
uv run --no-sync python notebooks/03_gmm_init_ablation.py
uv run --no-sync python notebooks/04_fashion_mnist.py
```

Chế độ mặc định đọc 31 tệp JSON ở [results](results), tính lại bảng và dựng hình. Notebook 01 có thể khởi động huấn luyện nếu thiếu kết quả. Notebook 02, 03 và 04 đọc kết quả do các module Python tạo. Lượt K=10 gốc trong 02 dùng lại checkpoint của 01, phiên bản `mnist_vade_k10_seed2026_full:v0`. Lượt K=10 huấn luyện chung AE với K=7,14 là đối chứng riêng. Không cần API key để xem kết quả lưu sẵn.

**[Hướng dẫn huấn luyện từ đầu và tái tạo báo cáo](report/README.md)** gồm chế độ thử nhanh, cấu hình đầy đủ, kiểm tra trọng số công bố và cách tách kết quả mới. Notebook 00 chỉ là mẫu thử hạ tầng.

## Dữ liệu

| Tập | Phiên bản và nguồn | Chuẩn bị |
| --- | --- | --- |
| [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) | Bản IDX chuẩn 60.000 + 10.000 ảnh, [nguồn tải OSSCI](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) | Chữ số 0–9 |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | Bản IDX gốc của Zalando, 2017, 60.000 + 10.000 ảnh | Mười lớp thời trang |

[Loader](src/vade/data.py) dùng `torchvision` theo [uv.lock](uv.lock) để tải dữ liệu khi cần vào `data/`. Cả hai tập đều nối train rồi test, chia 255 và trải phẳng ảnh xám 28×28. Nhãn chỉ dùng khi đánh giá. [SHA-256 của tám tệp tải về](docs/data.sha256). Không cần đưa dữ liệu hoặc checkpoint lớn vào Git.

## Tài liệu kỹ thuật

- [Đặc tả mô hình](docs/vade_method.md), [giao thức MNIST](docs/mnist_protocol.md), [cài đặt](src/vade), [kiểm thử](tests).
- [Ablation theo cặp](docs/gmm_init_ablation.md), [mã đối chiếu checkpoint tác giả](scripts/check_author_weights.py), [mã LaTeX](report/main.tex).
- [Phân công và tiến độ](Task_va_issue_VaDE.md), [kiểm tra trước khi nộp và tập vấn đáp](docs/final-handoff.md).
