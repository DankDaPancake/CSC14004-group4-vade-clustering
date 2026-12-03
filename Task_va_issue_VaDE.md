# Task và issue đồ án VaDE

Danh sách dưới đây ánh xạ trực tiếp sang **GitHub Issues** của repo công khai [CSC14004-group4-vade-clustering](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues). TV1, TV2 và TV3 là vai trò đề xuất trong [kế hoạch đồ án](Ke_hoach_do_an_VaDE.md).

## Kết quả kiểm tra cấu hình

| Hạng mục | Trạng thái hiện tại | Việc cần làm tiếp |
| --- | --- | --- |
| Git và GitHub | Đã khởi tạo Git (nhánh `main`), tạo repo public [DankDaPancake/CSC14004-group4-vade-clustering](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering), bật GitHub Issues và tạo đủ 12 issue (#1–#12). | TV3 hoàn thiện `README.md` và `.gitignore` trong #3 (VADE-03). |
| Python và phụ thuộc | Máy có Python 3.12.10 và `uv` 0.9.27. Workspace chưa có `pyproject.toml` / lockfile. Python hiện tại thấy scikit-learn, chưa cài `torch`, `torchvision`, `marimo`, `wandb`. | TV3 tạo môi trường `uv` riêng, chốt phiên bản tương thích trong `pyproject.toml` và ghi lệnh cài trong `README.md`. |
| CPU và GPU | Driver nhận NVIDIA RTX 3050 Ti Laptop, VRAM 4 GB. | Chạy thử CPU trước. Sau khi cài PyTorch (CUDA), xác nhận chạy 1 batch trên GPU rồi ước lượng thời gian benchmark. |
| Tài liệu và cấu trúc | Đã có `paper/VaDE_IJCAI2017.pdf`, `docs/mnist_protocol.md`, `docs/vade_method.md`, kế hoạch và backlog. Chưa có `README.md`, `.gitignore`, `src/`, `notebooks/`, `Report.pdf`. | TV3 dựng khung `src/`, `notebooks/`, `.gitignore`, `README.md` (#3); TV2 bắt đầu loader & metrics (#4). |

## Phase 1 — Chuẩn bị

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-01 — Chốt giao thức MNIST** | [#1](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/1) | Xong | **TV1** | — | Đã hoàn thành tại [`docs/mnist_protocol.md`](docs/mnist_protocol.md): chốt cả chế độ chạy thử (2.000 ảnh, seed 42, K=10, batch 100, 2+2 epoch) và benchmark 70.000 ảnh, mốc Bảng 2 và hợp đồng bàn giao cho TV2, TV3. |
| **VADE-02 — Đặc tả mô hình và ELBO** | [#2](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/2) | Xong | **TV1** | — | Đã hoàn thành tại [`docs/vade_method.md`](docs/vade_method.md): đối chiếu trực tiếp §3 và §4.2 của [`paper/VaDE_IJCAI2017.pdf`](paper/VaDE_IJCAI2017.pdf), gồm sơ đồ kiến trúc, kích thước tensor, ELBO dạng đóng, công thức $\gamma_c$, 3 bước huấn luyện, độ phức tạp và 5 tiêu chí kiểm tra. |
| **VADE-03 — Thiết lập repo và môi trường** | [#3](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/3) | Chờ | TV3 | — | Tạo `README.md`, `.gitignore`, `pyproject.toml`, khung `src/`, `notebooks/`. Cài được trong môi trường sạch và import được `torch`, `torchvision`, `scikit-learn`, `scipy`, `marimo`, `wandb`. |
| **VADE-04 — Loader, độ đo và GMM thử** | [#4](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/4) | Sẵn sàng | TV2 | #1 | Loader trả ảnh đúng dạng `(N, 784)` trong `[0, 1]`. Hàm ACC dùng Hungarian matching và bất biến khi hoán vị ID cụm. Notebook xuất được ACC, NMI, ARI từ GMM. |
| **VADE-05 — Notebook marimo và log thử** | [#5](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/5) | Chờ | TV3 | #1, #3 | Notebook chạy từ đầu đến cuối với cấu hình nhỏ. Run W&B công khai lưu được seed, cấu hình và đầu ra. |

## Phase 2 — Cài VaDE và tái hiện Bảng 2

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-06 — Huấn luyện và suy luận VaDE** | [#6](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/6) | Chờ | TV1 | #2, #3, #4 | Tự cài autoencoder, khởi tạo GMM và tối ưu ELBO. Chạy cấu hình nhỏ với loss hữu hạn, xác suất cụm $B \times K$ có tổng hàng xấp xỉ 1. Bàn giao cấu hình và checkpoint nạp lại được. |
| **VADE-07 — Benchmark MNIST** | [#7](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/7) | Chờ | TV2 | #4, #5, #6 | Chạy VaDE, GMM, AE+GMM và VAE+GMM trên cùng giao thức. Notebook 01 có ba độ đo, mốc ACC của paper, sai lệch tương đối, đối chiếu mã tác giả hoặc ghi rõ trở ngại khi chạy, cùng link run W&B. |

## Phase 3 — Ba thực nghiệm tiếp theo

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-08 — Tái hiện Hình 6** | [#8](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/8) | Chờ | TV3 | #5, #6 | Notebook 02 chạy K=7 và K=14, đối chiếu với K=10. Xuất lưới ảnh và bảng nhãn theo cụm để giải thích ví dụ gộp hoặc tách chữ số. |
| **VADE-09 — Ablation khởi tạo tâm cụm** | [#9](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/9) | Chờ | TV1 | #5, #6 | Notebook 03 dùng cùng checkpoint, trọng số hỗn hợp, phương sai và ngân sách huấn luyện giữa hai nhánh. Đổi cách lấy tâm ban đầu và báo ba độ đo, ELBO, số cụm có mẫu. |
| **VADE-10 — Fashion-MNIST** | [#10](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/10) | Chờ | TV2 | #4, #5, #6 | Notebook 04 chạy VaDE, GMM và AE+GMM. Có ba độ đo, ảnh đại diện, phân tích lớp thường bị gộp và link W&B. |

## Phase 4 — Báo cáo và nộp

| Issue | GitHub | Trạng thái | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | :---: | :---: | --- | --- | --- |
| **VADE-11 — Tổng hợp báo cáo IEEE** | [#11](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/11) | Chờ | TV3, TV1 và TV2 góp phần phụ trách | #7 đến #10 | `Report.pdf` ở root, 10–15 trang chính. TV1 rà phương pháp và độ phức tạp, TV2 dò số liệu theo W&B, TV3 rà phê bình, hình, bảng và tài liệu tham khảo. |
| **VADE-12 — Kiểm tra bản nộp** | [#12](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/12) | Chờ | TV3, cả nhóm kiểm tra chéo | #11 | Bốn notebook Run All được trong môi trường sạch. `README.md` có phân công, hướng dẫn chạy và link công khai. Có PDF paper gốc. Cả nhóm tập vấn đáp và chốt link GitHub public để nộp Moodle. |

**Bước tiếp theo ngay bây giờ.** `VADE-01` (#1) và `VADE-02` (#2) của TV1 đã xong và bàn giao. Hai nhánh song song tiếp theo đã sẵn sàng mở khóa:
1. **TV3 làm VADE-03 (#3) → VADE-05 (#5):** dựng `.gitignore`, `pyproject.toml`, `README.md`, khung `src/` + `notebooks/`, cài môi trường PyTorch/marimo/W&B và chạy notebook thử.
2. **TV2 làm VADE-04 (#4):** cài `src/data.py` (loader MNIST smoke/full + Fashion-MNIST), `src/metrics.py` (ACC Hungarian, NMI, ARI + unit test) và chạy GMM baseline thử.

[Đề đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/) · [Paper VaDE](https://ijcai.org/proceedings/2017/0273.pdf) · [PDF nội bộ](paper/VaDE_IJCAI2017.pdf)

