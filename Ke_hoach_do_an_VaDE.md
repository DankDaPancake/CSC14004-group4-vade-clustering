# Kế hoạch đồ án VaDE — Nhóm 4

Nhóm đã đăng ký bài báo *Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering* (IJCAI 2017) với TA. VaDE dùng hỗn hợp Gaussian làm prior trong không gian ẩn để học biểu diễn và phân cụm cùng lúc. Nhóm sẽ tự cài đặt mô hình theo paper và kiểm tra mức độ tái hiện bằng thực nghiệm. [Paper VaDE](https://ijcai.org/proceedings/2017/0273.pdf) · [Yêu cầu đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)

## Thông tin thành viên và phân vai

| Vai trò | MSSV | Họ và tên | Mảng phụ trách chính |
| --- | --- | --- | --- |
| **TV1** | `24127272` | **Lý Huỳnh Minh Đăng** | Đặc tả mô hình, hạ tầng repo/môi trường, tự cài đặt VaDE (PyTorch), checkpoint MNIST `K=10`, Notebook 03 (Ablation khởi tạo tâm cụm), phần Phương pháp & Độ phức tạp trong báo cáo. |
| **TV2** | `24127130` | **Trần Minh Tiến** | Data loader (MNIST & Fashion-MNIST), bộ độ đo ACC/NMI/ARI + unit test, notebook marimo mẫu, thiết lập W&B & khung IEEE, Notebook 01 (Benchmark Bảng 2 & đối chiếu mã tác giả). |
| **TV3** | `24127169` | **Trương Lê Trung Hiếu** | Tiếp nhận nền tảng từ Đăng & Tiến để chạy Notebook 02 (Hình 6, `K=7, 14`) và Notebook 04 (Fashion-MNIST); chủ trì ghép `Report.pdf` IEEE, phân tích phê bình, xuất bản Molab & nộp Moodle. |

> **Nguyên tắc phối hợp (Prerequisite-first):** **Đăng (TV1)** và **Tiến (TV2)** hoàn thiện toàn bộ hạ tầng và các đầu việc tiền đề ở **Phase 1 & Phase 2** (`#1`–`#7`: giao thức, đặc tả ELBO, repo & môi trường `uv`/PyTorch, data loader dùng chung, độ đo đánh giá, W&B, mô hình VaDE và checkpoint MNIST `K=10`). Khi **Hiếu (TV3)** bước vào giai đoạn thực nghiệm chính ở **Phase 3**, toàn bộ pipeline đã chạy ổn định và có sẵn dữ liệu/mô hình để triển khai ngay hai thực nghiệm mở rộng rồi tổng hợp báo cáo ở **Phase 4**.

**Lịch dự kiến:** 4 tuần kể từ lúc nhóm bắt đầu. Phạm vi cốt lõi gồm 2 thực nghiệm tái hiện trên MNIST (Bảng 2 và Hình 6), 1 ablation về khởi tạo GMM và 1 thực nghiệm trên dữ liệu mới Fashion-MNIST.

## Phân công theo từng phase

| Phase | TV1 — Lý Huỳnh Minh Đăng (`24127272`) | TV2 — Trần Minh Tiến (`24127130`) | TV3 — Trương Lê Trung Hiếu (`24127169`) | Điều kiện bàn giao |
| --- | --- | --- | --- | --- |
| **1. Chuẩn bị & Nền tảng · Tuần 1** | Hoàn thiện `docs/mnist_protocol.md` (`#1`), `docs/vade_method.md` (`#2`), dựng khung repo, `.gitignore`, `pyproject.toml`, `README.md`, `docs/handoff.md` và môi trường `uv`/PyTorch/CUDA (`#3`). | Viết `src/vade/data.py` (MNIST smoke/full & Fashion-MNIST), `src/vade/metrics.py` (ACC Hungarian, NMI, ARI + unit test) và `src/vade/baselines.py` GMM thử (`#4`). Viết `src/vade/tracking.py`, notebook marimo mẫu `00_smoke_template.py` và mở project W&B công khai (`#5`). | Đọc `docs/mnist_protocol.md`, `docs/vade_method.md` và `docs/handoff.md`; kiểm tra cài đặt môi trường sạch trên máy và chạy thử notebook mẫu để sẵn sàng nhận bàn giao. | Repo public, môi trường `uv` chạy sạch, loader + metrics có unit test, có run W&B mẫu và cấu hình chung. |
| **2. Cài VaDE & Bảng 2 · Tuần 2** | Tự cài Autoencoder, khởi tạo GMM và tối ưu ELBO trong `src/vade/` (`#6`). Vượt qua 5 tiêu chí sanity check trên smoke test, huấn luyện và bàn giao checkpoint MNIST `K=10` cùng API suy luận. | Chủ trì `notebooks/01_mnist_benchmark.py` (`#7`). Chạy VaDE, GMM, AE+GMM và VAE+GMM trên 70.000 ảnh MNIST, tính ACC/NMI/ARI, sai lệch tương đối so với paper và đối chiếu mã tác giả. | Chạy kiểm tra chéo Notebook 01 từ môi trường sạch, chuẩn bị cấu trúc lưới ảnh và tiêu chí đọc kết quả cho Hình 6 (`#8`) và Fashion-MNIST (`#10`). | Có mã VaDE sạch kèm docstring, checkpoint MNIST `K=10`, bảng Bảng 2 đầu tiên với đủ link W&B. Nền tảng cho Hiếu hoàn tất. |
| **3. Thực nghiệm mở rộng · Tuần 3** | Chủ trì `notebooks/03_gmm_init_ablation.py` (`#9`). So sánh khởi tạo tâm GMM vs tâm ngẫu nhiên trên cùng AE checkpoint, phân tích ELBO, active clusters và độ ổn định qua seed. | Hỗ trợ đối chiếu số liệu W&B và kiểm tra chéo pipeline đánh giá trên các thực nghiệm mới; hoàn thiện nháp phần Benchmark & Sai lệch tương đối. | Chủ trì `notebooks/02_mnist_cluster_count.py` (`#8`, tái hiện Hình 6 với `K=7, 14` dùng mốc `K=10`) và `notebooks/04_fashion_mnist.py` (`#10`, dùng sẵn loader & VaDE để chạy Fashion-MNIST và phân tích lớp bị gộp). | Đủ 4 notebook marimo có bảng/hình, log W&B và nhận xét định lượng/định tính. Kiểm tra chéo vòng tròn `Đăng → Hiếu → Tiến → Đăng`. |
| **4. Báo cáo và nộp · Tuần 4** | Hoàn thiện phần Phương pháp, sơ đồ tự vẽ, ký hiệu, ELBO, độ phức tạp và kết quả Ablation trong `#11`. | Hoàn thiện phần Benchmark MNIST, sai lệch tương đối, đối chiếu mã tác giả và dò khớp toàn bộ số liệu báo cáo với W&B trong `#11`. | Chủ trì ghép `Report.pdf` IEEE 10–15 trang (`#11`), hoàn thiện phần Bối cảnh, Phê bình, Hình 6, Fashion-MNIST, Kết luận & Tài liệu tham khảo. Xuất bản Molab, hoàn thiện `README.md` và nộp Moodle (`#12`). | Cả 3 xác nhận checklist, tập vấn đáp và chốt bản nộp nội bộ trước hạn Moodle 2 ngày. Hiếu phụ trách nộp link GitHub public. |

**Bàn giao giữa các thành viên.** Tiến cung cấp loader (`src/vade/data.py`), bộ độ đo (`src/vade/metrics.py`) và khung W&B/marimo. Đăng cung cấp môi trường `uv`, mã VaDE (`src/vade/`), lệnh chạy, cấu hình và checkpoint `K=10`. Hiếu nhận trọn bộ module và checkpoint đã kiểm thử để triển khai Notebook 02, Notebook 04 và tổng hợp báo cáo. Mỗi kết quả bàn giao kèm seed, commit SHA, cấu hình, hình/bảng và link W&B. Nếu thời gian GPU hạn chế, ưu tiên chạy xong 1 lượt (`seed=42`) cho đủ 4 notebook trước khi mở rộng lên 3 seed.

## Thiết kế thực nghiệm và tiêu chí hoàn thành

| Notebook | Phụ trách | Thiết kế và đầu ra |
| --- | --- | --- |
| **`01_mnist_benchmark.py`** | **Tiến (TV2)** | Tái hiện cột MNIST của Bảng 2 trên 70.000 ảnh với `K=10`. So sánh VaDE, GMM, AE+GMM và VAE+GMM. Báo cáo ACC, NMI, ARI, đối chiếu mốc **94,46%** của paper, tính sai lệch tương đối (%) và đối chiếu mã tác giả. |
| **`02_mnist_cluster_count.py`** | **Hiếu (TV3)** | Tái hiện Hình 6 bằng cách huấn luyện với `K=7` và `K=14`, dùng checkpoint `K=10` của Đăng làm mốc. Xuất lưới ảnh thật theo cụm và bảng đếm nhãn thật theo cụm để phân tích cụm gộp/tách. |
| **`03_gmm_init_ablation.py`** | **Đăng (TV1)** | Giữ cùng checkpoint autoencoder, trọng số hỗn hợp và phương sai ban đầu. So sánh tâm từ GMM fit trên embedding với tâm lấy ngẫu nhiên từ embedding trên cùng seed và ngân sách huấn luyện. Báo cáo ACC, NMI, ARI, ELBO và số cụm có mẫu. |
| **`04_fashion_mnist.py`** | **Hiếu (TV3)** | Dùng lại loader của Tiến và mô hình VaDE của Đăng để huấn luyện `K=10` trên Fashion-MNIST, so sánh với GMM và AE+GMM. Báo cáo ACC, NMI, ARI, ảnh đại diện và phân tích các cặp lớp quần áo bị gộp. |

Nhóm chỉ dùng nhãn thật để đánh giá và phân tích sau huấn luyện. Mục tiêu là **3 seed** (`42, 123, 2026`) cho các so sánh định lượng chính, báo `mean ± std`. Paper chọn kết quả tốt nhất theo hàm mục tiêu từ 10 lần khởi tạo, nên nhóm ghi rõ khác biệt giao thức khi đối chiếu. Mã tác giả (`slim1017/VaDE`) chỉ dùng để đối chiếu kết quả. [Paper VaDE, §4.2–4.3 và §4.6](https://ijcai.org/proceedings/2017/0273.pdf) · [Fashion-MNIST](https://research.zalando.com/project/fashion_mnist/fashion_mnist/)

## Checklist trước khi nộp

- [ ] **Đăng + Hiếu** kiểm tra báo cáo có ít nhất 2 phương pháp tiền nhiệm, 3 điểm mạnh có dẫn chứng, 2 hạn chế, các giả định và 2 hướng mở rộng; phần phương pháp có hình tự vẽ, công thức ELBO, bảng ký hiệu và độ phức tạp.
- [ ] **Đăng + Tiến** kiểm tra cả 4 notebook marimo đều Run All được trong môi trường sạch, mỗi notebook có ô giải thích và mã dùng chung có docstring. Bảng tái hiện có đối chiếu và giải thích sai lệch.
- [ ] **Tiến + Hiếu** mở tất cả link Molab và W&B khi chưa đăng nhập (ẩn danh). `README.md` có đủ tên, MSSV, phân công, cách chạy và bảng ánh xạ `notebook ↔ Molab ↔ W&B`.
- [ ] **Hiếu** kiểm tra `Report.pdf` ở root theo mẫu IEEE, dài 10–15 trang chính (không tính tài liệu tham khảo và phụ lục), có paper gốc và ít nhất 5 nguồn liên quan. Xác nhận `paper/VaDE_IJCAI2017.pdf` có trong repo.
- [ ] **Cả nhóm** tập giải thích ELBO, khởi tạo GMM, Hungarian matching và nguyên nhân chênh lệch với paper. Hiếu nộp link GitHub public trên Moodle. [Quy cách của TA](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)
