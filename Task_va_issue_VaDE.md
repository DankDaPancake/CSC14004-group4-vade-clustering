# Task và issue đồ án VaDE

Danh sách dưới đây dùng mã nội bộ để theo dõi và chuyển sang GitHub Issues khi có repo đích. TV1, TV2 và TV3 là vai trò đề xuất trong [kế hoạch đồ án](Ke_hoach_do_an_VaDE.md). Các mục đang ở trạng thái chờ thực hiện.

## Kết quả kiểm tra cấu hình

| Hạng mục | Quan sát | Việc cần làm |
| --- | --- | --- |
| Git và GitHub | Workspace có tài liệu kế hoạch. Git đã cài, nhưng workspace chưa nằm trong Git working tree. Chưa xác minh được remote, nhánh mặc định, quyền truy cập hay chế độ public. | TV3 xác định URL repo nhóm. Nếu repo đã tồn tại, dùng checkout từ remote. Nếu nhóm chưa có repo, thống nhất repo đích trước khi khởi tạo và kết nối. |
| Python và phụ thuộc | Máy có Python 3.12.10 và uv 0.9.27. Workspace chưa có tệp khai báo phụ thuộc. Python hiện tại thấy scikit-learn, chưa thấy torch, torchvision, marimo hoặc wandb. | Tạo môi trường riêng, chốt phiên bản tương thích và ghi lệnh cài trong README. Dùng Python 3.12 làm cấu hình thử nghiệm ban đầu. |
| CPU và GPU | Driver nhận NVIDIA RTX 3050 Ti Laptop, VRAM 4 GB. | Chạy thử CPU trước. Sau khi cài PyTorch, xác nhận CUDA bằng một batch trên GPU rồi mới ước lượng thời gian chạy toàn bộ. |
| Cấu trúc và đầu ra | Chưa có README, .gitignore, mã nguồn, notebook, PDF paper hoặc báo cáo. | Tạo khung dự án ở Phase 1. Đưa dữ liệu tải về, checkpoint, log và thông tin xác thực vào danh sách loại trừ phù hợp. |

## Phase 1 — Chuẩn bị

| Issue | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | --- | --- | --- |
| **VADE-01 — Chốt giao thức MNIST** | **TV1** | — | Viết giao thức cho hai chế độ. Chạy thử dùng 2.000 ảnh train lấy ngẫu nhiên với seed 42, pixel [0, 1], vector 784 chiều, K=10, batch 100, pretrain 2 epoch và VaDE 2 epoch. Benchmark dùng 70.000 ảnh như paper. TV2 và TV3 đọc được cùng cấu hình và biết đầu vào, đầu ra cần bàn giao. |
| **VADE-02 — Đặc tả mô hình và ELBO** | **TV1** | — | Vẽ encoder, decoder và Gaussian mixture prior. Ghi kích thước tensor, cách tính trách nhiệm cụm, trình tự pretrain → GMM → VaDE và tiêu chí kiểm tra loss. Đối chiếu §3 và §4.2 của paper. |
| **VADE-03 — Thiết lập repo và môi trường** | TV3 | URL repo nhóm | Kiểm tra quyền, remote, nhánh mặc định và chế độ hiển thị. Tạo README, .gitignore, tệp phụ thuộc và khung src/, notebooks/, paper/. Cài được trong môi trường sạch và import được các gói chính. |
| **VADE-04 — Loader, độ đo và GMM thử** | TV2 | VADE-01 | Loader trả ảnh đúng dạng. Hàm ACC dùng Hungarian matching và cho điểm đúng khi hoán vị ID cụm. Notebook xuất được ACC, NMI, ARI từ GMM. Nhãn thật chỉ dùng khi đánh giá. |
| **VADE-05 — Notebook marimo và log thử** | TV3 | VADE-01, VADE-03 | Notebook chạy từ đầu đến cuối với cấu hình nhỏ. Run W&B lưu được seed, cấu hình và đầu ra. |

## Phase 2 — Cài VaDE và tái hiện Bảng 2

| Issue | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | --- | --- | --- |
| **VADE-06 — Huấn luyện và suy luận VaDE** | TV1 | VADE-02, VADE-03, VADE-04 | Tự cài autoencoder, khởi tạo GMM và tối ưu ELBO. Chạy cấu hình nhỏ với loss hữu hạn, xác suất cụm B × K có tổng hàng xấp xỉ 1. Bàn giao cấu hình và checkpoint nạp lại được. |
| **VADE-07 — Benchmark MNIST** | TV2 | VADE-04, VADE-05, VADE-06 | Chạy VaDE, GMM, AE+GMM và VAE+GMM trên cùng giao thức. Notebook 01 có ba độ đo, mốc ACC của paper, sai lệch tương đối, đối chiếu mã tác giả hoặc ghi rõ trở ngại khi chạy, cùng link run cho số liệu của nhóm. |

## Phase 3 — Ba thực nghiệm tiếp theo

| Issue | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | --- | --- | --- |
| **VADE-08 — Tái hiện Hình 6** | TV3 | VADE-05, VADE-06 | Notebook 02 chạy K=7 và K=14, đối chiếu với K=10. Xuất lưới ảnh và bảng nhãn theo cụm để giải thích ví dụ gộp hoặc tách chữ số. |
| **VADE-09 — Ablation khởi tạo tâm cụm** | TV1 | VADE-05, VADE-06 | Notebook 03 dùng cùng checkpoint, trọng số hỗn hợp, phương sai và ngân sách huấn luyện giữa hai nhánh. Đổi cách lấy tâm ban đầu và báo ba độ đo, ELBO, số cụm có mẫu. |
| **VADE-10 — Fashion-MNIST** | TV2 | VADE-04, VADE-05, VADE-06 | Notebook 04 chạy VaDE, GMM và AE+GMM. Có ba độ đo, ảnh đại diện, phân tích lớp thường bị gộp và link W&B. |

## Phase 4 — Báo cáo và nộp

| Issue | Phụ trách | Phụ thuộc | Task và tiêu chí đóng |
| --- | --- | --- | --- |
| **VADE-11 — Tổng hợp báo cáo IEEE** | TV3, TV1 và TV2 góp phần phụ trách | VADE-07 đến VADE-10 | Report.pdf ở root, 10–15 trang chính. TV1 rà phương pháp và độ phức tạp, TV2 dò số liệu theo W&B, TV3 rà phê bình, hình, bảng và tài liệu tham khảo. |
| **VADE-12 — Kiểm tra bản nộp** | TV3, cả nhóm kiểm tra chéo | VADE-11 | Bốn notebook Run All được trong môi trường sạch. README có phân công, hướng dẫn chạy và link công khai. Có PDF paper gốc. Cả nhóm tập vấn đáp và chốt link GitHub public để nộp Moodle. |

**Thứ tự mở đầu.** Bạn nhận VADE-01 và VADE-02. Bàn giao VADE-01 trước để TV2 làm VADE-04 và TV3 nối VADE-05 sau khi môi trường sẵn sàng. TV3 có thể xác minh repo đích và chuẩn bị VADE-03 song song.

[Đề đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/) · [Paper VaDE](https://ijcai.org/proceedings/2017/0273.pdf)

