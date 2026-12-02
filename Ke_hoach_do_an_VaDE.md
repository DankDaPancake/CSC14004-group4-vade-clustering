# Kế hoạch đồ án VaDE — Nhóm 4

Nhóm đã đăng ký bài báo *Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering* (IJCAI 2017) với TA. VaDE dùng hỗn hợp Gaussian làm prior trong không gian ẩn để học biểu diễn và phân cụm cùng lúc. Nhóm sẽ tự cài đặt mô hình theo paper và kiểm tra mức độ tái hiện bằng thực nghiệm. [Paper VaDE](https://ijcai.org/proceedings/2017/0273.pdf) · [Yêu cầu đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)

**Lịch dự kiến:** 4 tuần kể từ lúc nhóm bắt đầu. TV1, TV2 và TV3 là ký hiệu tạm. Cả nhóm điền tên, MSSV, ngày bắt đầu, hạn Moodle và người có GPU ở buổi kickoff. Phạm vi đề xuất là tái hiện cốt lõi với hai thực nghiệm trên MNIST, một ablation riêng và một thực nghiệm trên dữ liệu mới.

## Phân công theo từng phase

| Phase | TV1 — Mô hình | TV2 — Dữ liệu và đánh giá | TV3 — Thực nghiệm và tích hợp | Điều kiện bàn giao |
| --- | --- | --- | --- | --- |
| **1. Chuẩn bị · Tuần 1** | Đọc §3–4.2, lập sơ đồ encoder, decoder, prior và ELBO. Chốt cấu hình pretraining và huấn luyện. | Chuẩn bị MNIST và Fashion-MNIST, viết ACC với Hungarian matching, NMI và ARI. Chạy GMM trên MNIST để kiểm tra pipeline. | Dựng cấu trúc repo, môi trường Python và marimo, tạo run mẫu trên W&B và khung báo cáo IEEE. Tóm tắt GMM và DEC. | Cả ba chạy được notebook thử. Có một dòng baseline đã đối chiếu với W&B và cấu hình chung để triển khai. |
| **2. Cài VaDE và tái hiện Bảng 2 · Tuần 2** | Tự cài autoencoder, encoder/decoder VaDE, ELBO và khởi tạo GMM. Kiểm tra huấn luyện trên tập nhỏ rồi bàn giao checkpoint MNIST với K=10. | Chủ trì notebook 01. Chạy GMM, AE+GMM và VAE+GMM trên cùng dữ liệu, chấm VaDE và lập bảng so sánh với paper. Đối chiếu kết quả từ mã tác giả trong môi trường riêng. | Kiểm tra chạy lại từ môi trường sạch, tổng hợp link W&B và viết mô tả quy trình. Chuẩn bị notebook 02 và tiêu chí đọc hình. | Có cấu hình, checkpoint và bảng MNIST đầu tiên. Loss hữu hạn, xác suất gán cụm chuẩn hóa, các dòng kết quả truy được đến run tương ứng. |
| **3. Thực nghiệm mở rộng · Tuần 3** | Chủ trì notebook 03 về khởi tạo GMM. Phân tích ELBO, số cụm có mẫu và độ ổn định qua các seed. | Chủ trì notebook 04 trên Fashion-MNIST. Chạy VaDE và baseline, phân tích các lớp thường bị gộp. | Chủ trì notebook 02 với K=7 và K=14. Vẽ lại Hình 6 từ ảnh thật được gán cụm và phân tích các trường hợp gộp hoặc tách chữ số. | Bốn notebook có bảng hoặc hình, log W&B và nhận xét dựa trên kết quả. TV1 → TV3 → TV2 → TV1 kiểm tra chéo notebook. |
| **4. Báo cáo và nộp · Tuần 4** | Hoàn thiện phương pháp, ký hiệu, công thức và phân tích độ phức tạp. Viết kết quả ablation. | Hoàn thiện bảng benchmark, phân tích sai lệch và kết quả Fashion-MNIST. Dò số liệu giữa báo cáo và W&B. | Ghép báo cáo, hoàn thiện phê bình và kết luận, xuất bản notebook trên Molab, hoàn thiện README. | Cả ba xác nhận checklist, chạy thử vấn đáp và chốt bản nộp nội bộ trước hạn Moodle dự kiến 2 ngày. TV3 phụ trách nộp. |

**Bàn giao giữa các thành viên.** TV2 cung cấp loader, tiền xử lý và hàm đánh giá dùng chung. TV1 cung cấp lệnh chạy, cấu hình, checkpoint và cách suy luận nhãn cụm để TV2 và TV3 dùng cùng pipeline. Mỗi người bàn giao kết quả kèm seed, phiên bản mã, cấu hình, hình hoặc bảng và link W&B. Nếu chạy thử cho thấy thời gian GPU hạn chế, ưu tiên hoàn thành một lượt cho cả bốn notebook trước khi tăng số seed. Ghi rõ số lượt chạy thực tế.

## Việc bạn làm trước trong Phase 1

Phân công đề xuất cho bạn là **điều phối buổi khởi động và phụ trách đặc tả mô hình VaDE (TV1)**. Mục tiêu trong hai ngày đầu là chốt cách chạy MNIST để TV2 bắt đầu dữ liệu và độ đo, còn TV3 dựng môi trường và W&B. TV1 là vai trò tạm đến khi nhóm chốt phân công.

| Thời điểm | Việc bạn làm | Đầu ra |
| --- | --- | --- |
| **15 phút đầu** | Điền ngày bắt đầu, hạn nộp nếu đã có và điều kiện chạy CPU/GPU. Gắn tên ba người vào TV1–TV3 khi nhóm xác nhận. | Mốc tuần 1 và người nhận từng việc. |
| **30 phút tiếp theo** | Chốt giao thức và gửi cho TV2, TV3. Dùng MNIST chuẩn hóa pixel về [0, 1], ảnh làm phẳng thành 784 chiều, K=10 cho benchmark. Chốt một cấu hình chạy thử trên tập nhỏ và danh sách seed. Nhãn thật chỉ dùng để chấm ACC, NMI và ARI. | Bản nháp giao thức trong `docs/mnist_protocol.md`, đủ để hai người bắt đầu làm song song. |
| **60–90 phút tiếp theo** | Đọc §3.1–3.3 và §4.2. Viết sơ đồ từ ảnh qua encoder đến latent, decoder và xác suất thuộc cụm. Ghi ký hiệu và kích thước tensor với một batch B ảnh, bao gồm đầu vào B×784, latent B×10 và xác suất cụm B×K. Ghi các thành phần của ELBO và ba bước pretrain autoencoder, fit GMM trên embedding, tối ưu chung VaDE. | Bản nháp `docs/vade_method.md` có sơ đồ, công thức và bảng ký hiệu. |
| **Cuối ngày 1** | Bàn giao giao thức cho TV2 và các điều kiện chạy thử cho TV3. Ghi phần nào lấy từ paper và phần nào nhóm tự chọn, nhất là cách chọn checkpoint và seed. | TV2 có thể viết loader, metrics và chạy GMM. TV3 có thể chuẩn bị môi trường, notebook marimo và W&B. |
| **Ngày 2** | Đọc lại công thức đối chiếu với paper và nhờ TV2 kiểm tra luồng dữ liệu. Chốt các điều kiện kiểm tra lần chạy VaDE đầu tiên, gồm loss hữu hạn, kích thước đầu ra đúng và xác suất cụm mỗi ảnh có tổng bằng 1. | Đặc tả đủ để bạn bắt đầu pretrain và cài VaDE, còn TV2 và TV3 có tiêu chí kiểm tra tích hợp. |

**Kết thúc phần mở đầu** khi cả ba đọc được cùng một giao thức, TV2 và TV3 đã có đầu vào để triển khai, và bạn có thể giải thích luồng từ ảnh đầu vào đến nhãn cụm. Cấu hình chạy thử dùng để kiểm tra pipeline. Mốc **94,46% ACC** dùng khi đối chiếu benchmark đầy đủ. [Paper VaDE, §3 và §4](https://ijcai.org/proceedings/2017/0273.pdf)

## Thiết kế thực nghiệm và tiêu chí hoàn thành

| Notebook | Phụ trách | Thiết kế và đầu ra |
| --- | --- | --- |
| **01 — Benchmark MNIST** | TV2 | Tái hiện phần MNIST của Bảng 2 trên 70.000 ảnh với K=10. So sánh VaDE, GMM, AE+GMM và VAE+GMM. Báo cáo ACC, NMI, ARI. VaDE có mốc ACC **94,46%** trong paper. Tính sai lệch tương đối cho từng chỉ số có mốc và ghi cách chọn run. |
| **02 — Số cụm trên MNIST** | TV3 | Tái hiện Hình 6 bằng cách huấn luyện với K=7 và K=14, dùng K=10 làm mốc. Xuất lưới ảnh theo cụm và bảng đếm nhãn thật theo cụm để giải thích các trường hợp gộp hoặc tách. |
| **03 — Ablation khởi tạo tâm cụm** | TV1 | Giữ cùng checkpoint autoencoder, trọng số hỗn hợp và phương sai ban đầu. So sánh tâm từ GMM fit trên embedding với tâm lấy ngẫu nhiên từ embedding. Dùng cùng seed và ngân sách huấn luyện cho hai nhánh. Báo cáo ba độ đo, ELBO và số cụm có mẫu. |
| **04 — Fashion-MNIST** | TV2 | Huấn luyện VaDE với K=10, so sánh với GMM và AE+GMM theo cùng giao thức trên Fashion-MNIST. Báo cáo ba độ đo, ảnh đại diện và cặp lớp thường bị gộp. |

Nhóm chỉ dùng nhãn thật để đánh giá và phân tích sau huấn luyện. Mục tiêu đề xuất là 3 seed cho các so sánh định lượng chính, báo trung bình và độ lệch chuẩn. Paper chọn theo hàm mục tiêu từ 10 lần khởi tạo, nên ghi rõ khác biệt khi so sánh. Với Bảng 2, paper chỉ có mốc ACC. Sai lệch tương đối (%) bằng trị tuyệt đối của chênh lệch giữa kết quả nhóm và mốc paper, chia cho mốc paper rồi nhân 100. Mã tác giả chỉ dùng để đối chiếu kết quả. [Paper VaDE, §4.2–4.3 và §4.6](https://ijcai.org/proceedings/2017/0273.pdf) · [Fashion-MNIST](https://research.zalando.com/project/fashion_mnist/fashion_mnist/)

## Checklist trước khi nộp

- [ ] **TV1 + TV3** kiểm tra báo cáo có ít nhất 2 phương pháp tiền nhiệm, 3 điểm mạnh có dẫn chứng, 2 hạn chế, các giả định và 2 hướng mở rộng. Phần phương pháp có hình tự vẽ, công thức, diễn giải ký hiệu và độ phức tạp.
- [ ] **TV1 + TV2** kiểm tra bốn notebook marimo đều Run All được, mỗi notebook có ô giải thích và mã dùng chung có docstring. Các bảng tái hiện có đối chiếu và giải thích sai lệch.
- [ ] **TV2 + TV3** mở link Molab và W&B khi chưa đăng nhập. README có tên, MSSV, phân công, cách chạy và bảng ánh xạ notebook với Molab và W&B.
- [ ] **TV3** kiểm tra `Report.pdf` ở root theo mẫu IEEE, dài 10–15 trang chưa tính tài liệu tham khảo và phụ lục, có paper gốc và ít nhất 5 nguồn liên quan trong danh mục. Lưu PDF paper gốc trong `paper/`.
- [ ] **Cả nhóm** tập giải thích ELBO, khởi tạo GMM, Hungarian matching và nguyên nhân chênh lệch với paper. TV3 nộp một link GitHub public trên Moodle. [Quy cách của TA](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)

