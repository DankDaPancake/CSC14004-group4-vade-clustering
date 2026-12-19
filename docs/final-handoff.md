# Bàn giao bản nộp và chuẩn bị vấn đáp

**Đầu mối nộp bài là Hiếu.** Theo [đề CSC14004](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/), Moodle nhận duy nhất đường dẫn [repo GitHub công khai](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering). Chỉ dùng đường dẫn đó khi nhánh mặc định đã có bản cuối. Bản ZIP là bản sao để cả nhóm kiểm tra.

## Phần đã kiểm tra trên nhánh tích hợp

- [x] [Báo cáo](../Report.pdf) ở thư mục gốc, IEEE hai cột, 10 trang chính, sau đó là 9 nguồn và phụ lục tra cứu. [PDF bài báo](../paper/VaDE_IJCAI2017.pdf) nằm trong `paper/`.
- [x] [README](../README.md) có phân công, MSSV, môi trường, dữ liệu, nguồn, bảng ánh xạ bốn notebook với Molab và W&B.
- [x] Cài môi trường CPU từ `uv.lock`, tải lại hai bộ dữ liệu, đối chiếu SHA-256 và chạy kiểm thử. Chạy bốn notebook với JSON đã công bố và thử đường huấn luyện smoke. Các kiểm tra này không huấn luyện lại toàn bộ 30 lượt.
- [x] Đọc công khai 30 run và đối chiếu seed, ACC, NMI, ARI, số cụm có mẫu và ELBO khi có. Đã kiểm tra mã nguồn ở bốn link Molab trên `main`. Phiên chạy có bảng và hình thuộc nhánh tích hợp.
- [x] Kiểm tra độc lập trọng số tác giả trên MNIST. Có 66.123/70.000 ảnh khớp sau Hungarian. Trọng số gốc chỉ được dùng đối chiếu.

## Trước khi đưa lên nhánh mặc định

| Người rà | Việc cần xác nhận |
| --- | --- |
| Đăng | Kiểm tra các phương trình ở mục II, giải thích cách tính trách nhiệm và ba cặp ablation. Chạy lại notebook 02 và 04 của Hiếu. |
| Hiếu | Đọc bản ghép IEEE, kiểm tra ảnh, ma trận đếm và hai mốc K=10. Chạy lại notebook 01 của Tiến và xác nhận deadline trên Moodle. |
| Tiến | Dò số theo [danh mục W&B](runs.md) và Phụ lục A, đặc biệt độ lệch chuẩn mẫu, sai lệch tương đối, seed chọn theo ELBO. Chạy lại notebook 03 của Đăng. |

Nhánh `deliverable/issue-11-12-final` kế thừa commit `8e5735e` của [PR #22](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/pull/22). Nếu ghép cả nhánh tích hợp một lần thì nội dung #22 đã có trong đó. Nếu nhóm ghép #22 trước, kiểm tra lại diff của nhánh tích hợp so với `main`. Khi có bản thảo riêng của Tiến hoặc Hiếu, đối chiếu trước khi hợp nhất để tránh mất nội dung.

## Sau khi hợp nhất

- [ ] Từ cửa sổ ẩn danh, mở repo không đăng nhập, tải cả hai PDF từ `main`, kiểm tra đúng tên, MSSV và bản cuối.
- [ ] Từ máy hoặc thư mục mới, cài bằng [hướng dẫn](../README.md), chạy bốn notebook, sau đó chạy `uv run --no-sync python scripts/verify_delivery.py --online --data`. Nếu vừa chạy smoke, mở cửa sổ mới và xuất lại phiên full trước khi cập nhật Git.
- [ ] Mở bốn liên kết Molab từ README. Kiểm tra bảng 01, ảnh và mốc K=10 của 02, ba cặp 03, bảng và lưới ảnh 04. Đối chiếu ít nhất một run từ mỗi notebook. Tuyệt đối không đưa khóa API vào notebook, repo, ảnh chụp hoặc tài liệu.
- [ ] Hiếu xác nhận nhóm duyệt báo cáo để đóng [#11](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/11). Cả nhóm tập trả lời, hoàn thành kiểm tra trước hạn hai ngày theo [#12](https://github.com/DankDaPancake/CSC14004-group4-vade-clustering/issues/12), rồi Hiếu nộp đúng đường dẫn repo và lưu xác nhận Moodle.

## Câu hỏi tập vấn đáp

1. **Nhãn thật tham gia lúc nào?** Mạng học từ ảnh. Chọn checkpoint bằng ELBO. Sau đó dùng nhãn để ghép Hungarian, tính NMI/ARI và phân tích từng cụm. Biết trước K bằng số lớp là một giả định riêng. Nối train và test để phân cụm toàn tập nên không thể gọi ACC là độ chính xác trên dữ liệu chưa thấy.
2. **VaDE khác AE+GMM ở đâu?** AE+GMM đóng băng biểu diễn trước khi khớp hỗn hợp. Với VaDE, KL phụ thuộc cả trung bình hậu nghiệm lẫn tâm và phương sai cụm, nên đạo hàm tiếp tục điều chỉnh encoder. Khi suy luận chỉ cần encoder và prior.
3. **Vì sao dùng trung bình hậu nghiệm khi dự đoán?** Nó tránh nhiễu lấy mẫu giữa hai lần chấm. Khi học, nhóm lấy mẫu để truyền gradient qua phép tái tham số hóa. Trách nhiệm tại một mẫu là xấp xỉ, khác nghiệm mean-field khi giữ cố định phân phối ẩn.
4. **ELBO tốt hơn có chắc ACC cao hơn?** Trên MNIST, seed 2026 có ELBO cao nhất nhưng ACC 77,91%. Seed 123 đạt 87,00%. Không được chọn seed bằng ACC rồi gọi đó là lựa chọn không giám sát.
5. **Tại sao 94,46% và 82,02% cùng xuất hiện?** Một số đo suy luận từ trọng số gốc, số còn lại là trung bình ba lần tự huấn luyện. Sai lệch tuyệt đối là 12,44 điểm phần trăm, tương đối 13,17%. Khác biệt gồm AE ban đầu, cách khởi tạo prior, 100 so với 3.000 epoch và cách chọn lượt. Chưa đo riêng đóng góp của từng yếu tố.
6. **Vì sao có hai hàng K=10?** Mốc 77,91% dùng lại đúng mô hình 01. Đối chứng 75,17% dùng chung AE với K=7 và 14. Chỉ ba lượt dùng chung AE được dùng để bàn tác động riêng của K.
7. **Tại sao K=14 đạt 88,26% nhiều–một nhưng chỉ 74,97% Hungarian?** Hai cụm đều có thể chứa gần như toàn số 1. Hungarian chỉ ghép một cụm với lớp 1. Độ thuần cho phép ghép cả hai và có xu hướng ưu ái phân hoạch chia nhỏ.
8. **Ablation thật sự thay gì?** Chỉ thay tâm bằng mười embedding lấy không hoàn lại. Giữ cùng AE, trọng số, phương sai ban đầu, thứ tự batch và nguồn nhiễu. Chênh ACC trung bình 8,98 điểm phần trăm thuộc ba cặp đó. Không lấy 82,02% của đợt benchmark trừ 69,08% của nhánh ngẫu nhiên.
9. **Fashion-MNIST có chứng minh VaDE luôn tốt hơn?** VaDE có NMI và ARI trung bình cao hơn nhưng ACC 54,31% thấp hơn AE+GMM 54,53%. Có hiện tượng gộp các lớp áo và tách túi thành hai cụm. Ba seed chưa đủ kết luận tổng quát.
10. **Hai cải tiến có thể kiểm tra bằng cách nào?** Đánh giá độ ổn định của phân hoạch ở nhiều K trước khi mở nhãn. Sau đó tách ảnh hưởng của mạng tích chập và mô hình mức xám bằng thí nghiệm hai nhân tố giữ nguyên ngân sách.
