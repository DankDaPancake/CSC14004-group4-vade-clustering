## Ghép phần của Đăng vào báo cáo IEEE

- Đưa `sections/vade_method.tex` vào vị trí mục Phương pháp và `sections/vade_ablation.tex` vào mục Thực nghiệm. Các hình TikZ và bảng đi cùng từng mục.
- Preamble cần `amsmath`, `amssymb`, `tikz` và `hyperref`. Bản thử dùng IEEEtran hai cột với XeLaTeX, `fontspec` và TeX Gyre Termes để hiển thị tiếng Việt.
- Ghép hai mục trong `vade_references.bib` vào danh mục chung hoặc thêm tệp vào lệnh `\bibliography`. Giữ khóa `jiang2017vade` và `xie2016dec`, hoặc cập nhật các lệnh `\cite` nếu báo cáo đã có khóa khác cho cùng nguồn.
- Số liệu ablation lấy từ sáu JSON trong `results/03_gmm_init_ablation/full/`. [Bảng đối chiếu W&B](../docs/gmm_init_ablation.md#kết-quả-full)
