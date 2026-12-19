# Tái tạo thực nghiệm và báo cáo

Chạy tất cả lệnh từ thư mục gốc của một **bản clone Git mới**, sau [bước cài đặt](../README.md). Các module huấn luyện lưu mã commit cùng checkpoint. Dùng bản clone riêng để bảo toàn checkpoint và bản xem trước notebook đã công bố. Các lệnh bên dưới dùng PowerShell.

## 1. Kiểm tra bản đã công bố

```powershell
uv run --no-sync ruff check .
uv run --no-sync pytest -q
uv run --no-sync python scripts/verify_delivery.py
uv run --no-sync python scripts/verify_delivery.py --online --data
```

Lần đầu cần mạng để tải hai tập ảnh. Nếu thiếu tệp nén khi kiểm tra `--data`, chạy notebook 02 và 04 hoặc `uv run --no-sync python report/figures.py` để tải đủ cả phần train và test. Tùy chọn `--online` đọc W&B bằng yêu cầu ẩn danh và kiểm tra mã ở Molab trên `main`. Lệnh này không thay đổi bất kỳ run nào. Khi làm việc trên nhánh khác, liên kết Molab vẫn trỏ tới nội dung đã xuất bản trên `main`.

## 2. Chạy thử quá trình học trên CPU

Trong một cửa sổ PowerShell mới, chạy bộ lệnh sau. Smoke lấy 2.000 ảnh, chạy hai epoch AE và hai epoch VaDE. Kết quả smoke có thể còn rất ít cụm hoạt động nên chỉ dùng để kiểm tra luồng xử lý.

```powershell
$env:WANDB_MODE = 'disabled'
$env:VADE_BENCH_MODE = 'smoke'
$env:VADE_SEEDS = '42'
$env:VADE_CC_MODE = 'smoke'
$env:VADE_ABLATION_MODE = 'smoke'
$env:VADE_FASHION_MODE = 'smoke'
uv run --no-sync python notebooks/01_mnist_benchmark.py
uv run --no-sync python -m vade.cluster_count --mode smoke --seed 42 --device cpu --wandb-mode disabled
uv run --no-sync python -m vade.ablation --mode smoke --seeds 42 --device cpu --wandb-mode disabled
uv run --no-sync python -m vade.fashion --mode smoke --seeds 42 --device cpu --wandb-mode disabled
uv run --no-sync python notebooks/02_mnist_cluster_count.py
uv run --no-sync python notebooks/03_gmm_init_ablation.py
uv run --no-sync python notebooks/04_fashion_mnist.py
```

Đóng cửa sổ này sau khi chạy thử.

## 3. Tái huấn luyện đầy đủ

Mở cửa sổ PowerShell mới để không kế thừa chế độ smoke. Các lệnh dưới ghi kết quả mới vào `outputs/retrain`. Mỗi lần huấn luyện có thể mất nhiều giờ, nhất là trên CPU. Chạy 01 trước 03 để có checkpoint AE của từng seed trong `checkpoints/full`.

```powershell
$env:WANDB_MODE = 'disabled'
$env:VADE_BENCH_MODE = 'full'
$env:VADE_SEEDS = '42,123,2026'
$env:VADE_BENCH_OUTPUT = 'outputs/retrain/01/full'
uv run --no-sync python notebooks/01_mnist_benchmark.py
uv run --no-sync python -m vade.cluster_count --mode full --seed 2026 --ks 7 10 14 --output-dir outputs/retrain/02 --skip-baseline --wandb-mode disabled
uv run --no-sync python -m vade.ablation --mode full --seeds 42 123 2026 --output-dir outputs/retrain/03 --wandb-mode disabled
uv run --no-sync python -m vade.fashion --mode full --seeds 42 123 2026 --output-dir outputs/retrain/04 --wandb-mode disabled
```

- Notebook 01 tái dùng JSON nếu có sẵn trong thư mục đích. Dùng đường dẫn mới cho mỗi đợt độc lập. Bản VAE+GMM công bố đặt seed sau khi tạo mạng, bản hiện tại cố định cả khởi tạo. Thiết bị và thư viện cũng có thể làm thay đổi kết quả.
- Lệnh 02 chạy ba mô hình từ một AE và bỏ qua tải mốc bên ngoài. Nếu muốn kiểm tra lại mốc gốc, đặt `$env:WANDB_BASE_URL = 'https://api.forge.coreweave.com'`, đăng nhập W&B khi cần, thay `--skip-baseline` bằng `--baseline-artifact tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/mnist_vade_k10_seed2026_full:v0`. Notebook 02 đã có sẵn JSON của mốc này.
- Thí nghiệm 03 công bố dùng AE từ đợt huấn luyện #6. Lệnh trên tạo một đợt mới từ AE của 01, giữ nguyên thiết kế theo cặp trong từng seed. Xem [chi tiết](../docs/gmm_init_ablation.md). Để xem kết quả mới, đặt `$env:VADE_ABLATION_RESULTS_DIR = 'outputs/retrain/03'`.
- Để xem 02 và 04 với dữ liệu tái huấn luyện, đặt `$env:VADE_CC_RESULTS_DIR = 'outputs/retrain/02'` và `$env:VADE_FASHION_RESULTS_DIR = 'outputs/retrain/04'` trước khi mở notebook. Các nhận xét viết sẵn mô tả đợt công bố. Tránh đưa phiên chạy thử lên nhánh nộp.
- `disabled` không tải nhật ký lên mạng. Dùng `offline` để lưu nhật ký mới trên máy. [Dự án W&B của nhóm](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade) đã có các lượt dùng trong báo cáo.

## 4. Đối chiếu trọng số tác giả

Sau khi tải MNIST bằng notebook 01, chạy độc lập lệnh sau.

```powershell
uv run --no-project --with h5py --with scipy python scripts/check_author_weights.py
```

Chương trình tự tải hai tệp trọng số từ [phiên bản eca52b4 của tác giả](https://github.com/slim1017/VaDE/tree/eca52b4b57e32a68f578de7a54eda5d39907b0fe/trained_model_weights), xác minh SHA-256 và chỉ thực hiện suy luận. `h5py` chỉ đọc tệp HDF5 của phép đối chiếu, không tham gia tiền xử lý hay huấn luyện của nhóm. Mốc kiểm tra là 66.123/70.000 ảnh, tương ứng 94,4614%. Không tải hoặc chạy mã Python của tác giả.

## 5. Xuất báo cáo và bản xem trước

Nguồn chính là [main.tex](main.tex). Cần XeLaTeX, BibTeX, IEEEtran, font TeX Gyre Termes và các gói khai báo trong tệp chính. Các hình PDF đã đi kèm. Chạy lệnh đầu nếu muốn dựng lại hình từ dữ liệu và kiểm tra ma trận đếm.

```powershell
uv run --no-sync python report/figures.py
xelatex -halt-on-error -jobname=Report report/main.tex
bibtex Report
xelatex -halt-on-error -jobname=Report report/main.tex
xelatex -halt-on-error -jobname=Report report/main.tex
```

Nguồn số liệu của Bảng III–VIII lần lượt là notebook 01, 01, mã tác giả, 02, 03 và 04. Khi thay số liệu cần cập nhật cả nhận xét, bảng LaTeX, [danh mục run](../docs/runs.md) và [phụ lục](sections/appendix.tex). Dùng phiên PowerShell mới, với các biến chế độ để mặc định, để tái tạo ảnh chụp đầu ra Molab.

```powershell
Get-ChildItem notebooks/0[1234]*.py | ForEach-Object {
    uv run --no-sync marimo export session $_.FullName --force-overwrite
    if ($LASTEXITCODE) { throw $_.Name }
}
```

Kiểm tra các tệp phiên chạy trước khi commit. Một lần chạy smoke có thể thay đổi chúng trên máy.
