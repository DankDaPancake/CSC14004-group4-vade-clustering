# Thực nghiệm khởi tạo tâm cụm VaDE

Trong mỗi cặp, hai mô hình xuất phát từ cùng một AE và cùng một GMM đường chéo. Nhánh `gmm` dùng tâm GMM. Nhánh `random` thay riêng tâm bằng K embedding lấy không hoàn lại. Hai nhánh dùng cùng seed cho thứ tự batch và lấy mẫu latent. Chọn checkpoint theo ELBO và chỉ dùng nhãn để chấm kết quả sau huấn luyện.

Chạy từ thư mục gốc sau khi đồng bộ môi trường theo README. Đổi `--device cuda` thành `--device cpu` nếu cần.

```powershell
uv run --no-sync python -m vade.ablation --mode smoke --seeds 42 --device cuda --wandb-mode offline
uv run --no-sync python -m vade.ablation --mode full --seeds 42 123 2026 --device cuda --wandb-mode offline
```

Full dùng các checkpoint `checkpoints/full/mnist_ae_seed{42,123,2026}.pt` từ #6. Dùng `--ae-dir` nếu lưu ở vị trí khác. Các cặp full chạy trên 70.000 ảnh với 100 epoch VaDE mỗi nhánh. Kết quả ghi từng nhánh vào `outputs/03_gmm_init_ablation/<mode>/`, còn checkpoint nằm ở `checkpoints/ablation/<mode>/`. Có thể gọi lại cùng lệnh để tiếp tục. Kết quả đã xong được giữ khi cấu hình và dấu vân tay khởi tạo khớp, còn nhánh đang dở chạy lại từ đầu.

## Xem notebook

```powershell
uv run --no-sync marimo edit notebooks/03_gmm_init_ablation.py
```

Notebook đọc kết quả lưu sẵn. Đặt `VADE_ABLATION_MODE=smoke` để xem cặp chạy thử hoặc đặt `VADE_ABLATION_RESULTS_DIR` để trỏ tới một thư mục kết quả khác có thư mục con `smoke` hoặc `full`.

## Đồng bộ sáu run full lên W&B

Sáu run của #9 đã được đồng bộ vào project `csc14004-group4-vade`. Các lệnh sau dùng khi cần đồng bộ lại từ máy đã huấn luyện. [Project W&B của nhóm](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade)

### 1. Đăng nhập trên máy đã huấn luyện

Mở PowerShell tại thư mục gốc repo. Đăng nhập bằng API key của tài khoản W&B của bạn khi CLI hỏi. Tài khoản cần quyền ghi vào team của project. Nếu sync trả về lỗi quyền truy cập, nhờ Tiến kiểm tra lời mời hoặc cấp quyền ghi.

```powershell
$env:WANDB_BASE_URL = 'https://api.forge.coreweave.com'
uv run --no-sync wandb login --cloud --verify
```

Lệnh trên dùng CLI W&B 0.31.3 trong môi trường dự án. [Tài liệu vòng đời run của W&B](https://github.com/wandb/wandb/blob/v0.31.0/docs/sdk/run-lifecycle.md)

### 2. Đồng bộ đúng các thư mục đã hoàn tất

Chạy đoạn dưới đây trong cùng cửa sổ PowerShell. Đoạn lệnh lấy đường dẫn từ JSON kết quả và dừng nếu sync một lượt thất bại.

```powershell
$team = 'tmtien2418-i-h-c-qu-c-gia-tp-hcm'
$project = 'csc14004-group4-vade'
$resultDir = 'outputs/03_gmm_init_ablation/full'

foreach ($seed in 42, 123, 2026) {
    foreach ($arm in 'gmm', 'random') {
        $file = Join-Path $resultDir "${arm}_seed${seed}.json"
        $run = Get-Content -LiteralPath $file -Raw -ErrorAction Stop | ConvertFrom-Json
        $offlineDir = $run.wandb_offline_dir
        if (-not $offlineDir -or -not (Test-Path -LiteralPath $offlineDir -PathType Container)) {
            throw "Không tìm thấy thư mục W&B offline cho $arm, seed $seed"
        }
        Write-Host "Sync $arm seed $seed ($($run.wandb_run_id))"
        uv run --no-sync wandb sync --entity $team --project $project $offlineDir
        if ($LASTEXITCODE -ne 0) {
            throw "Sync thất bại cho $arm, seed $seed. Xem lỗi W&B phía trên."
        }
    }
}
```

### 3. Kiểm tra và bàn giao link

Trong project, lọc theo tag `gmm-init-ablation` và kiểm tra sáu tên bắt đầu bằng `03_full_`. Mở từng run để đối chiếu seed, nhánh khởi tạo và đường cong ELBO.

Các URL đã được ghi trong trường `wandb_url` của [kết quả full](../results/03_gmm_init_ablation/full/). Checkpoint lưu cục bộ ở `checkpoints/ablation/full/`.

## Kết quả full

| Seed | ACC GMM | ACC ngẫu nhiên | Chênh lệch ACC |
| --- | ---: | ---: | ---: |
| 42 | [73,49%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/ocf144et) | [63,19%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/gydvl3u9) | +10,30 điểm phần trăm |
| 123 | [81,92%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/maybrz3h) | [72,75%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/h1a46kcv) | +9,17 điểm phần trăm |
| 2026 | [78,77%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/nna0cnf4) | [71,30%](https://forge.coreweave.com/wandb/tmtien2418-i-h-c-qu-c-gia-tp-hcm/csc14004-group4-vade/runs/8a7tuss4) | +7,47 điểm phần trăm |

ACC trung bình tăng từ **69,08%** lên **78,06%**, tương ứng **8,98 điểm phần trăm** trong ba cặp. GMM cũng có NMI và ARI cao hơn trong cả ba cặp. Cả hai cách khởi tạo giữ đủ 10 cụm có mẫu ở checkpoint đã chọn. Chênh lệch ACC đi kèm chênh lệch ELBO trung bình nhỏ hơn 0,12, nên cần đọc hai độ đo cùng nhau khi phân tích khả năng phân cụm.
