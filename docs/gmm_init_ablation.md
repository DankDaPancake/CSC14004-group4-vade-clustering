# Thực nghiệm khởi tạo tâm cụm VaDE

Trong mỗi cặp, hai mô hình xuất phát từ cùng một AE và cùng một GMM đường chéo. Nhánh `gmm` dùng tâm GMM. Nhánh `random` thay riêng tâm bằng K embedding lấy không hoàn lại. Hai nhánh dùng cùng seed cho thứ tự batch và lấy mẫu latent. Chọn checkpoint theo ELBO và chỉ dùng nhãn để chấm kết quả sau huấn luyện.

Chạy từ thư mục gốc sau khi đồng bộ môi trường theo README. Đổi `--device cuda` thành `--device cpu` nếu cần.

```powershell
uv run --no-sync python -m vade.ablation --mode smoke --seeds 42 --device cuda --wandb-mode offline
uv run --no-sync python -m vade.ablation --mode full --seeds 42 123 2026 --device cuda --wandb-mode offline
```

Full dùng các checkpoint `checkpoints/full/mnist_ae_seed{42,123,2026}.pt` từ #6. Dùng `--ae-dir` nếu lưu ở vị trí khác. Các cặp full chạy trên 70.000 ảnh với 100 epoch VaDE mỗi nhánh. Kết quả ghi từng nhánh vào `outputs/03_gmm_init_ablation/<mode>/`, còn checkpoint nằm ở `checkpoints/ablation/<mode>/`. Có thể gọi lại cùng lệnh để tiếp tục. Kết quả đã xong được giữ khi cấu hình và dấu vân tay khởi tạo khớp, còn nhánh đang dở chạy lại từ đầu.

## Xem notebook và đồng bộ W&B

```powershell
uv run --no-sync marimo edit notebooks/03_gmm_init_ablation.py
```

Notebook đọc kết quả lưu sẵn. Đặt `VADE_ABLATION_MODE=smoke` để xem cặp chạy thử hoặc đặt `VADE_ABLATION_RESULTS_DIR` để trỏ tới một thư mục kết quả khác có thư mục con `smoke` hoặc `full`.

Mỗi JSON có `wandb_offline_dir` và `wandb_run_id` để Đăng định danh lượt chạy khi đồng bộ vào project nhóm. Đồng bộ đúng thư mục đã ghi cho từng nhánh, rồi điền URL run vào `wandb_url`. Kết quả có thể đưa vào `results/03_gmm_init_ablation/full/` để notebook khác tải được trên Molab, còn checkpoint giữ trong thư mục được gitignore.
