# Huấn luyện và sử dụng checkpoint VaDE

Chạy từ thư mục gốc sau khi cài môi trường theo README.

```powershell
uv run --no-sync python -m vade.training --config configs/mnist_vade_smoke.json --device cuda --wandb-mode disabled
uv run --no-sync python -m vade.training --config configs/mnist_vade_full.json --device cuda --wandb-mode offline
```

Đổi sang `--device cpu` nếu dùng bản PyTorch CPU. Cấu hình smoke chạy 2.000 ảnh và 2 + 2 epoch. Cấu hình full dùng 70.000 ảnh, pretrain AE 50 epoch và huấn luyện VaDE 100 epoch với seed 42. Huấn luyện chỉ nhận ảnh. Checkpoint được chọn theo ELBO ước lượng với cùng seed lấy mẫu qua các epoch. Nhãn thật dùng để tính ACC, NMI và ARI sau huấn luyện.

## Dùng lại cho notebook

```python
import torch

from vade.data import load_mnist
from vade.training import load_vade_checkpoint

images, _ = load_mnist("full")
model = load_vade_checkpoint("checkpoints/full/mnist_vade_k10_seed42.pt")
labels = torch.cat([model.predict(batch) for batch in images.split(100)])
```

`cluster_proba(batch)` trả xác suất của từng cụm. Cả hai API suy luận dùng trung bình posterior. AE lưu cạnh VaDE với tên `mnist_ae_seed42.pt` và có thể khôi phục bằng `Autoencoder(input_dim, latent_dim)` từ `vade.model` cùng `model_state_dict`. Đường dẫn tách theo `smoke` và `full` để hai chế độ không ghi đè nhau.

Cho Fashion-MNIST, sao chép cấu hình và đổi `dataset` thành `fashion_mnist`. Cho thực nghiệm số cụm, đổi `n_clusters`. Ghi lại cấu hình của từng run. Khi dùng W&B online, đặt `WANDB_ENTITY` nếu cần và truyền `--wandb-mode online` để đăng ký checkpoint qua Artifacts.
