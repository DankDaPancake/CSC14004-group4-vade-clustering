# Marimo Notebooks

Mỗi thực nghiệm có một notebook [marimo](https://marimo.io/) riêng và phải chạy sạch với **Run All**:

1. `01_mnist_benchmark.py` — Tái hiện Bảng 2 trên MNIST (`K=10`, VaDE vs GMM / AE+GMM / VAE+GMM) — *Tiến (TV2)*
2. `02_mnist_cluster_count.py` — Tái hiện Hình 6 trên MNIST (`K=7, 10, 14`) — *Hiếu (TV3)*
3. `03_gmm_init_ablation.py` — Ablation khởi tạo tâm cụm (GMM vs ngẫu nhiên) — *Đăng (TV1)*
4. `04_fashion_mnist.py` — Thực nghiệm dữ liệu mới Fashion-MNIST (`K=10`) — *Hiếu (TV3)*
