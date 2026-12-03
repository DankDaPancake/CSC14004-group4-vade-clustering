# Đặc tả mô hình VaDE và hàm mục tiêu ELBO (VADE-02)

Tài liệu đặc tả chi tiết mô hình **Variational Deep Embedding (VaDE)** đối chiếu trực tiếp với §3.1–3.3 và §4.2 của bài báo gốc *Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering* ([Jiang et al., IJCAI 2017](../paper/VaDE_IJCAI2017.pdf)), kèm bảng kích thước tensor, quy trình huấn luyện 3 giai đoạn, các lưu ý ổn định số học khi cài đặt bằng PyTorch và tiêu chí kiểm tra cho lượt chạy đầu tiên.

---

## 1. Kiến trúc tổng thể và luồng dữ liệu

VaDE kết hợp **Gaussian Mixture Model (GMM)** làm phân phối tiên nghiệm (prior) trong không gian ẩn với **Variational Autoencoder (VAE)** để học đồng thời biểu diễn ẩn $z$ và gán cụm $c$:

```text
                        [Nhánh suy luận — Inference / Encoder]
  x (B × 784) ──► Linear(784→500) + ReLU ──► Linear(500→500) + ReLU ──► Linear(500→2000) + ReLU
                                                                                 │
                                                        ┌────────────────────────┴────────────────────────┐
                                                        ▼                                                 ▼
                                                μ̃ = W_μ h + b_μ                                  log σ̃² = W_σ h + b_σ
                                                  (B × 10)                                            (B × 10)
                                                        │                                                 │
                                                        └──────────────► Reparameterization ◄─────────────┘
                                                                          z = μ̃ + σ̃ ⊙ ε
                                                                          (B × 10), ε ~ N(0, I)
                                                                                   │
                                      ┌────────────────────────────────────────────┴──────────────────────────────────────────┐
                                      ▼                                                                                       ▼
             [Nhánh phân cụm — MoG Prior {π, μ_c, σ_c²}]                                      [Nhánh sinh — Generative / Decoder]
             Tính log p(c) + log p(z | c) cho c = 1..K                                        z (B × 10) ──► Linear(10→2000) + ReLU
             γ_c = q(c | x) = p(c | z) = softmax_c(log p(c) + log p(z|c))                                ──► Linear(2000→500) + ReLU
             Đầu ra: γ (B × K), mỗi hàng có tổng = 1                                                     ──► Linear(500→500) + ReLU
             Nhãn cụm: ĉ = argmax_c γ_c (B,)                                                             ──► Linear(500→784) + Sigmoid
                                                                                                         Đầu ra: μ_x (B × 784) ∈ (0, 1)
```

---

## 2. Bảng ký hiệu và kích thước tensor (cho batch $B$ ảnh MNIST)

| Ký hiệu | Ý nghĩa | Tham số học / Biến | Kích thước (MNIST, $D=784, J=10$) |
| --- | --- | --- | --- |
| $B$ | Kích thước mini-batch | Cấu hình (`100`) | scalar |
| $D$ | Số chiều dữ liệu đầu vào | Cố định (`784`) | scalar |
| $J$ | Số chiều không gian ẩn (latent) | Cố định (`10`) | scalar |
| $K$ | Số cụm | Cấu hình (`10`; hoặc `7, 14`) | scalar |
| $x$ | Batch ảnh đầu vào đã chuẩn hóa về $[0, 1]$ | Đầu vào | $B \times 784$ |
| $g(x; \phi)$ | Mạng Encoder (`784-500-500-2000-10`) | Tham số $\phi$ | — |
| $\tilde{\mu}, \log \tilde{\sigma}^2$ | Trung bình và log-phương sai của $q(z \mid x)$ | Đầu ra encoder | $B \times 10$ |
| $z$ | Vector ẩn lấy mẫu qua reparameterization trick | $z = \tilde{\mu} + \tilde{\sigma} \odot \epsilon$ | $B \times 10$ |
| $f(z; \theta)$ | Mạng Decoder (`10-2000-500-500-784`) | Tham số $\theta$ | — |
| $\mu_x$ | Kỳ vọng tái tạo ảnh cho Bernoulli likelihood | Đầu ra decoder (Sigmoid) | $B \times 784$ |
| $\pi$ | Trọng số tiên nghiệm của $K$ cụm ($\sum_c \pi_c = 1, \pi_c > 0$) | Tham số prior (tham số hóa qua logits + Softmax) | $K$ |
| $\mu_c$ | Vector tâm cụm của $K$ thành phần Gaussian | Tham số prior | $K \times 10$ |
| $\log \sigma_c^2$ | Log-phương sai đường chéo của $K$ thành phần Gaussian | Tham số prior | $K \times 10$ |
| $\gamma$ | Ma trận trách nhiệm cụm $\gamma_{n,c} \triangleq q(c \mid x_n) \approx p(c \mid z_n)$ | Suy luận | $B \times K$ |

---

## 3. Mô hình sinh và suy luận biến phân

### 3.1. Quá trình sinh dữ liệu (Paper §3.1, Eqs. 1–6)

Với ảnh MNIST (mô hình hóa bằng phân phối **Bernoulli đa biến** theo §4.2):

1. Chọn cụm $c \sim \text{Cat}(\pi)$, tức $p(c) = \pi_c$.
2. Lấy mẫu vector ẩn $z \sim \mathcal{N}(\mu_c, \operatorname{diag}(\sigma_c^2))$.
3. Giải mã $\mu_x = f(z; \theta) \in (0, 1)^D$ rồi sinh $x \sim \text{Ber}(\mu_x)$.

Phân tích xác suất đồng thời (Eq. 3):
$$p(x, z, c) = p(x \mid z)\,p(z \mid c)\,p(c)$$

*(Với dữ liệu liên tục giá trị thực, decoder dự đoán $[\mu_x; \log \sigma_x^2]$ và dùng $p(x \mid z) = \mathcal{N}(x \mid \mu_x, \sigma_x^2 I)$. Trên MNIST và Fashion-MNIST đều có pixel chuẩn hóa về $[0, 1]$, nhóm dùng Bernoulli decoder như paper.)*

### 3.2. Phân tích biến phân và công thức ELBO dạng đóng (Paper §3.2, Eqs. 7–14)

Dùng xấp xỉ mean-field $q(z, c \mid x) = q(z \mid x)\,q(c \mid x)$ với $q(z \mid x) = \mathcal{N}(z; \tilde{\mu}, \operatorname{diag}(\tilde{\sigma}^2))$:
$$\log p(x) \ge \mathcal{L}_{\text{ELBO}}(x) = \mathbb{E}_{q(z, c \mid x)}\!\left[\log p(x \mid z) + \log p(z \mid c) + \log p(c) - \log q(z \mid x) - \log q(c \mid x)\right]$$

Khai triển dạng đóng với ước lượng SGVB ($L$ mẫu Monte Carlo, thường đặt $L = 1$ mỗi bước mini-batch) cho trường hợp Bernoulli (Eq. 12):

$$\begin{aligned}
\mathcal{L}_{\text{ELBO}}(x) &= \underbrace{\frac{1}{L}\sum_{l=1}^{L}\sum_{i=1}^{D}\Big[x_i \log \mu_{x|i}^{(l)} + (1 - x_i)\log(1 - \mu_{x|i}^{(l)})\Big]}_{\text{(1) Reconstruction log-likelihood } \mathbb{E}[\log p(x \mid z)]} \\
&\quad \underbrace{- \frac{1}{2}\sum_{c=1}^{K}\gamma_c \sum_{j=1}^{J}\left(\log \sigma_{c|j}^2 + \frac{\tilde{\sigma}_{|j}^2}{\sigma_{c|j}^2} + \frac{(\tilde{\mu}_{|j} - \mu_{c|j})^2}{\sigma_{c|j}^2}\right)}_{\text{(2) Kỳ vọng } \mathbb{E}_{q}[\log p(z \mid c)] \text{ (đã triệt tiêu } -\frac{J}{2}\log 2\pi\text{)}} \\
&\quad + \underbrace{\sum_{c=1}^{K}\gamma_c \log\frac{\pi_c}{\gamma_c}}_{\text{(3) } \mathbb{E}[\log p(c) - \log q(c \mid x)]}
+ \underbrace{\frac{1}{2}\sum_{j=1}^{J}\left(1 + \log \tilde{\sigma}_{|j}^2\right)}_{\text{(4) Entropy } H(q(z \mid x)) \text{ (đã triệt tiêu } +\frac{J}{2}\log 2\pi\text{)}}
\end{aligned}$$

Hàm mất mát cực tiểu hóa trong PyTorch trên mỗi batch $B$ là trung bình của $-\mathcal{L}_{\text{ELBO}}(x_n)$:
$$\mathcal{J}(\theta, \phi, \pi, \mu, \sigma^2) = -\frac{1}{B}\sum_{n=1}^{B} \mathcal{L}_{\text{ELBO}}(x_n)$$

### 3.3. Tính trách nhiệm cụm $\gamma_c = q(c \mid x)$ (Paper §3.2, Eqs. 15–16)

Viết lại ELBO theo Eq. 15 cho thấy:
$$\mathcal{L}_{\text{ELBO}}(x) = \int_z q(z \mid x)\log\frac{p(x \mid z)p(z)}{q(z \mid x)}\,dz - \int_z q(z \mid x)\,D_{\text{KL}}\!\big(q(c \mid x)\,\|\,p(c \mid z)\big)\,dz$$

Để cực đại hóa ELBO theo $q(c \mid x)$, ta cần triệt tiêu số hạng KL thứ hai, dẫn tới Eq. 16:
$$\gamma_c = q(c \mid x) = p(c \mid z) = \frac{p(c)\,p(z \mid c)}{\sum_{c'=1}^{K} p(c')\,p(z \mid c')}$$

trong đó:
$$\log p(z \mid c) = -\frac{1}{2}\sum_{j=1}^{J}\left(\log(2\pi) + \log \sigma_{c|j}^2 + \frac{(z_j - \mu_{c|j})^2}{\sigma_{c|j}^2}\right)$$

- **Trong huấn luyện** (Footnote 3 của paper): lấy mẫu $z^{(1)} \sim q(z \mid x)$ bằng reparameterization trick rồi tính $\gamma_c = \operatorname{softmax}_c\big(\log \pi_c + \log p(z^{(1)} \mid c)\big)$ trong miền log (log-sum-exp).
- **Khi suy luận / đánh giá**: dùng trực tiếp $z = \tilde{\mu}$ (xác định, không cộng nhiễu $\epsilon$) để tính $\gamma_c = p(c \mid \tilde{\mu})$ và gán cụm $\hat{c} = \arg\max_c \gamma_c$, đảm bảo kết quả đánh giá tái lập 100%.

---

## 4. Quy trình huấn luyện 3 giai đoạn (Paper §4.2)

Paper chỉ ra nếu khởi tạo ngẫu nhiên ngay từ đầu, số hạng tái tạo ban đầu yếu có thể kéo VaDE vào cực tiểu cục bộ xấu (cluster/posterior collapse). Do đó huấn luyện luôn đi qua 3 bước:

1. **Bước 1 — Pretrain Autoencoder:**
   - Huấn luyện Autoencoder đối xứng `784 → 500 → 500 → 2000 → 10 → 2000 → 500 → 500 → 784` (lớp cuối Sigmoid).
   - Chép trọng số encoder vào nhánh sinh $\tilde{\mu}$ của VaDE và trọng số decoder vào $f(z; \theta)$. Đầu $\log \tilde{\sigma}^2$ khởi tạo nhỏ (ví dụ gần 0 hoặc theo khởi tạo mặc định nhỏ) để tránh bùng nổ phương sai ở những bước đầu.
   - *(Ghi chú khác biệt với paper: paper dùng Stacked Auto-Encoder pretraining kiểu DEC; nhóm cài Autoencoder end-to-end cùng kiến trúc và sẽ ghi rõ điểm này khi phân tích sai lệch.)*
2. **Bước 2 — Khởi tạo GMM trên không gian ẩn:**
   - Đưa toàn bộ tập dữ liệu qua encoder đã pretrain để thu embedding $Z \in \mathbb{R}^{N \times 10}$.
   - Fit `GaussianMixture(n_components=K, covariance_type='diag', n_init=20)` lên $Z$.
   - Khởi tạo tham số prior của VaDE: $\pi_{\text{logits}} \leftarrow \log(\text{weights\_} + \varepsilon)$, $\mu_c \leftarrow \text{means\_}$, $\log \sigma_c^2 \leftarrow \log(\text{covariances\_} + \varepsilon)$.
3. **Bước 3 — Tối ưu chung VaDE bằng ELBO:**
   - Tối ưu đồng thời $\{\theta, \phi, \pi_{\text{logits}}, \mu_c, \log \sigma_c^2\}$ bằng Adam (`lr = 2e-3`, `batch_size = 100`, `StepLR(step_size=10, gamma=0.9)`).

---

## 5. Lưu ý ổn định số học khi cài đặt PyTorch

1. **Tổng theo chiều $D$ và $J$, KHÔNG chia trung bình theo $D$:** Số hạng tái tạo phải dùng `F.binary_cross_entropy(mu_x, x, reduction="none").sum(dim=1)` (tổng trên 784 pixel), cùng thang đo với tổng trên $J = 10$ chiều của KL. Nếu dùng `reduction="mean"`, số hạng KL mạnh gấp 784 lần và làm sụp đổ cụm ngay lập tức.
2. **Tham số hóa $\pi$ hợp lệ trên đơn hình xác suất:** Lưu tham số tự do `pi_logits` $\in \mathbb{R}^K$ và luôn tính $\log \pi = \operatorname{log\_softmax}(\text{pi\_logits})$ để đảm bảo $\pi_c > 0$ và $\sum_c \pi_c = 1$ ở mọi bước cập nhật gradient.
3. **Chặn biên log-phương sai và $\gamma_c$:**
   - Kẹp $\log \tilde{\sigma}^2$ và $\log \sigma_c^2$ trong khoảng an toàn (ví dụ `[-10.0, 10.0]`) để tránh tràn `exp()` hoặc chia cho 0.
   - Kẹp $\mu_x$ trong `[1e-6, 1 - 1e-6]` khi tính BCE (hoặc dùng `binary_cross_entropy_with_logits` nếu giữ logit trước Sigmoid).
   - Tính $\gamma_c$ bằng `torch.softmax(log_p_c_z, dim=1)` và thêm $\varepsilon = 10^{-10}$ trong $\log(\gamma_c + \varepsilon)$ để tránh `0 * log(0) = NaN`.
4. **Phân biệt rõ phần từ paper vs phần nhóm chọn:**
   - Từ paper: kiến trúc `D-500-500-2000-10`, Adam `lr=0.002`, `batch=100`, decay `0.9` mỗi 10 epoch, Bernoulli decoder cho MNIST, công thức Eqs. 12 và 16.
   - Nhóm tự chọn (ghi rõ trong báo cáo): ReLU cho lớp ẩn (theo DEC), tham số hóa `pi_logits` qua Softmax, kẹp log-variance, AE pretraining end-to-end, và đánh giá bằng $z = \tilde{\mu}$.

---

## 6. Độ phức tạp thời gian và bộ nhớ (Bản nháp cho phần Phương pháp)

Ký hiệu $N$ là số mẫu, $B$ là batch size, $E$ là số epoch, $P$ là tổng số tham số mạng encoder + decoder ($P \approx 2 \times (784 \cdot 500 + 500 \cdot 500 + 500 \cdot 2000 + 2000 \cdot 10) \approx 3{,}32 \times 10^6$ tham số cho MNIST).

- **Thời gian huấn luyện mỗi epoch:**
  - Lan truyền thuận/ngược encoder + decoder: $\mathcal{O}(N \cdot P_{\text{MAC}})$ với $P_{\text{MAC}} = \mathcal{O}(DH_1 + H_1 H_2 + H_2 H_3 + H_3 J)$.
  - Tính phân phối GMM và ELBO (phương sai đường chéo): $\mathcal{O}(N \cdot K \cdot J)$ — rất nhỏ so với mạng neural vì $K = 10, J = 10$.
  - Khởi tạo GMM (chạy 1 lần sau pretrain): $\mathcal{O}(T_{\text{EM}} \cdot N \cdot K \cdot J)$.
  - Tổng cộng tuyến tính theo $N$ — khác với phân cụm phổ (như SC/LDMGI) đòi hỏi $\mathcal{O}(N^2)$ đến $\mathcal{O}(N^3)$.
- **Bộ nhớ (VRAM/RAM):**
  - Tham số mô hình + trạng thái Adam (2 moment): $\mathcal{O}(P + K J)$ ($\approx 40\text{–}60\text{ MB}$ với `float32`, rất thoải mái trên RTX 3050 Ti 4 GB).
  - Kích hoạt theo mini-batch: $\mathcal{O}(B \cdot (D + H_1 + H_2 + H_3 + K J))$.

---

## 7. Tiêu chí kiểm tra cho lượt chạy VaDE đầu tiên (Gate vào Phase 2)

Trước khi chạy benchmark 70.000 ảnh, bản cài đặt `VADE-06` phải vượt qua toàn bộ 5 kiểm tra trên cấu hình smoke test (`2.000` ảnh, `B = 100`, `K = 10`):

1. **Kích thước tensor:** `x` là `(B, 784)`, `z_mu` và `z_logvar` là `(B, 10)`, `x_recon` là `(B, 784)`, `gamma` là `(B, K)`.
2. **Miền giá trị hợp lệ:** `x_recon` nằm trong `[0, 1]`; không có `NaN` hay `Inf` trong ELBO, reconstruction term, KL term và gradient.
3. **Chuẩn hóa xác suất cụm:** Mọi phần tử của `gamma` $\ge 0$ và `torch.allclose(gamma.sum(dim=1), torch.ones(B), atol=1e-5)` đúng trên mọi batch.
4. **Tín hiệu học hợp lệ:** Loss pretrain giảm sau 2 epoch; sau khi khởi tạo GMM, số cụm có mẫu (`active_clusters`) $> 1$ và ELBO trên VaDE tăng (loss giảm) qua các bước cập nhật đầu tiên.
5. **Tái lập checkpoint:** Lưu checkpoint, nạp lại trên thực thể mô hình mới và xác nhận `predict(x)` cho nhãn cụm giống hệt 100%.
