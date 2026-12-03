# Unit & Sanity Tests

Chạy toàn bộ kiểm thử bằng:

```bash
uv run pytest
```

- Kiểm thử tính bất biến của ACC (Hungarian matching) khi hoán vị ID cụm (`#4` — Tiến).
- Kiểm thử 5 tiêu chí sanity check cho VaDE: kích thước tensor, miền giá trị, chuẩn hóa tổng xác suất cụm `gamma.sum(dim=1) == 1`, ELBO hữu hạn và tái lập checkpoint (`#6` — Đăng).
