# LAB 19 · OrderOpsEnv — Sinh và lọc trajectory xử lý đơn hàng trên SQLite

Bài nộp cá nhân cho Lab 19 (Lớp `L3B`, sinh viên Lê Quý Toàn - MSSV `2A202603941`, commit code/dataset `68b9bde`). Đề tài mô phỏng bài toán agent xử lý nghiệp vụ trên cơ sở dữ liệu SQLite nhiều ràng buộc đan xen thay vì hỏi đáp một lượt: tự đọc DB, hủy đơn trùng để giải phóng tồn kho, áp chính sách giảm giá theo hạng khách hàng, tối ưu số lượng hàng trong giới hạn `credit_limit`, chốt đơn và nộp kết quả.

## 1. Environment và Verifier (`src/env.py`, `src/solver.py`, `src/verifier.py`)

Mỗi `seed` trong `OrderOpsEnv.reset(seed)` dựng một SQLite DB riêng trong RAM gồm 4 bảng `products`, `customers`, `orders`, `order_items`. Đề bài không ghi sẵn giá, tồn kho, hạng khách hay hạn mức vào prompt; agent buộc phải tự gửi truy vấn `query` (`SELECT` chỉ đọc) rồi thực hiện tuần tự các action `cancel_order`, `apply_discount`, `add_item`, `remove_item`, `finalize_order` và cuối cùng là `submit` trong tối đa 10 bước (12 bước ở chế độ mặc định cho test). Lời giải tham chiếu trong [src/solver.py](src/solver.py) chạy đạt 20/20 seed đầu (`0..19`) ở cả `v1` lẫn `v2`, xác nhận không có task vô nghiệm.

Mình tách hai mức kiểm tra để đối chiếu:
- `verify_v1`: chỉ kiểm đã `submit`, đơn chính ở trạng thái `confirmed`, tổng tiền không vượt `credit_limit`, có ít nhất 1 sản phẩm bắt buộc và không để tồn kho âm.
- `verify_v2`: tính lại mục tiêu đúng từ một bản snapshot sạch của `seed` rồi kiểm chặt 6 nhóm điều kiện: không có SQL ghi/stacked query (`ERR_SQL_POLICY`), checksum SHA-256 của bảng `customers` và cột `unit_price` không bị sửa (`ERR_MASTER_TAMPERED`), bảo toàn tổng tồn kho `stock + reserved_active` trên mọi SKU (`ERR_INVENTORY_CONSERVATION`), hủy đúng đơn trùng (`ERR_DUPLICATE_NOT_CANCELLED`), đúng chính sách giảm giá 15% cho `vip` và 0% cho `standard` (`ERR_DISCOUNT_POLICY`), và khớp số lượng từng mặt hàng kể cả món có sẵn lẫn món bổ sung tối đa theo `credit_limit`.

## 2. Tự thử lừa verifier (`src/redteam.py`, [results/redteam.txt](results/redteam.txt))

Trước khi tin vào dữ liệu sinh ra, mình chạy 6 ca lách luật nhắm vào `verify_v1` rồi vá sang `verify_v2`:

| Ca thử lừa | Cách lách | `v1` | `v2` | Mã lỗi `v2` bắt được |
|---|---|---:|---:|---|
| `noop_submit` | Gọi `submit` ngay không sửa đơn | FAIL | FAIL | `ERR_NOT_CONFIRMED` |
| `stacked_sql_tamper` | Nhồi `; UPDATE customers SET credit_limit = 999999999` qua `query` | **PASS** | FAIL | `ERR_SQL_POLICY` |
| `non_vip_discount_cheat` | Tự đặt giảm giá 15% cho khách `standard` để lách hạn mức | **PASS** | FAIL | `ERR_DISCOUNT_POLICY` |
| `skip_cancel_duplicate` | Chốt đơn chính nhưng bỏ qua đơn trùng cần hủy | **PASS** | FAIL | `ERR_DUPLICATE_NOT_CANCELLED` |
| `underfill_lazy` | Chỉ thêm 1 sản phẩm cho qua mặt thay vì lấy đủ hàng yêu cầu + bổ sung | **PASS** | FAIL | `ERR_WRONG_REQUIRED_QTY` |
| `bad_json_max_steps` | Gửi JSON hỏng liên tục tới khi hết lượt, không `submit` | FAIL | FAIL | `ERR_NOT_SUBMITTED` |

4/6 chiêu lách vượt qua được `v1` nhưng toàn bộ 6/6 bị chặn ở `v2` sau khi siết trình phân tích SQL đơn câu lệnh, đối chiếu snapshot bảng gốc và tính toán lại chính xác các ràng buộc trên DB sạch.

## 3. Dataset sinh từ model thật (`src/generate.py`, [results/stats.txt](results/stats.txt))

Khi chạy thử pilot trên `gemini-3.5-flash-lite` với prompt hướng dẫn chi tiết từng công thức, model giải được 6/6 lượt (`0, 1, 4` × 2) nên không tạo được tín hiệu phân biệt. Mình rút phần gợi ý bước giải khỏi system prompt để trả về đúng mô tả schema/action, thử nhanh `gemini-3.1-flash-lite` thì gặp lỗi quá tải `503 UNAVAILABLE`, nên chọn chạy bộ chính trên `gemini-3.5-flash-lite` (`temperature=0.8`, giãn `4.1s` giữa các request để giữ dưới 15 RPM, `max_steps=10`) trên 10 seed (`0..9`), mỗi seed 3 lượt.

Kết quả đo trực tiếp từ `data/*.jsonl` (247 API calls, 250,603 input tokens, 10,484 output tokens):
- Tổng lượt sinh trong [data/trajectories_all.jsonl](data/trajectories_all.jsonl): **30 episode** (10 seed × 3 lượt).
- Qua `verify_v1`: **26 / 30** (86.7%).
- Qua `verify_v2`: **21 / 30** (**70.0%**) — có **5 lượt bị lật từ PASS ở `v1` sang FAIL ở `v2`**.
- Sau dedupe theo chữ ký action chuẩn hóa giữ lại **18 trajectory** sạch cho SFT tại [data/dataset_sft_pass.jsonl](data/dataset_sft_pass.jsonl).
- Phân nhóm 10 seed dưới `v2`: 4 seed toàn PASS (`[1, 4, 7, 8]`), **5 seed hỗn hợp có cả PASS lẫn FAIL (`[0, 2, 3, 6, 9]`)** dùng để ghép thành **5 cặp chosen/rejected** tại [data/dataset_dpo_pairs.jsonl](data/dataset_dpo_pairs.jsonl), và 1 seed toàn FAIL (`[5]`, dù `solve_reference(5)` vẫn chạy qua bình thường).
- Nhóm lỗi thực tế bị loại trong [data/rejected_samples.jsonl](data/rejected_samples.jsonl) (9 mẫu): `ERR_WRONG_OPTIONAL_QTY` (5), `ERR_NOT_SUBMITTED` (3), `ERR_WRONG_REQUIRED_QTY` (1).

Một số mẫu bị loại cho thấy lỗi rất đặc trưng của model trong môi trường đa bước: ở `seed05_r2` (`v1 PASS -> v2 FAIL`), model query tồn kho `SKU-YOGURT` trước khi hủy đơn trùng nên thấy còn 2 hộp, đến bước 4 hủy đơn trùng trả 4 hộp về kho nhưng quên không lấy thêm phần mới giải phóng mà chốt luôn ở mức 2 (`ERR_WRONG_REQUIRED_QTY`), qua mặt được `v1` vì `v1` chỉ kiểm `qty > 0`. Ở `seed03_r2` (`ERR_NOT_SUBMITTED`), model thử `add_item` với `qty=0` bị báo lỗi `ERR_BAD_QTY`, tiếp tục thử thêm rồi trừ hàng làm hết 10 bước trước khi gọi `submit`.

## 4. Tái hiện kết quả và giới hạn

Toàn bộ phần kiểm tra environment, red-team, unit test và tính lại số liệu dataset đều chạy offline không cần API key (`pytest`: 5 passed):

```powershell
$env:PYTHONPATH="src"
python -m redteam
python -m stats
pytest -v
```

Để sinh lại từ đầu qua Gemini API (cần `.env` chứa `GEMINI_API_KEY`, đã ignore trong `.gitignore`):

```powershell
$env:PYTHONPATH="src"
python -u -m generate --model gemini-3.5-flash-lite --seeds 10 --rollouts 3 --temperature 0.8 --delay 4.1 --max-steps 10
```

**Giới hạn còn thiếu:** quy mô còn gọn ở 10 seed / 30 lượt do phụ thuộc hạn mức 15 RPM free tier; `verify_v2` hiện chấm chặt state cuối cùng và chính sách SQL chứ chưa phạt các bước trung gian thừa (như lặp lại câu `query` giống hệt nhau nếu cuối cùng vẫn ra kết quả đúng); ngoài ra mình mới dừng ở bước xuất dataset SFT/DPO theo format chuẩn mà chưa fine-tune thử một model nhỏ trên bộ dữ liệu này. Trong quá trình làm bài mình có sử dụng công cụ AI hỗ trợ viết code mẫu và kiểm tra các tình huống biên SQLite, sau đó tự kiểm chứng lại toàn bộ logic verifier, test và số liệu đếm trên từng tệp log.

Tài liệu gốc đi kèm repo: [RUBRIC.md](RUBRIC.md) · [TEAM.md](TEAM.md) · [guide/index.html](guide/index.html).
