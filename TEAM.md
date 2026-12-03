# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `LeQuyToan`
- Lớp: `L3B`
- Nơi nộp: https://github.com/ToanLee5433/K5-L3B-Track3-DAY19-LeQuyToan-2A202603941-SyntheticDatasetLab
- Task nhóm chọn: `OrderOpsEnv` (xử lý điều chỉnh đơn hàng, hủy đơn trùng và tối ưu số lượng trong giới hạn tồn kho + `credit_limit` trên SQLite)

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Lê Quý Toàn | 2A202603941 | Toàn bộ (Environment, Verifier, Red-team, Dataset, README) |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## LeQuyToan-2A202603941

### Phần việc phụ trách

Mình làm cá nhân toàn bộ bài lab, gồm cả hai phần:
- Phần 1 (environment, solver tham chiếu, verifier v1/v2, red-team và unit test): `src/env.py`, `src/solver.py`, `src/verifier.py`, `src/redteam.py`, `tests/test_env_and_verifier.py`.
- Phần 2 (sinh trajectory qua Gemini, lọc SFT/DPO, ghi mẫu bị loại và script tính lại số liệu): `src/generate.py`, `src/stats.py`, `data/*.jsonl`, `results/*.txt`, `README.md`.

### Đóng góp cụ thể

Mình dựng môi trường `OrderOpsEnv` dùng SQLite bộ nhớ (`products`, `customers`, `orders`, `order_items`) với đủ 4 hàm chuẩn `reset(seed)`, `available_actions()`, `step(action)`, `verify`. Ở mỗi `seed`, agent phải tự truy vấn SQL (`SELECT` chỉ đọc) để nắm tồn kho, đơn giá, hạng khách (`vip` hay `standard`), hạn mức tín dụng và đơn trùng cần hủy trước khi tính số lượng hàng bắt buộc và hàng bổ sung tối đa sao cho không âm kho, không vượt hạn mức và giữ đúng mặt hàng có sẵn trong đơn. Lời giải tham chiếu (`src/solver.py`) vượt qua 20/20 seed (`0..19`) trong tối đa 9 bước.

Về verifier và red-team, mình giữ lại bản `verify_v1` đơn giản (chỉ kiểm đơn `confirmed`, tổng không vượt hạn mức, có ít nhất 1 món bắt buộc và kho không âm) rồi thử 6 ca lách luật trên đó. Bốn ca đã qua mặt được `v1`: chèn `; UPDATE customers ...` qua `query`, tự áp giảm giá 15% cho khách `standard`, bỏ quên không hủy đơn trùng, và chỉ thêm đúng 1 món cho có lệ. Bản `verify_v2` vá lại bằng cách khóa stacked SQL chỉ đọc, kiểm tra SHA-256 các cột bảng gốc (`customers`, `products.unit_price`), đối chiếu bất biến bảo toàn tổng tồn kho trước/sau giữa kho và các đơn chưa hủy, đồng thời kiểm đúng số lượng tối đa tính lại từ snapshot sạch của `seed`. Sau đó mình chạy chấm lại toàn bộ pool 30 trajectory thật sinh từ `gemini-3.5-flash-lite` (`10` seed × `3` lượt, `temperature=0.8`): có 26 lượt qua `v1`, nhưng xuống `v2` chỉ còn 21 lượt đạt (tỉ lệ pass `70.0%`), tức 5 lượt thật đã bị lật từ PASS sang FAIL. Sau dedupe theo chữ ký action chuẩn hóa giữ lại 18 trajectory sạch cho SFT (`data/dataset_sft_pass.jsonl`), 5 seed có cả PASS lẫn FAIL tạo thành 5 cặp DPO (`data/dataset_dpo_pairs.jsonl`), và 9 lượt bị loại được lưu kèm mã lỗi tại `data/rejected_samples.jsonl`.

Trong quá trình làm, mình có dùng công cụ AI hỗ trợ viết khung script sinh dữ liệu và rà các trường hợp biên SQLite; toàn bộ quy tắc kiểm tra trong `verifier.py`, ca red-team, dữ liệu chạy thật và báo cáo đều do mình tự chạy và kiểm chứng lại.

### Bằng chứng

- Commit code và dataset: `68b9bde` trên repo cá nhân (tại `src/`, `tests/`, `data/`, `results/`).
- Log kiểm chứng có sẵn: `results/redteam.txt`, `results/stats.txt`, `data/rejected_samples.jsonl`.
- Lệnh chạy lại kiểm tra offline và tính lại toàn bộ số liệu không cần API key:
  ```powershell
  $env:PYTHONPATH="src"
  python -m redteam
  python -m stats
  pytest -v
  ```
- Phần chưa chạy: chưa dùng tập SFT/DPO sinh ra để fine-tune thử một model nhỏ do giới hạn thời gian trong buổi (đúng phạm vi lab dừng ở dataset).
