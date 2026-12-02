# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Văn Lâm
- MSSV: 2A202604115
- Link repo và commit code đã chạy: `https://github.com/lam2121/K5-L3B-Track3-Day18-NguyenVanLam-2A202604115-MemorySystems4Agent` (phần CP1–CP4 tại commit `d9e2be2`; phần CP5 bổ sung trên nhánh làm việc hiện tại — cần commit hoàn tất trước khi nộp link LMS).
- Python, hệ điều hành, lệnh cài đặt và chạy:
  - Python `3.12.10`, hệ điều hành Windows (PowerShell).
  - Cài đặt và chạy kiểm chứng:
    ```powershell
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r lab/config/requirements.txt
    python lab/tools/check_frozen.py
    python lab/tools/test_lab.py lab/tests/autograder -q
    python lab/tools/test_lab.py lab/tests/student -q
    python lab/src/benchmark.py
    python lab/tools/test_lab.py -q
    ```

## Thiết kế CP1–CP3

1. **Tách biệt ba lớp bộ nhớ**:
   - **Short-term / Within-session**: `BaselineAgent` (`lab/src/agent_baseline.py`) lưu toàn bộ hội thoại trên RAM trong `self.sessions[thread_id]` (`SessionState`), không đọc/ghi đĩa nên sang `thread_id` mới sẽ quên toàn bộ. `AdvancedAgent` (`lab/src/agent_advanced.py`) lưu ngắn hạn qua `CompactMemoryManager.messages`, chỉ giữ `compact_keep_messages` (mặc định `4`) tin nhắn gần nhất.
   - **Persistent profile (`User.md`)**: `UserProfileStore` (`lab/src/memory_store.py`) lưu hồ sơ bền vững tại `state/profiles/<user>/User.md`, tách theo từng `user_id` và nạp lại được khi khởi tạo instance `AdvancedAgent` mới.
   - **Compact memory**: `CompactMemoryManager` (`lab/src/memory_store.py`) theo dõi tổng token của `summary + messages`; khi vượt `threshold_tokens` (mặc định `600`) và số tin nhắn lớn hơn `keep_messages`, các tin cũ được tóm tắt bởi `summarize_messages` và hợp nhất với `summary` trước đó qua `_merge_summary` để bảo toàn fact cũ qua nhiều lần nén.

2. **Token estimator (`estimate_tokens`)**:
   - Chuẩn hóa khoảng trắng đầu/cuối; trả `0` nếu rỗng và `(len(cleaned) + 3) // 4` nếu có nội dung. Hàm này được dùng thống nhất ở `CompactMemoryManager`, `BaselineAgent` và `AdvancedAgent`.

3. **Định dạng hồ sơ, trích fact, xử lý correction và nhiễu**:
   - `UserProfileStore` hỗ trợ `read_text`, `write_text`, `edit_text` (chỉ thay đúng 1 lần xuất hiện đầu tiên và trả `bool`), `file_size`, `facts()` và `upsert_facts()` ghi dạng Markdown theo các trường `PROFILE_FIELDS`.
   - `extract_profile_updates` dùng `normalize_text`, `split_sentences`, `find_known_locations` trong `lab/src/vi_text.py`; bỏ qua câu hỏi/câu yêu cầu nhắc lại (`_QUESTION_RE`), bỏ qua điều kiện giả định (`_CONDITIONAL_BLOCK_RE`), tách mệnh đề tương phản (`_split_major_clauses`) và lọc mệnh đề phủ định/nhiễu (`_NOISE_OR_NEGATED_RE`: *"không còn"*, *"chỉ là nơi đi họp"*, *"chỉ là câu đùa"*, *"ví dụ cũ"*...).
   - Khi cập nhật qua `merge_profile_facts` và `upsert_facts`, các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được ghi đè bằng giá trị mới sau đính chính; các trường tích lũy (`response_style`, `interests`) được gộp không trùng lặp.

4. **Tách user/thread và bảo vệ đường dẫn**:
   - `UserProfileStore.path_for` chặn ký tự điều hướng (`/`, `\`, `:`, `..`, `\x00`) bằng `ValueError`, giữ tên thư mục sạch cho ID chữ thường ASCII và gắn hash SHA-256 cho ID có chữ hoa/ký tự đặc biệt để tránh đụng độ trên hệ thống file không phân biệt hoa-thường của Windows, đồng thời kiểm tra `.resolve().is_relative_to(root_resolved)`.
   - `AdvancedAgent._scoped_thread_id` gắn phạm vi `(user_id, thread_id)` khi lưu vào `CompactMemoryManager` nên hai user dùng chung một `thread_id` vẫn tách biệt hoàn toàn lịch sử và summary.
   - Luồng `_reply_offline` thực hiện đúng thứ tự: trích fact -> cập nhật `User.md` -> append tin nhắn user -> tính `_estimate_prompt_context_tokens` (`User.md + summary + recent`, không cộng lặp tin nhắn hiện tại) -> sinh `_offline_response` bằng `answer_recall_from_facts` -> append phản hồi assistant -> cộng `thread_tokens` và `thread_prompt_tokens`.

## Hai bảng benchmark CP4

Nguồn log chạy thật: [lab/results/benchmark.txt](../../lab/results/benchmark.txt).

### Standard Benchmark (`conversations.json`: 10 conversations, 101 lượt, 14 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2776 |                   12240 |                    0 |                1 |                     0 |           0 |
| Advanced |              3031 |                   24488 |                    1 |                5 |                   631 |           0 |

### Long-Context Stress Benchmark (`advanced_long_context.json`: 1 conversation, 16 lượt, 3 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2799 |                   22319 |                    0 |                1 |                     0 |           0 |
| Advanced |              2873 |                    9629 |                    1 |                5 |                   490 |          15 |

### Phương pháp đo và công thức

- **Chuẩn hóa recall (`recall_points`)**: chuẩn hóa Unicode NFC và `.casefold()` cả câu trả lời lẫn từng chuỗi kỳ vọng; trả `1.0` nếu đủ toàn bộ `expected_contains`, `0.5` nếu có một phần, `0.0` nếu không có chuỗi nào hoặc `expected` rỗng.
- **Công thức `Response quality` (`heuristic_quality`, thang `0.0–5.0`)**:
  $$\text{quality} = \min\!\left(5.0,\; 3.5 \cdot \frac{\text{hits}}{|\text{expected}|} + s_{\text{substance}} + s_{\text{concise}}\right)$$
  trong đó:
  - Phản hồi rỗng trả `0.0`.
  - Độ phủ fact (`0.0–3.5`): tỷ lệ chuỗi kỳ vọng xuất hiện nhân `3.5`.
  - Nội dung thực chất (`s_substance`, `0.0–1.0`): `+0.5` nếu độ dài $\ge 8$ ký tự; `+0.5` nếu không phải câu từ chối trống (*"không biết"*, *"chưa có thông tin"* khi `hits == 0`).
  - Độ súc tích (`s_concise`, `0.0–0.5`): `+0.5` nếu dài $\le 350$ ký tự, `+0.25` nếu `351–700` ký tự, `0.0` nếu dài hơn.
  - **Giới hạn**: đây chỉ là heuristic bề mặt dựa trên từ khóa và độ dài để kiểm tra offline, **không** phải đánh giá ngữ nghĩa hay chất lượng diễn đạt của LLM thật.
- **Phạm vi cộng chỉ số & state sạch**: `run_agent_benchmark` chạy từng conversation trên một training thread, ngay sau đó hỏi từng câu recall trên **một thread mới riêng biệt**; cộng cả training thread và recall thread vào `Agent tokens only`, `Prompt tokens processed`, `Compactions`, và đo `Memory growth` cho mọi `user_id` trong suite. Trong `main()`, mỗi suite và mỗi agent dùng `tempfile.TemporaryDirectory` kết hợp `dataclasses.replace` để khởi tạo `state_dir` sạch. Chạy `python lab/src/benchmark.py` **2 lần liên tiếp** cho ra hai bộ bảng giống hệt nhau.

## Phân tích và test CP5

1. **Recall qua instance mới**: `BaselineAgent` chỉ giữ lịch sử trên RAM theo `thread_id`, nên khi sang thread recall mới ở cả Standard lẫn Stress đều đạt `Cross-session recall = 0`. `AdvancedAgent` đọc `User.md` từ đĩa qua `UserProfileStore`, nên kể cả khi tạo instance mới và hỏi trên thread mới vẫn đạt `Cross-session recall = 1`.
2. **Tại sao `Advanced` tốn prompt token hơn ở hội thoại ngắn**: Trong suite Standard (mỗi conversation chỉ 10–11 lượt ngắn), `CompactMemoryManager` chưa vượt ngưỡng `600` tokens (`Compactions = 0`), trong khi mọi lượt training và recall đều nạp thêm toàn bộ nội dung `User.md` (`631` bytes) vào prompt, làm `Prompt tokens processed` tăng từ `12240` (Baseline) lên `24488` (Advanced).
3. **Compact thay đổi prompt load thế nào ở thread dài**: Trong Stress benchmark (`16` lượt dài), lịch sử của `Baseline` phình theo cấp số cộng mỗi lượt (`22319` prompt tokens). `Advanced` kích hoạt compact `15` lần, chỉ giữ `4` tin nhắn gần nhất kèm `summary` đã rút gọn, giảm `Prompt tokens processed` xuống `9629` (giảm khoảng `56.9%`) mà vẫn đạt `Cross-session recall = 1`.
4. **Memory growth, rủi ro và giới hạn**:
   - File `User.md` tăng lên `631` bytes (Standard) và `490` bytes (Stress); nếu trích lọc bừa mọi sở thích tạm thời, hồ sơ sẽ phình to và đội chi phí prompt cố định ở mọi phiên sau.
   - Rule heuristic có nguy cơ lưu nhầm fact nếu người dùng dùng cách diễn đạt phủ định/ẩn dụ lạ, hoặc `summary` bị mất chi tiết phụ khi nén liên tiếp nhiều lần (`max_items = 6`).
   - Phép so khớp chuỗi (`NFC + casefold`) chưa tự phát hiện được trường hợp câu trả lời nhắc lại cả fact cũ lẫn fact mới nếu không có test phủ định kèm theo (như các ca kiểm tra correction ở CP3 và student test).
5. **Test cá nhân và bằng chứng**:
   - Đã hoàn thiện 4 test cốt lõi và bổ sung 2 test ngoài dataset trong `lab/tests/student/test_agents.py`: `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall` (dữ liệu mới: Cần Thơ, kỹ sư dữ liệu), `test_compact_reduces_prompt_load_on_long_thread`, `test_correction_and_noise_outside_dataset` (Hải Phòng -> Vũng Tàu, giáo viên, lọc Tokyo/Chủ tịch), `test_user_and_shared_thread_isolation` (hai user dùng chung `thread_id="daily"`).
   - Log đính kèm: [pytest-core.txt](../../lab/results/pytest-core.txt) (`27 passed`), [pytest-student.txt](../../lab/results/pytest-student.txt) (`6 passed`), [benchmark.txt](../../lab/results/benchmark.txt); chạy toàn suite `python lab/tools/test_lab.py -q` đạt `53 passed` và `check_frozen.py` báo `FROZEN OK: 39/39 protected files match`.
6. **Lỗi thực tế đã tìm được và cách sửa**:
   - Khi chạy thử `AdvancedAgent` qua toàn bộ 14 câu recall của `conversations.json`, câu hỏi *"Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình."* kết thúc bằng dấu `.` nên chưa bị `_QUESTION_RE` loại ở bước `extract_profile_updates`, khiến `_INTERESTS_RE` bắt nhầm cụm *"đồ uống yêu thích của mình"* ghi vào trường `interests` trong `User.md`.
   - Đã sửa bằng cách bổ sung nhận diện câu lệnh recall bắt đầu bằng `nhắc lại` (trừ `nhắc lại lần cuối`) hoặc `tóm tắt về mình` vào `_QUESTION_RE` và lọc các cụm phi kỹ thuật trong `_extract_interests_from_clause`; ngoài ra cũng sửa lỗi thiếu `\s+` sau `là` trong `_PROFESSION_RE` (gặp ở câu *"nghề của mình vẫn là backend engineer"*) và bổ sung mẫu `nơi mình đang sống` trong `answer_recall_from_facts`. Sau khi sửa, chạy lại toàn bộ `53 passed` và `17/17` câu recall benchmark đều pass.

## Bonus và tự đánh giá

- **Phần bonus**: Không thực hiện phần bonus (`B1–B3 = 0/10`).
- **Tự chấm phần bắt buộc (`C1–C10`)**:
  - C1 (`5/5`): `estimate_tokens` ổn định, `0` cho chuỗi rỗng, dùng chung giữa các module.
  - C2 (`10/10`): `UserProfileStore` đủ CRUD, `edit_text` thay 1 lần, bảo vệ path và tách user.
  - C3 (`15/15`): `CompactMemoryManager` giữ `recent`, kế thừa fact từ `summary` cũ, giảm prompt load ở luồng dài.
  - C4 (`10/10`): `BaselineAgent` nhớ trong thread, quên sang thread mới, không tạo `User.md`, đếm đúng token.
  - C5 (`15/15`): `AdvancedAgent` nhớ qua instance mới, prompt gồm `User.md + summary + recent`.
  - C6 (`10/10`): Correction thay thế fact cũ, bỏ qua câu hỏi/nơi đi họp/câu đùa, tách biệt user kể cả khi trùng `thread_id`.
  - C7 (`10/10`): Đủ 6 chỉ số benchmark, công thức quality `0–5` và recall NFC/casefold rõ ràng.
  - C8 (`10/10`): Giao thức benchmark đúng thứ tự, fresh recall thread riêng cho từng câu, state sạch lặp lại được.
  - C9 (`5/5`): 6 test cá nhân trong `test_agents.py` (4 cốt lõi + 2 ngoài dataset) có assertion thật và đều pass.
  - C10 (`10/10`): Báo cáo đúng quy cách, đầy đủ log thật từ chương trình.
  - **Tổng tự đánh giá**: **100/100** (bắt buộc), **0/10** (bonus).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: Sử dụng trợ lý AI tích hợp trong IDE (Antigravity) để giải thích yêu cầu từng checkpoint, đề xuất cấu trúc regex tách fact tiếng Việt, hoàn thiện các module trong `lab/src/`, viết `lab/tests/student/test_agents.py`, và rà soát trình bày báo cáo.
- **Cách tự kiểm chứng**: Tự kiểm tra trực tiếp trên máy qua `python lab/tools/check_frozen.py`, chạy từng nhóm marker `cp1`–`cp4`, kiểm tra toàn bộ `User.md` sinh ra khi chạy qua 2 bộ dữ liệu, chạy `benchmark.py` hai lần để đối chiếu tính lặp lại, và chạy toàn suite `test_lab.py -q`.
- **Tài liệu tham khảo**: `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, `lab/src/vi_text.py`.
- **Khó khăn và quyết định thiết kế**: Thử thách lớn nhất là trích xuất fact tiếng Việt theo quy tắc nhưng vẫn tách được mệnh đề đúng khi một câu vừa chứa phần đính chính/nhiễu vừa chứa khẳng định mới (như *"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer."*), cũng như giữ được fact cũ (`Ngọc An`) qua nhiều lần nén mà không làm `summary` phình to. Quyết định tách mệnh đề trước khi lọc nhiễu và duy trì dòng `Facts:` tách biệt khỏi danh sách bullet giới hạn `max_items` giúp đạt cả hai mục tiêu trong mô phỏng offline.
