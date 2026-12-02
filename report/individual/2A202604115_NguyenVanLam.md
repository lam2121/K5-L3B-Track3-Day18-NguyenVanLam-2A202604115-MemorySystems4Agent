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
   - Đã hoàn thiện 4 test cốt lõi và bổ sung 2 test ngoài dataset trong `lab/tests/student/test_agents.py`: `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall` (dữ liệu mới: Cần Thơ, kỹ sư dữ liệu), `test_compact_reduces_prompt_load_on_long_thread`, `test_correction_and_noise_outside_dataset` (Hải Phòng -> Vũng Tàu, giáo viên, lọc Tokyo/Chủ tịch), `test_user_and_shared_thread_isolation` (hai user dùng chung `thread_id="daily"`), cùng 5 test bonus B1/B2/B3 trong `lab/tests/student/test_bonus.py`.
   - Log đính kèm: [pytest-core.txt](../../lab/results/pytest-core.txt) (`27 passed`), [pytest-student.txt](../../lab/results/pytest-student.txt) (`11 passed`), [benchmark.txt](../../lab/results/benchmark.txt), [bonus-ablation.txt](../../lab/results/bonus-ablation.txt), [live-comparison.txt](../../lab/results/live-comparison.txt) (đã kiểm tra không chứa secret/API key); chạy toàn suite `python lab/tools/test_lab.py -q` đạt `58 passed` và `check_frozen.py` báo `FROZEN OK: 39/39 protected files match`.
6. **Lỗi thực tế đã tìm được và cách sửa**:
   - Khi chạy thử `AdvancedAgent` offline qua 14 câu recall của `conversations.json`, câu hỏi *"Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình."* kết thúc bằng dấu `.` nên chưa bị `_QUESTION_RE` loại, khiến `_INTERESTS_RE` bắt nhầm cụm *"đồ uống yêu thích của mình"* vào `User.md`; đã sửa bằng mở rộng `_QUESTION_RE` và lọc cụm phi kỹ thuật trong `_extract_interests_from_clause`.
   - Khi chạy thử chế độ live thật với Gemini (`langchain-google-genai 4.5.4`), gặp hai lỗi thực tế: (1) `langchain_google_genai` đọc `tool.args_schema` thay vì `tool.tool_call_schema` gây lỗi JSON schema với `ToolRuntime` — đã sửa bằng `langgraph.runtime.get_runtime(AgentContext)` trong thân tool; (2) khi Gemini gọi nhiều tool `upsert_user_fact` song song qua `ThreadPoolExecutor` của `ToolNode`, `UserProfileStore.path_for` trên Windows gặp race condition `ValueError` — đã thêm `threading.RLock()` bảo vệ toàn bộ CRUD trong `UserProfileStore` và `invoke_live_with_retry` cho lỗi `503`/`429`. Sau khi sửa, chạy lại `40` luồng song song, `58/58` test và live benchmark đều pass.

## Bonus và tự đánh giá

Đã triển khai **đầy đủ cả 3 phần bonus (`B1`, `B2`, `B3`)** (chế độ core vẫn chạy 100% offline không cần API key). Log đối chứng offline B1/B2 lưu tại [bonus-ablation.txt](../../lab/results/bonus-ablation.txt) và log chạy live thật (đã kiểm tra không chứa secret) lưu tại [live-comparison.txt](../../lab/results/live-comparison.txt).

1. **B1 — Confidence threshold (`+3`)**:
   - **Cơ chế**: `extract_profile_updates_with_confidence` gán điểm tin cậy trong `[0.0, 1.0]` (`0.90–0.95` cho khẳng định/đính chính rõ ràng; `0.45` cho câu suy đoán/lưỡng lự có *"có lẽ"*, *"hình như"*, *"đang cân nhắc"*, *"tạm thời ở/sống/làm"*). `AdvancedAgent._extract_confident_updates` chỉ ghi vào `User.md` khi `confidence >= config.confidence_threshold` (mặc định `0.7`).
   - **Đối chứng trước/sau** (`test_b1_confidence_threshold_blocks_low_confidence_overwrite` và `benchmark.py --bonus`):

     | Cấu hình | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) |
     |----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|
     | `Adv (threshold=0.0)` | 168 | 451 | 0.500 | 2.67 | 183 |
     | `Adv (threshold=0.7)` | 175 | 429 | 1.000 | 5.00 | 179 |

     Khi `threshold=0.0`, câu lưỡng lự (*"Có lẽ mình chuyển sang sống ở Đà Lạt"*, *"Mình đang cân nhắc làm product manager"*) ghi đè fact thật làm recall giảm còn `0.5`; bật `threshold=0.7` lọc sạch nhiễu tin cậy thấp và giữ `recall = 1.0`.

2. **B2 — Memory decay có kiểm soát (`+3`)**:
   - **Cơ chế**: `UserProfileStore` lưu bước logic và tần suất củng cố trong `User.meta.json` (`advance_decay_step`, `record_fact_observations`). Công thức cường độ nhớ kết hợp **thời gian** (`age = current_step - last_seen`) và **tần suất** (`count`):
     $$\text{strength}(f, t) = 0.5^{\,\frac{\text{age}}{\text{half\_life} \cdot (1 + 0.5 \cdot (\text{count} - 1))}}$$
     Fact có `strength < min_strength` (`0.35`) bị cắt khỏi `User.md` qua `apply_decay`.
   - **Đối chứng trên suite Standard** (`benchmark.py --bonus`) và test thời gian/tần suất (`test_b2_memory_decay_time_and_frequency_effects`):

     | Cấu hình | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) |
     |----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|
     | `Adv (no decay)` | 3031 | 24488 | 1.000 | 5.00 | 631 |
     | `Adv (half_life=18)` | 3035 | 23417 | 0.857 | 4.59 | 516 |
     | `Adv (half_life=8)` | 2991 | 20055 | 0.714 | 3.99 | 293 |

   - **Tác động và rủi ro**: Decay giúp giảm kích thước `User.md` (`631 → 293` bytes) và giảm prompt token (`24488 → 20055`), đồng thời fact được nhắc lại nhiều lần tồn tại lâu hơn fact chỉ nói một lần. Tuy nhiên, rủi ro trực tiếp là **quên mất các fact ít được lặp lại nhưng vẫn còn đúng** (ví dụ món ăn hoặc thú cưng chỉ nhắc 1–2 lần), kéo `Cross-session recall` giảm từ `1.000` xuống `0.857` (`half_life=18`) và `0.714` (`half_life=8`).

3. **B3 — Live mode (`+4`)**:
   - **Kiến trúc code**: Cả `BaselineAgent._maybe_build_langchain_agent` và `AdvancedAgent._maybe_build_langchain_agent` dùng `build_chat_model(self.config.model)` (hỗ trợ 6 provider), `InMemorySaver`, import lazy chỉ khi `not force_offline and config.live_mode`. `AdvancedAgent` gắn thêm 4 tool thao tác `User.md` (`read_user_profile`, `write_user_profile`, `edit_user_profile`, `upsert_user_fact` đọc context qua `langgraph.runtime.get_runtime(AgentContext)`), `@dynamic_prompt` nạp `User.md`, `SummarizationMiddleware` nén ngữ cảnh dài, và `invoke_live_with_retry` xử lý lỗi tạm thời `503`/`429`.
   - **Kết quả chạy thật với Gemini** (`python lab/src/benchmark.py --live --live-convs 1`, `provider=gemini`, `model=gemini-3.5-flash-lite`, log tại [live-comparison.txt](../../lab/results/live-comparison.txt)):

     | Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
     |-------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
     | Offline Baseline | 222 | 1002 | 0 | 1 | 0 | 0 |
     | Offline Advanced | 219 | 1530 | 1 | 5 | 300 | 0 |
     | Live Baseline | 742 | 3329 | 0 | 1 | 0 | 0 |
     | Live Advanced | 1223 | 15049 | 1 | 5 | 487 | 7 |

   - **So sánh Offline vs Live & Chi phí/Rủi ro**:
     - Cả offline và live đều chứng minh cùng kết luận kiến trúc: `Baseline` quên khi qua thread mới (`recall = 0`), còn `Advanced` nhớ đúng sang thread mới (`recall = 1`, `quality = 5`).
     - Ở chế độ live, `Live Advanced` tiêu tốn `15049` prompt tokens thật (gấp ~`9.8×` so với `1530` ở offline) vì mỗi lượt phải gửi kèm system prompt, schema của 4 tool, các vòng lặp tool-call (`upsert_user_fact` tạo hồ sơ `487` bytes) và `SummarizationMiddleware` kích hoạt `7` lần khi vượt ngưỡng `600` tokens.
     - **Chi phí và rủi ro**: chạy live phát sinh chi phí API theo token, độ trễ mạng, lỗi quá tải `503 UNAVAILABLE` / rate-limit `429`, đầu ra không xác định hoàn toàn giữa các lần chạy, nguy cơ tool call song song race condition (đã khắc phục bằng `RLock`), và rủi ro lộ secret/dữ liệu cá nhân nếu gửi thông tin thật hoặc commit `.env`.

- **Tự chấm phần bắt buộc (`C1–C10`)**:
  - C1 (`5/5`), C2 (`10/10`), C3 (`15/15`), C4 (`10/10`), C5 (`15/15`), C6 (`10/10`), C7 (`10/10`), C8 (`10/10`), C9 (`5/5`), C10 (`10/10`).
  - **Tổng bắt buộc**: **100/100**.
- **Tổng bonus tự đánh giá**: **10/10** (`B1: +3/3`, `B2: +3/3`, `B3: +4/4`).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: Sử dụng trợ lý AI tích hợp trong IDE (Antigravity) để giải thích yêu cầu từng checkpoint, đề xuất cấu trúc regex tách fact tiếng Việt, hoàn thiện các module trong `lab/src/`, viết `lab/tests/student/test_agents.py`, và rà soát trình bày báo cáo.
- **Cách tự kiểm chứng**: Tự kiểm tra trực tiếp trên máy qua `python lab/tools/check_frozen.py`, chạy từng nhóm marker `cp1`–`cp4`, kiểm tra toàn bộ `User.md` sinh ra khi chạy qua 2 bộ dữ liệu, chạy `benchmark.py` hai lần để đối chiếu tính lặp lại, và chạy toàn suite `test_lab.py -q`.
- **Tài liệu tham khảo**: `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, `lab/src/vi_text.py`.
- **Khó khăn và quyết định thiết kế**: Thử thách lớn nhất là trích xuất fact tiếng Việt theo quy tắc nhưng vẫn tách được mệnh đề đúng khi một câu vừa chứa phần đính chính/nhiễu vừa chứa khẳng định mới (như *"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer."*), cũng như giữ được fact cũ (`Ngọc An`) qua nhiều lần nén mà không làm `summary` phình to. Quyết định tách mệnh đề trước khi lọc nhiễu và duy trì dòng `Facts:` tách biệt khỏi danh sách bullet giới hạn `max_items` giúp đạt cả hai mục tiêu trong mô phỏng offline.
