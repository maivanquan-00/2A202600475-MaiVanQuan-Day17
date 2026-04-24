# Lab 17: Build Multi-Memory Agent với LangGraph

## Mục tiêu
Xây dựng một Multi-Memory Agent sử dụng LangGraph.

## Giao nộp (Deliverables)
- Code Agent hoàn chỉnh với toàn bộ memory stack (full memory stack).
- **Benchmark report**: Báo cáo so sánh agent có/không sử dụng memory trên 10 multi-turn conversations.
- **Thời gian thực hiện**: 2 giờ.
- **GitHub repo + benchmark report** bao gồm:
  - Bảng so sánh các metrics.
  - Phân tích tỉ lệ memory hit (memory hit rate analysis).
  - Phân bổ token budget (token budget breakdown).

## Kịch bản Demo: Agent nhớ User Preferences qua 3 Sessions
1. **Session 1**: User nói "tôi thích Python, không thích Java" $\rightarrow$ agent ghi vào Redis.
2. **Session 2** (new process): Agent load memory $\rightarrow$ chủ động (proactively) suggest Python solution mà không cần hỏi lại.
3. **Session 3**: Agent recall episode "user bị confused async/await" $\rightarrow$ tự thêm phần giải thích (explanation).
4. **Đánh giá**: So sánh agent có memory vs không memory về độ phù hợp của phản hồi (response relevance) và sự hài lòng của người dùng (user satisfaction).

## Các bước thực hành chi tiết
1. **Implement 4 memory backends**:
   - `ConversationBufferMemory` cho short-term memory.
   - Redis cho long-term memory.
   - JSON episodic log.
   - Chroma cho semantic memory.
2. **Build memory router**: Chọn loại memory phù hợp dựa trên `query intent` (user preference vs factual recall vs experience recall).
3. **Context window management**: Tự động cắt (auto-trim) khi gần tới giới hạn, thực hiện loại bỏ dựa trên độ ưu tiên (priority-based eviction) theo 4-level hierarchy.
4. **Benchmark**: Tiến hành chạy so sánh agent có/không memory trên 10 cuộc hội thoại multi-turn. Cần đo lường:
   - Response relevance.
   - Context utilization.
   - Token efficiency.
