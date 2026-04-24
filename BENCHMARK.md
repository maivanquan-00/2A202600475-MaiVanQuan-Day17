# Báo Cáo Benchmark

| # | Kịch bản | Kết quả không memory | Kết quả có memory | Đạt? | Ước lượng token |
|---|----------|----------------------|--------------------|------|------------------|
| 1 | Nhớ tên người dùng sau 6 lượt | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng tên bạn là linh, ngôn ngữ bạn thích là Python. | Đạt | 15 |
| 2 | Cập nhật mâu thuẫn thông tin dị ứng | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng bạn có dị ứng đậu nành. | Đạt | 11 |
| 3 | Nhớ lại bài học debug trước đó | Mình sẽ giải thích async/await ở mức chung, nhưng không nhớ bối cảnh trước đó. | Mình sẽ giải thích async/await theo cách dễ theo dõi hơn: async đánh dấu hàm bất đồng bộ, còn await tạm dừng luồng hiện tại để chờ kết quả. Nếu bạn từng bị rối ở chỗ này, mình sẽ đi chậm hơn từng bước. | Đạt | 44 |
| 4 | Truy hồi đoạn kiến thức FAQ | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình sẽ ưu tiên giữ profile memory, rồi đến episodic, semantic, và recent context theo token budget. | Đạt | 17 |
| 5 | Gợi ý Python một cách chủ động | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng ngôn ngữ bạn thích là Python. | Đạt | 11 |
| 6 | Nhớ preference sau khi đổi chủ đề | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng ngôn ngữ bạn thích là Python. | Đạt | 11 |
| 7 | Tiếp tục theo episodic memory | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình nhớ có phiên trước liên quan tới 'Phiên session-7 ghi nhận: Phiên trước mình debug Docker service name.'. Mình sẽ tiếp tục từ ngữ cảnh đó. | Đạt | 27 |
| 8 | Truy hồi giải thích từ semantic memory | Mình sẽ giải thích async/await ở mức chung, nhưng không nhớ bối cảnh trước đó. | Mình sẽ giải thích async/await theo cách dễ theo dõi hơn: async đánh dấu hàm bất đồng bộ, còn await tạm dừng luồng hiện tại để chờ kết quả. Nếu bạn từng bị rối ở chỗ này, mình sẽ đi chậm hơn từng bước. | Đạt | 44 |
| 9 | Hành vi trim theo token budget | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng ngôn ngữ bạn thích là Python. | Đạt | 11 |
| 10 | Độ hài lòng trong hội thoại nhiều lượt | Mình sẽ trả lời dựa trên câu hỏi hiện tại. | Mình đã ghi nhớ rằng ngôn ngữ bạn thích là Python. | Đạt | 11 |

Tỉ lệ đạt: 10/10

## Phân tích memory hit rate
- Hit profile recall: tính khi phản hồi tái sử dụng được preference hoặc thông tin định danh đã lưu.
- Hit episodic: tính khi phản hồi nhắc lại đúng ngữ cảnh từ phiên trước.
- Hit semantic: tính khi phản hồi lấy được đoạn kiến thức liên quan từ semantic memory.

## Phân bổ token budget
- Profile memory được ưu tiên cao nhất.
- Semantic hits được trim trước episodic history khi cần giảm context.
- Recent conversation bị trim trước khi prompt vượt budget.

## Quyền riêng tư và giới hạn
- Long-term profile memory có thể chứa dữ liệu nhạy cảm như dị ứng hoặc preference, vì vậy cần consent và cơ chế xóa dữ liệu.
- Episodic log có thể làm lộ ngữ cảnh phiên trước nếu phạm vi truy hồi quá rộng.
- Semantic backend hiện dùng keyword fallback nên chất lượng recall yếu hơn embedding index đầy đủ.