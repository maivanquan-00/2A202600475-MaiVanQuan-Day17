# Demo 3 Phiên

## Mục tiêu
Chứng minh agent ghi nhớ preference và ngữ cảnh qua nhiều session.

## Phiên 1
- Người dùng: tôi thích Python, không thích Java
- Trợ lý: Mình sẽ ưu tiên Python cho giải pháp này vì bạn đã nói thích Python và không thích Java.

## Phiên 2
- Người dùng: Bạn có thể gợi ý giải pháp cho project này không?
- Trợ lý: Mình đã ghi nhớ rằng ngôn ngữ bạn thích là Python.

## Phiên 3
- Người dùng: Mình hơi confused về async/await, hãy giải thích kỹ hơn
- Trợ lý: Mình sẽ giải thích async/await theo cách dễ theo dõi hơn: async đánh dấu hàm bất đồng bộ, còn await tạm dừng luồng hiện tại để chờ kết quả. Nếu bạn từng bị rối ở chỗ này, mình sẽ đi chậm hơn từng bước.

## Hồ sơ đã lưu sau demo
{
  "preferred_language": "Python",
  "dislike_language": "Java",
  "confusion_topic": "async/await"
}