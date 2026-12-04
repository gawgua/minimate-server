# MiniMate · Huấn luyện intent trên minimate_synthetic.csv

## Dữ liệu và phạm vi

File nguồn có 1.796 câu, 449 nhóm paraphrase và 7 intent. Dữ liệu được tạo bằng qwen_local_self_instruct. Trạng thái synthetic_unreviewed được giữ nguyên, chưa có xác nhận người thật rà toàn bộ nhãn.

Phạm vi dùng start/cancel, tạo và xem lời nhắc theo guideline cũ của dự án. Script chuyển 80 resume và 24 pause từ focus_session_control sang out_of_scope/unsupported_action. Ghi từng thay đổi trong data/label_corrections.json. Các hàng focus_extension vốn đã là OOS được giữ nguyên.

CSV này thiếu câu xem danh sách lời nhắc và OOS mơ hồ. check_focus_session chỉ có 60 câu. Kết quả chủ yếu phản ánh phân bố dữ liệu tổng hợp hiện tại. Cần bổ sung cách diễn đạt người dùng thật để đánh giá hệ thống giọng nói.

## Chia tập và phương pháp

- 1.280 train, 260 validation, 256 test.
- Giữ nguyên nhóm paraphrase; ghép nhóm có bề mặt cực giống nhau, cosine char n-gram >=0,94, trước chia. Còn 438 nhóm.
- Không có trùng ID, văn bản chuẩn hóa hoặc nhóm giữa các tập.
- Seed 42, StratifiedGroupKFold 7 phần, lấy 5 phần train và một phần cho mỗi tập còn lại.
- Chọn mô hình và ngưỡng bằng validation; tập test được dành riêng.
- Baseline luật và 12 cấu hình gồm TF-IDF word(1,2)/char_wb(3,5), LR/LinearSVC, C=0,5/1/2.
- TF-IDF của classifier chỉ fit train. TF-IDF tạm dùng phát hiện gần trùng trước chia không được tái sử dụng cho classifier.
- Cấu hình triển khai là LR word C=2. SVM word C=1 dùng đối chứng.
- Không bật quy tắc chặn gia hạn trong phép đo của lần chạy này. Các chỉ số đến từ classifier và ngưỡng.

## Kết quả validation

| Phương pháp | Macro-F1 | Accuracy | Recall OOS |
|---|---:|---:|---:|
| Baseline luật | 0,513 | 0,573 | 0,881 |
| TF-IDF + LR | 0,916 | 0,927 | 0,857 |
| TF-IDF + SVM | 0,922 | 0,927 | 0,869 |

Ngưỡng LR cố định là 0,40. Thử 0,15–0,95 bước 0,05 trên validation. Tiêu chí lấy từ quy trình dự án gồm accepted accuracy >=95%, OOS false accept <=10%, in-scope false reject <=15%. Trong các ngưỡng đạt, chọn mức từ chối câu hợp lệ thấp nhất.

- Có 176 câu hợp lệ và 84 OOS trong validation.
- Accept 168/260, đúng 160/168 =95,24%.
- OOS bị accept 7/84 =8,33%, giảm từ 12/84 trước ngưỡng.
- Câu hợp lệ bị từ chối 15/176 =8,52%.
- Clarify 27/260 =10,38%.
- Các OOS bị cho qua gồm 3 focus_extension và 4 resume.
- Tập test chưa được đánh giá.

## Tái lập

Dùng Python >=3.12 và cài các phiên bản trong requirements.txt. Lần kiểm tra đã dùng Python 3.14.5 trên Windows.

Chạy từ thư mục gói sau khi giải nén.

~~~powershell
python -m pip install -r requirements.txt
python src/run_training.py
~~~

Mã kiểm tra split đã có với hash của CSV. Có thể dùng --input để chọn cùng CSV ở vị trí khác. Với dữ liệu mới, tạo một phiên bản thư mục thực nghiệm mới.

## Gọi từ backend

~~~python
import sys
sys.path.insert(0, "src")
from predict import IntentPredictor

predictor = IntentPredictor("artifacts")
result = predictor.predict("Nhắc mình học toán lúc tám giờ tối")
print(result)
~~~

Khởi tạo một lần. Đầu vào rỗng -> clarify với nhãn và confidence null. Nếu confidence <0,40 -> clarify. Nếu nhãn OOS đạt ngưỡng -> out_of_scope. Các nhãn chức năng đạt ngưỡng -> accept để backend kiểm tra slot và điều kiện thực thi.

Pipeline joblib cần mã common.py và môi trường tương thích. Giữ cấu hình và model cùng phiên bản. release_lock.json ghi hash model, ngưỡng và dữ liệu.

## Sản phẩm

artifacts có intent_pipeline.joblib, svm_pipeline.joblib, inference_config.json, run_meta.json và release_lock.json.

reports có bảng toàn bộ cấu hình, best models, per-class, confusion matrix LR, báo cáo OOS theo lý do và nhánh con, ví dụ OOS kèm quyết định, bảng ngưỡng, dự đoán, bảng lỗi.

input giữ CSV gốc; data giữ split cùng báo cáo chuẩn bị dữ liệu.

## Quan hệ với Qwen-ASR

Qwen-ASR fine-tune trên cặp âm thanh/transcript. Module intent trong gói nhận văn bản. Có thể đưa đầu ra Qwen-ASR vào predictor. Để fine-tune Qwen-ASR cần cung cấp thêm bản thu âm ghép với transcript.

Nguồn chính thức:
https://huggingface.co/duclvQ/qwen3-asr-1.7b-vimd-full
https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md
