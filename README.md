# Speech_Filter — Lọc nhiễu tiếng nói bằng Deep Learning

Dự án khử nhiễu tiếng nói (Speech Enhancement) tự xây dựng bằng TensorFlow/Keras sử dụng kiến trúc **CRN (Convolutional Recurrent Neural Network)**, hỗ trợ huấn luyện bằng kỹ thuật trộn động giọng nói sạch với tiếng ồn nền và chạy thử nghiệm qua giao diện web **Flask**.

## 1. Cấu trúc thư mục

```text
Speech_Filter/
├── app.py                  # Web server Flask tải file và chạy lọc nhiễu
├── templates/              # Giao diện HTML cho ứng dụng Flask
├── config.py               # Cấu hình tham số và đường dẫn
├── prepare_data.py         # Chuẩn bị và tiền xử lý dữ liệu âm thanh
├── dataset.py              # Tạo dữ liệu huấn luyện / trộn động speech + noise
├── dataset_split.json      # Danh sách chia tập dữ liệu phục vụ tái lập kết quả
├── model.py                # Định nghĩa kiến trúc mô hình
├── train.py                # Huấn luyện mô hình và lưu checkpoint tốt nhất
├── inference.py            # Chạy lọc nhiễu cho file âm thanh đầu vào
├── tao_file_test.py        # Script tạo mẫu âm thanh nhiễu để kiểm thử
├── test_goc.wav            # File âm thanh gốc mẫu
├── test_noisy.wav          # File âm thanh nhiễu mẫu
├── checkpoints/            # (Không đưa lên Git — tải best_crn_model.keras ở mục 3)
├── requirements.txt        # Danh sách thư viện (tạo bổ sung trước khi nộp)
├── .gitattributes
├── .gitignore
└── README.md
```

## 2. Dữ liệu huấn luyện (Dataset)

Repository **không lưu kèm dataset gốc và dữ liệu đã xử lý** (`data/`, `data_processed/`, `LibriSpeech/`, `ESC-50-master/`) để giữ dung lượng nhẹ. Dự án sử dụng tập con trích từ hai bộ dữ liệu công khai:

- **Giọng nói sạch (Clean speech):** [LibriSpeech ASR corpus (`dev-other.tar.gz`)](https://www.openslr.org/12) — dung lượng ~299,7 MiB, giấy phép CC BY 4.0.
- **Tiếng ồn nền (Background noise):** [ESC-50 (`ESC-50-master`)](https://github.com/karolpiczak/ESC-50) — 2.000 đoạn âm thanh môi trường dài 5 giây (44,1 kHz, mono, 50 lớp), tải về dưới dạng tệp `.zip` (~600 MB).

Sau khi tải về và giải nén vào đúng vị trí khai báo trong `config.py`, chạy `python prepare_data.py` để tái tạo `data_processed/`.

## 3. Tải mô hình đã huấn luyện (`best_crn_model.keras`)

Do trọng số mô hình có dung lượng **94 MB**, file này được loại trừ qua `.gitignore` và lưu trữ riêng:

- **Tên file:** `best_crn_model.keras` (94 MB)
- **Link tải:** https://drive.google.com/drive/folders/15qO9UQ_5MwK63eP0abg-TckY_sOle46K?hl=vi
- **Vị trí lưu sau khi tải:** `checkpoints/best_crn_model.keras`

## 4. Cài đặt môi trường

```bash
# 1. Clone dự án về máy
git clone https://github.com/Hweeeee287/Speech_Filter.git
cd Speech_Filter

# 2. Kích hoạt môi trường Python / Conda (ví dụ: deeplearning)
conda activate deeplearning

# 3. Cài đặt thư viện
pip install -r requirements.txt
```

## 5. Hướng dẫn sử dụng

```bash
# Tiền xử lý dữ liệu và huấn luyện (nếu muốn train lại từ đầu)
python prepare_data.py
python train.py

# Tạo file kiểm thử có nhiễu
python tao_file_test.py

# Chạy lọc nhiễu qua script
python inference.py

# Chạy giao diện web Flask
python app.py
```

Sau khi khởi chạy `app.py`, mở địa chỉ hiển thị trên terminal (thường là `http://127.0.0.1:5000`) để tải file âm thanh lên và kiểm tra kết quả lọc nhiễu.

## 6. Kết quả đánh giá

Hiện tại mô hình được kiểm thử định tính qua giao diện web Flask và cặp file mẫu `test_goc.wav` / `test_noisy.wav`. Việc đánh giá định lượng trên tập test tách biệt bằng các chỉ số SI-SNR, STOI và PESQ sẽ được bổ sung ở giai đoạn tiếp theo.

| Trạng thái | SI-SNR (dB) | STOI | PESQ (wb) |
| :--- | :---: | :---: | :---: |
| Trước khi lọc (`Noisy`) | — | — | — |
| Sau khi lọc (`Enhanced`) | — | — | — |

## 7. Tác giả

- **Đinh Đức Huy** — Ngành Trí tuệ Nhân tạo, Trường Đại học Nông Lâm – Đại học Thái Nguyên