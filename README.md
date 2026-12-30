# Speech_Filter — Lọc nhiễu tiếng nói bằng Deep Learning

Dự án khử nhiễu tiếng nói (Speech Enhancement) tự xây dựng bằng TensorFlow/Keras sử dụng kiến trúc **CRN (Convolutional Recurrent Neural Network)**, hỗ trợ huấn luyện bằng kỹ thuật trộn động giọng nói sạch với tiếng ồn nền và chạy thử nghiệm qua giao diện web **Flask**.

## Cấu trúc thư mục chính

```text
Speech_Filter/
├── app.py                            # Ứng dụng Web Demo lọc nhiễu (Flask)
├── config.py                         # Siêu tham số huấn luyện & parser dùng chung (cấu hình Run 4)
├── prepare_data.py                   # Resample ESC-50 về 16 kHz & chia train/val theo speaker
├── dataset.py                        # Pipeline tf.data, trộn SNR & trích xuất STFT magnitude
├── model.py                          # Kiến trúc mạng CRN (Conv2D Encoder - LSTM - Decoder + IRM)
├── train.py                          # Huấn luyện mô hình (AdamW, MAE loss, ModelCheckpoint, EarlyStopping)
├── inference.py                      # Suy luận CLI & module lọc nhiễu (đệm đầu 1 hop, chunking file dài)
├── tao_file_test.py                  # Tạo cặp file kiểm thử nhanh (test_goc.wav, test_noisy.wav)
├── evaluate_metrics.py               # Đánh giá định lượng SI-SDR và SDR trên tập kiểm thử
├── inspect_outliers.py               # Phân tích đặc trưng âm học cho nhóm ngoại lệ
├── evaluation_summary.csv            # Bảng tổng hợp kết quả đánh giá (240 mẫu)
├── evaluation_details.csv            # Kết quả chi tiết từng mẫu đánh giá
├── outlier_acoustic_report.csv       # Đặc trưng âm học của chương 1630-96099 và lớp hen
├── outlier_spectrogram_compare.png   # Biểu đồ so sánh waveform và spectrogram các mẫu ngoại lệ
├── test_goc.wav                      # File tiếng nói gốc minh họa
├── test_noisy.wav                    # File tiếng nói đã trộn nhiễu minh họa
├── templates/                        # Giao diện HTML cho Web Demo Flask
└── requirements.txt                  # Danh sách thư viện phụ thuộc
```

## Sử dụng `inference.py` (CLI)

Cấu hình mặc định trong `config.py` bám theo **Lần huấn luyện 4** (tốt nhất: `batch_size=8`, `lr=0.0001`, `drop_rate=0.5`, `weight_decay=1e-4`, `epochs=35`, `early_stop=12`, `best epoch=31`, `Train Loss=0.0737`, `Val Loss=0.0919`).

```bash
# Xem toàn bộ tham số (cả config.py và inference.py)
python inference.py --help

# Lọc nhiễu cơ bản (tự dò ./checkpoints/best_crn_model.keras, hoặc Saved files/best_crn_model_lan4.keras)
python inference.py --input_wav test_noisy.wav --output_wav ./outputs_test/clean.wav

# Chỉ định tường minh checkpoint và giới hạn đỉnh/chia đoạn
python inference.py \
  --input_wav test_noisy.wav \
  --output_wav ./outputs_test/clean.wav \
  --model_path "Saved files/best_crn_model_lan4.keras" \
  --peak_limit 0.99 \
  --infer_chunk_sec 30.0 \
  --infer_overlap_sec 2.0
```

Các cải tiến chính trong `inference.py`:
- Đệm `hop_length` mẫu `0` ở đầu trước STFT và cắt lại `[hop_length : hop_length + orig_len]` sau iSTFT để loại bỏ suy giảm biên độ ở 16 ms đầu tiên.
- Tự động gom kênh mono, xử lý mảng rỗng / `NaN` / `Inf`, kiểm tra khớp tần số `n_fft // 2` với đầu vào mô hình và giới hạn đỉnh đầu ra (`--peak_limit 0.99`).
- Hỗ trợ chia đoạn có chồng lắp crossfade tuyến tính cho file dài (`--infer_chunk_sec`, `--infer_overlap_sec`); file ngắn `≤ 30 s` vẫn xử lý một lượt để đồng nhất với kết quả đánh giá.
- Hợp nhất `argparse` từ `config.build_parser(add_help=False)` giúp hiển thị đầy đủ cờ trong `--help` và bắt lỗi gõ sai tham số.

## Đánh giá định lượng (240 mẫu: SI-SDR & SDR)

Chạy đánh giá và kiểm tra đặc trưng âm học các mẫu ngoại lệ:

```bash
python evaluate_metrics.py
python inspect_outliers.py --details_csv evaluation_details.csv --split_file ./dataset_split.json --out_csv outlier_acoustic_report.csv --out_png outlier_spectrogram_compare.png
```

| Loại nhiễu | SNR đầu vào (dB) | Số mẫu | SI-SDR noisy (dB) | SI-SDR enh (dB) | ΔSI-SDR (dB) | SDR noisy (dB) | SDR enh (dB) | ΔSDR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ESC-50** | -5.0 | 30 | -4.97 | 2.06 | **+7.03** | -5.00 | 4.09 | **+9.09** |
| **ESC-50** | 0.0 | 30 | 0.00 | 6.59 | **+6.58** | 0.00 | 7.27 | **+7.27** |
| **ESC-50** | 5.0 | 30 | 5.00 | 9.43 | **+4.43** | 5.00 | 9.77 | **+4.77** |
| **ESC-50** | 10.0 | 30 | 10.00 | 11.25 | **+1.25** | 10.00 | 11.72 | **+1.72** |
| **Speech** | -5.0 | 30 | -4.96 | -5.33 | -0.37 | -5.00 | -3.07 | +1.93 |
| **Speech** | 0.0 | 30 | 0.03 | -1.45 | -1.48 | 0.00 | 0.19 | +0.19 |
| **Speech** | 5.0 | 30 | 5.00 | 4.86 | -0.14 | 5.00 | 5.25 | +0.25 |
| **Speech** | 10.0 | 30 | 9.98 | 9.46 | -0.51 | 10.00 | 9.98 | -0.02 |
| **ALL** | -5.0 | 60 | -4.97 | -1.63 | +3.33 | -5.00 | 0.51 | +5.51 |
| **ALL** | 0.0 | 60 | 0.01 | 2.57 | +2.55 | 0.00 | 3.73 | +3.73 |
| **ALL** | 5.0 | 60 | 5.00 | 7.15 | +2.14 | 5.00 | 7.51 | +2.51 |
| **ALL** | 10.0 | 60 | 9.99 | 10.36 | +0.37 | 10.00 | 10.85 | +0.85 |
| **OVERALL** | **ALL** | **240** | **2.51** | **4.61** | **+2.10** | **2.50** | **5.65** | **+3.15** |

Tóm tắt nhanh theo nhóm:
- **Nhiễu môi trường (ESC-50, 120 mẫu):** ΔSI-SDR trung bình **+4.82 dB**, ΔSDR **+5.71 dB**, **106/120 mẫu cải thiện (88.3%)**.
- **Nhiễu tiếng nói (Speech, 120 mẫu):** ΔSI-SDR trung bình **-0.63 dB**, ΔSDR **+0.59 dB**, **63/120 mẫu cải thiện (52.5%)** — cho thấy giới hạn tách người nói chồng lấn khi chỉ dự đoán mặt nạ biên độ (IRM) và giữ nguyên pha nhiễu.
- **Tổng thể (240 mẫu):** ΔSI-SDR trung bình **+2.10 dB**, ΔSDR **+3.15 dB**, **169/240 mẫu cải thiện (70.4%)**.

### Phân tích ngoại lệ

- **Chương `1630-96099` (LibriSpeech, 16 file sạch / 24 lượt đánh giá):** Có mức năng lượng RMS trung bình `-16.77 dBFS` (cao hơn nhóm còn lại `7.56 dB`, `-24.34 dBFS`) và tỷ lệ năng lượng dải trầm `< 300 Hz` lên tới `74.4%` (so với `32.8%`). Khi loại riêng chương này, ESC-50 (`n=106`) tăng lên **+5.22 dB ΔSI-SDR (93.4% mẫu dương)** và Speech (`n=110`) chuyển sang dương **+0.17 dB ΔSI-SDR (57.3% mẫu dương)**.
- **Hai file lớp `hen` (`1-18074-A-6.wav`, `1-31251-A-6.wav`):** Tập trung lần lượt `99.2%` và `91.7%` năng lượng trong dải `300–3400 Hz` (trùng dải tần tiếng nói), khiến mặt nạ biên độ khó tách triệt để.

![So sánh waveform và spectrogram các mẫu ngoại lệ](outlier_spectrogram_compare.png)