import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Ẩn cảnh báo oneDNN (đặt trước khi import TensorFlow/inference)

import uuid
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import keras
from flask import Flask, render_template, request, send_from_directory

# Tái sử dụng thẳng 2 hàm đã viết sẵn trong inference.py
from inference import enhance_audio, resample_if_needed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
CHECKPOINT_PATH = os.path.join(BASE_DIR, 'Saved files', 'best_crn_model_lan4.keras') #Sử dụng mô hình đã huấn luyện lần 4
ALLOWED_EXT = {'.wav', '.mp3', '.flac', '.ogg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Dùng trực tiếp thông số âm thanh của mô hình (tránh xung đột sys.argv với get_parser)
CFG = SimpleNamespace(sr=16000, n_fft=512, hop_length=256)

# Nạp mô hình MỘT LẦN DUY NHẤT khi khởi động web
print(f'Dang nap mo hinh tu: {CHECKPOINT_PATH}')
MODEL = keras.models.load_model(CHECKPOINT_PATH)
print('Da nap xong mo hinh! San sang demo.')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1000 * 1000  # Giới hạn 20 MB


@app.route('/', methods=['GET', 'POST'])
def index():
    noisy_file = None
    clean_file = None
    error = None

    if request.method == 'POST':
        file = request.files.get('audio')
        if not file or file.filename == '':
            error = 'Vui lòng chọn một file âm thanh.'
        else:
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in ALLOWED_EXT:
                error = 'Chỉ hỗ trợ file .wav, .mp3, .flac hoặc .ogg.'
            else:
                try:
                    file_id = uuid.uuid4().hex[:8]
                    raw_path = os.path.join(UPLOAD_FOLDER, f'{file_id}_raw{ext}')
                    noisy_file = f'{file_id}_noisy.wav'
                    clean_file = f'{file_id}_clean.wav'
                    noisy_path = os.path.join(UPLOAD_FOLDER, noisy_file)
                    clean_path = os.path.join(OUTPUT_FOLDER, clean_file)

                    file.save(raw_path)

                    # Đọc, gom kênh mono và đưa về 16 kHz bằng hàm của bạn
                    audio, orig_sr = sf.read(raw_path, dtype='float32')
                    if audio.ndim > 1:
                        audio = np.mean(audio, axis=1)
                    audio_16k = resample_if_needed(audio, orig_sr, CFG.sr)
                    sf.write(noisy_path, audio_16k, CFG.sr)

                    # Gọi trực tiếp hàm lọc nhiễu trong RAM
                    cleaned_audio = enhance_audio(MODEL, audio_16k, CFG)
                    sf.write(clean_path, cleaned_audio, CFG.sr)
                except Exception as e:
                    error = f'Lỗi khi xử lý âm thanh: {e}'
                    noisy_file = None
                    clean_file = None

    return render_template(
        'index.html',
        noisy_file=noisy_file,
        clean_file=clean_file,
        error=error,
    )


@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/outputs/<path:filename>')
def serve_output(filename):
    download = request.args.get('download') == '1'
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=download)


if __name__ == '__main__':
    # use_reloader=False để Flask không tự khởi động 2 lần và nạp TensorFlow gấp đôi
    app.run(debug=True, use_reloader=False)