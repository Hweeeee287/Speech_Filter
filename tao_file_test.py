import math
import random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# Thay 2 đường dẫn này bằng đúng thư mục thật trên máy bạn (có thể dùng r'D:\...' nếu để ổ khác)
SPEECH_DIR = Path('./LibriSpeech/dev-other')
NOISE_DIR = Path('./ESC-50-master/audio')

speech_files = list(SPEECH_DIR.rglob('*.flac')) + list(SPEECH_DIR.rglob('*.wav'))
noise_files = list(NOISE_DIR.rglob('*.wav')) + list(NOISE_DIR.rglob('*.flac'))

if not speech_files:
    raise FileNotFoundError(f'Khong tim thay file am thanh trong: {SPEECH_DIR.resolve()}')
if not noise_files:
    raise FileNotFoundError(f'Khong tim thay file nhieu trong: {NOISE_DIR.resolve()}')

speech_path = random.choice(speech_files)
noise_path = random.choice(noise_files)

speech, sr = sf.read(speech_path, dtype='float32')
noise, n_sr = sf.read(noise_path, dtype='float32')

if speech.ndim == 2:
    speech = np.mean(speech, axis=1)
if noise.ndim == 2:
    noise = np.mean(noise, axis=1)
    
if n_sr != sr:
    gcd = math.gcd(n_sr, sr)
    noise = resample_poly(noise, sr // gcd, n_sr // gcd).astype(np.float32)

if len(noise) < len(speech):
    noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
noise = noise[:len(speech)]

snr_db = 5.0
s_rms = np.sqrt(np.mean(speech**2)) + 1e-8
n_rms = np.sqrt(np.mean(noise**2)) + 1e-8
noisy = speech + noise * (s_rms / (n_rms * (10 ** (snr_db / 20))))

peak = np.max(np.abs(noisy))
if peak > 0.99:
    noisy = noisy / peak * 0.99

sf.write('test_goc.wav', speech, sr)
sf.write('test_noisy.wav', noisy, sr)
print(f'Da tao xong tu:\n- Speech: {speech_path}\n- Noise: {noise_path}')