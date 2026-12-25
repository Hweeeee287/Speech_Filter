import json
import math
import os
import random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from config import  get_parser

def resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down).astype(np.float32)

def prepare_noise_files(noise_dir, out_dir, target_sr):
    os.makedirs(out_dir, exist_ok=True)
    raw_files = list(Path(noise_dir).rglob('*.wav'))
    if not raw_files:
        raise ValueError(f'không tìm thấy file .wav trong {noise_dir}')

    processed_paths = []
    for f in raw_files: 
        out_path = Path(out_dir) / f.name
        if not out_path.exists():
            audio, sr = sf.read(f, dtype='float32')
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            audio_16k = resample_audio(audio, sr, target_sr)
            sf.write(out_path, audio_16k, target_sr)
        processed_paths.append(str(out_path.resolve()))
    return processed_paths

def split_speech_by_speaker(speech_dir, val_ratio=0.15, seed=42):
    speech_files = list(Path(speech_dir).rglob('*.flac')) + list(Path(speech_dir).rglob('*.wav'))
    if not speech_files:
        raise FileNotFoundError(f'không tìm thấy file âm thanh nào trong {speech_dir}')

    speaker_groups = {}
    for f in speech_files:
        speaker_id = f.parents[1].name if len(f.parents) >= 2 else f.parent.name
        speaker_groups.setdefault(speaker_id, []).append(str(f.resolve()))

    speakers = list(speaker_groups.keys())
    random.Random(seed).shuffle(speakers)

    if len(speakers) <= 1:
        all_files = [str(f.resolve()) for f in speech_files]
        random.Random(seed).shuffle(all_files)
        split_idx = int(len(all_files) * (1 - val_ratio))
        return all_files[:split_idx], all_files[split_idx:]

    val_count = max(1, int(len(speakers) * val_ratio))
    val_speakers = set(speakers[:val_count])

    train_files, val_files = [], []
    for spk, files in speaker_groups.items():
        if spk in val_speakers:
            val_files.extend(files)
        else:
            train_files.extend(files)

    return train_files, val_files

def main():
    cfg = get_parser()
    print('Đang kiểm tra và chuyển đổi tần số lấy mẫu cho ESC-50...')
    noise_files = prepare_noise_files(cfg.noise_dir, cfg.processed_noise_dir, cfg.sr)
    random.Random(42).shuffle(noise_files)
    n_split = int(len(noise_files) * 0.85)
    train_noise, val_noise = noise_files[:n_split], noise_files[n_split:]

    print('Đang chia tập dữ liệu giọng nói LibriSpeech...')
    train_speech, val_speech = split_speech_by_speaker(cfg.speech_dir, val_ratio=0.15)

    split_data = {
        'train_speech': train_speech,
        'val_speech': val_speech,
        'train_noise': train_noise, 
        'val_noise': val_noise
    }

    with open(cfg.split_file, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, indent=2)

    print(f'Hoàn tất! Đã lưu cấu hình dữ liệu vào: {cfg.split_file}')
    print(f' - Speech: {len(train_speech)} train | {len(val_speech)} val')
    print(f' - Noise: {len(train_noise)} train | {len(val_noise)} val')

if __name__ == '__main__':
    main()   


