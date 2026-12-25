import argparse
import math
import os
import numpy as np
import soundfile as sf
import tensorflow as tf
import keras
from scipy.signal import resample_poly
from config import get_parser

def resample_if_needed(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    gcd = math.gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // gcd, orig_sr // gcd).astype(np.float32)

def enhance_audio(model, noisy_wav, cfg):
    orig_len = len(noisy_wav)
    freq_bins = cfg.n_fft // 2  

  
    noisy_tensor = tf.convert_to_tensor(noisy_wav, dtype=tf.float32)
    noisy_stft = tf.signal.stft(
        noisy_tensor, frame_length=cfg.n_fft, frame_step=cfg.hop_length, pad_end=True
    )
    noisy_mag = tf.abs(noisy_stft)       
    noisy_phase = tf.math.angle(noisy_stft) 


    model_input = noisy_mag[:, :freq_bins][tf.newaxis, ..., tf.newaxis]
    pred_mag_256 = model.predict(model_input, verbose=0)[0, ..., 0]  

    
    nyquist_pad = tf.zeros_like(pred_mag_256[:, :1])
    pred_mag_257 = tf.concat([pred_mag_256, nyquist_pad], axis=-1)  

    
    real_part = pred_mag_257 * tf.cos(noisy_phase)
    imag_part = pred_mag_257 * tf.sin(noisy_phase)
    enhanced_stft = tf.complex(real_part, imag_part)


    enhanced_wav = tf.signal.inverse_stft(
        enhanced_stft,
        frame_length=cfg.n_fft,
        frame_step=cfg.hop_length,
        window_fn=tf.signal.inverse_stft_window_fn(cfg.hop_length)
    ).numpy()

    enhanced_wav = enhanced_wav[:orig_len]
    max_val = np.max(np.abs(enhanced_wav))
    if max_val > 1.0:
        enhanced_wav = enhanced_wav / max_val

    return enhanced_wav.astype(np.float32)

def main():
    cfg = get_parser()

    inf_parser = argparse.ArgumentParser()
    inf_parser.add_argument('--input_wav', required=True, type=str, help='Duong dan file am thanh nhieu')
    inf_parser.add_argument('--output_wav', default='./enhanced_output.wav', type=str, help='Duong dan luu file da loc')
    inf_parser.add_argument('--model_path', default=os.path.join(cfg.checkpoint_dir, 'best_crn_model.keras'), type=str)
    inf_args, _ = inf_parser.parse_known_args()

    print(f"Dang nap mo hinh tu: {inf_args.model_path}")
    model = keras.models.load_model(inf_args.model_path)

    audio, sr = sf.read(inf_args.input_wav, dtype='float32')
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio_16k = resample_if_needed(audio, sr, cfg.sr)

    print("Dang tien hanh loc nhieu...")
    cleaned_audio = enhance_audio(model, audio_16k, cfg)

    sf.write(inf_args.output_wav, cleaned_audio, cfg.sr)
    print(f"Xong! Da xuat file am thanh sach tai: {inf_args.output_wav}")

if __name__ == '__main__':
    main()