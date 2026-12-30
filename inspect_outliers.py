"""
inspect_outliers.py
Kiem tra dac tinh am hoc (RMS, dBFS, khoang lang, SNR nen uoc luong,
crest factor, spectral centroid/flatness, ty le nang luong dai cao/thap)
cho chuong 1630-96099 va 2 file lop hen (target=6), doi chieu nhom con lai.
"""
import argparse
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly, stft


def load_mono_16k(path, target_sr=16000):
    wav, sr = sf.read(path, dtype='float32')
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav, target_sr


def compute_audio_features(wav, sr=16000, n_fft=512, hop=256):
    eps = 1e-10
    dur = len(wav) / sr
    rms = float(np.sqrt(np.mean(wav ** 2)) + eps)
    peak = float(np.max(np.abs(wav)) + eps)
    rms_db = float(20.0 * np.log10(rms))
    crest_db = float(20.0 * np.log10(peak / rms))
    dc_offset = float(np.mean(wav))
    clip_pct = float(np.mean(np.abs(wav) >= 0.99) * 100.0)

    # Dem 0 neu doan am thanh ngan hon n_fft
    wav_pad = np.pad(wav, (0, n_fft - len(wav))) if len(wav) < n_fft else wav

    # Nang luong theo khung 32 ms, buoc nhay 16 ms (khop STFT mo hinh)
    n_frames = (len(wav_pad) - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frame_rms = np.sqrt(np.mean(wav_pad[idx] ** 2, axis=1)) + eps

    frame_db = 20.0 * np.log10(frame_rms)
    noise_floor_db = float(np.percentile(frame_db, 10))
    speech_level_db = float(np.percentile(frame_db, 90))
    est_snr_db = speech_level_db - noise_floor_db
    silence_pct = float(np.mean(frame_db < (speech_level_db - 25.0)) * 100.0)

    # Pho STFT: trong tam tan so, do phang pho, ty le nang luong theo dai
    freqs, _, Zxx = stft(wav_pad, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Zxx) + eps
    pwr = mag ** 2
    mean_mag = np.mean(mag, axis=1)
    mean_pwr = np.mean(pwr, axis=1)

    centroid_hz = float(np.sum(freqs * mean_mag) / (np.sum(mean_mag) + eps))
    flatness = float(np.exp(np.mean(np.log(mean_mag))) / (np.mean(mean_mag) + eps))
    total_pwr = float(np.sum(mean_pwr) + eps)

    return {
        'duration_s': round(dur, 2),
        'rms_db': round(rms_db, 2),
        'crest_db': round(crest_db, 2),
        'noise_floor_db': round(noise_floor_db, 2),
        'est_snr_db': round(est_snr_db, 2),
        'silence_pct': round(silence_pct, 1),
        'clip_pct': round(clip_pct, 3),
        'dc_offset': round(dc_offset, 5),
        'centroid_hz': round(centroid_hz, 1),
        'flatness': round(flatness, 4),
        'low_lt300_pct': round(float(np.sum(mean_pwr[freqs < 300]) / total_pwr * 100.0), 1),
        'mid_300_3400_pct': round(float(np.sum(mean_pwr[(freqs >= 300) & (freqs <= 3400)]) / total_pwr * 100.0), 1),
        'high_gt4k_pct': round(float(np.sum(mean_pwr[freqs > 4000]) / total_pwr * 100.0), 1),
    }


def build_path_index(split_file, fallback_dirs=()):
    """Map ten file -> duong dan thuc te tu dataset_split.json (co quet thu muc du phong)."""
    index = {}
    if os.path.exists(split_file):
        with open(split_file, 'r', encoding='utf-8') as f:
            splits = json.load(f)
        for key in ('val_speech', 'val_noise', 'train_speech', 'train_noise'):
            for p in splits.get(key, []):
                index.setdefault(os.path.basename(p), p)
    for d in fallback_dirs:
        if d and os.path.isdir(d):
            for root, _, files in os.walk(d):
                for fn in files:
                    if fn.endswith(('.wav', '.flac')):
                        if fn not in index or not os.path.exists(index[fn]):
                            index[fn] = os.path.join(root, fn)
    return index


def plot_comparison(samples, out_png, n_fft=512, hop=256):
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.7 * n), dpi=150)
    if n == 1:
        axes = np.array([axes])
    for i, (label, wav, sr) in enumerate(samples):
        t = np.arange(len(wav)) / sr
        axes[i, 0].plot(t, wav, linewidth=0.5, color='#1F77B4')
        axes[i, 0].set_title(f'{label} - Waveform', fontsize=10, fontweight='bold')
        axes[i, 0].set_xlabel('Thoi gian (s)')
        axes[i, 0].set_ylabel('Bien do')
        axes[i, 0].set_ylim(-1.05, 1.05)
        axes[i, 0].grid(alpha=0.3)

        wav_pad = np.pad(wav, (0, n_fft - len(wav))) if len(wav) < n_fft else wav
        f, ts, Z = stft(wav_pad, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        spec_db = 20.0 * np.log10(np.abs(Z) + 1e-6)
        im = axes[i, 1].pcolormesh(ts, f, spec_db, shading='gouraud', cmap='magma', vmin=-80, vmax=0)
        axes[i, 1].set_title(f'{label} - Spectrogram (dB)', fontsize=10, fontweight='bold')
        axes[i, 1].set_xlabel('Thoi gian (s)')
        axes[i, 1].set_ylabel('Tan so (Hz)')
        fig.colorbar(im, ax=axes[i, 1], format='%+2.0f dB')

    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Kiem tra am hoc chuong 1630-96099 va file hen ESC-50')
    parser.add_argument('--details_csv', default='evaluation_details.csv')
    parser.add_argument('--split_file', default='./dataset_split.json')
    parser.add_argument('--out_csv', default='outlier_acoustic_report.csv')
    parser.add_argument('--out_png', default='outlier_spectrogram_compare.png')
    args = parser.parse_args()

    df = pd.read_csv(args.details_csv)
    path_idx = build_path_index(args.split_file, fallback_dirs=('./LibriSpeech', './ESC-50-master', './.wav'))
    rows = []

    for fn in sorted(df['clean_file'].unique()):
        p = path_idx.get(fn)
        if not p or not os.path.exists(p):
            continue
        wav, sr = load_mono_16k(p)
        feats = compute_audio_features(wav, sr)
        grp = 'speech_1630-96099' if fn.startswith('1630-96099-') else 'speech_other'
        rows.append({'group': grp, 'filename': fn, **feats})

    for fn in ('1-18074-A-6.wav', '1-31251-A-6.wav'):
        p = path_idx.get(fn)
        if not p or not os.path.exists(p):
            continue
        wav, sr = load_mono_16k(p)
        feats = compute_audio_features(wav, sr)
        rows.append({'group': 'esc50_hen', 'filename': fn, **feats})

    if not rows:
        print('Khong tim thay file am thanh nao (kiem tra dataset_split.json va thu muc dataset).')
        return

    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_csv, index=False, encoding='utf-8-sig')

    num_cols = ['duration_s', 'rms_db', 'crest_db', 'noise_floor_db',
                'est_snr_db', 'silence_pct', 'centroid_hz', 'flatness',
                'low_lt300_pct', 'mid_300_3400_pct', 'high_gt4k_pct']
    print('\n=== SO SANH TRUNG BINH DAC TINH AM HOC ===')
    print(res_df.groupby('group')[num_cols].mean().round(2).to_string())

    hen_df = res_df[res_df['group'] == 'esc50_hen']
    if len(hen_df):
        print('\n=== CHI TIET 2 FILE LOP HEN (target=6) ===')
        print(hen_df[['filename'] + num_cols].to_string(index=False))

    plot_targets = [
        ('1630-96099-0019.flac', '1630-96099-0019 (Speech -5 dB: -14.82 dB)'),
        ('1630-96099-0020.flac', '1630-96099-0020 (ESC-50 +10 dB: -13.69 dB)'),
        ('4570-56594-0008.flac', '4570-56594-0008 (Speech -5 dB: +8.85 dB)'),
        ('1-18074-A-6.wav', 'hen: 1-18074-A-6 (TB -1.77 dB)'),
        ('1-31251-A-6.wav', 'hen: 1-31251-A-6 (TB +4.44 dB)'),
    ]
    samples = []
    for fn, lbl in plot_targets:
        p = path_idx.get(fn)
        if p and os.path.exists(p):
            w, sr = load_mono_16k(p)
            samples.append((lbl, w, sr))
    if samples:
        plot_comparison(samples, args.out_png)
        print(f'\nDa luu bieu do tai: {args.out_png}')
    print(f'Da luu bang dac tinh tai: {args.out_csv}')


if __name__ == '__main__':
    main()
