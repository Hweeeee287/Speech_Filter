import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import argparse
import csv
import json
import random
from types import SimpleNamespace

import keras
import numpy as np

from dataset import load_chunk, mix_at_snr
from inference import enhance_audio


def compute_si_sdr(ref, est, zero_mean=True, eps=1e-8):
    """Tinh SI-SDR / SI-SNR (dB) theo Le Roux et al. (2019)."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    min_len = min(len(ref), len(est))
    ref, est = ref[:min_len], est[:min_len]

    if zero_mean:
        ref = ref - np.mean(ref)
        est = est - np.mean(est)

    dot = np.dot(est, ref)
    s_energy = np.dot(ref, ref) + eps
    s_target = (dot / s_energy) * ref
    e_noise = est - s_target

    ratio = (np.dot(s_target, s_target) + eps) / (np.dot(e_noise, e_noise) + eps)
    return float(10.0 * np.log10(ratio))


def compute_sdr(ref, est, eps=1e-8):
    """Tinh SDR co dien mien thoi gian (dB), khong bat bien ty le bien do."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    min_len = min(len(ref), len(est))
    ref, est = ref[:min_len], est[:min_len]

    noise = est - ref
    ratio = (np.dot(ref, ref) + eps) / (np.dot(noise, noise) + eps)
    return float(10.0 * np.log10(ratio))


def load_non_silent_chunk(file_list, chunk_len, rng, min_energy=1e-6, max_tries=20):
    """Bo qua doan im lang de tranh lam meo diem trung binh SI-SDR/SDR."""
    for _ in range(max_tries):
        path = rng.choice(file_list)
        if not os.path.exists(path):
            continue
        wav = load_chunk(path, chunk_len, rng)
        if np.sum(wav ** 2) >= min_energy:
            return wav, path
    raise RuntimeError(
        "Khong doc duoc file am thanh hop le (kiem tra duong dan trong dataset_split.json)."
    )


def summarize_group(rows):
    def stats(key):
        arr = np.array([r[key] for r in rows], dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr))

    si_n_m, si_n_s = stats('si_sdr_noisy')
    si_e_m, si_e_s = stats('si_sdr_enh')
    si_d_m, si_d_s = stats('delta_si_sdr')
    sdr_n_m, sdr_n_s = stats('sdr_noisy')
    sdr_e_m, sdr_e_s = stats('sdr_enh')
    sdr_d_m, sdr_d_s = stats('delta_sdr')

    return {
        'count': len(rows),
        'si_sdr_noisy_mean': round(si_n_m, 3),
        'si_sdr_noisy_std': round(si_n_s, 3),
        'si_sdr_enh_mean': round(si_e_m, 3),
        'si_sdr_enh_std': round(si_e_s, 3),
        'delta_si_sdr_mean': round(si_d_m, 3),
        'delta_si_sdr_std': round(si_d_s, 3),
        'sdr_noisy_mean': round(sdr_n_m, 3),
        'sdr_noisy_std': round(sdr_n_s, 3),
        'sdr_enh_mean': round(sdr_e_m, 3),
        'sdr_enh_std': round(sdr_e_s, 3),
        'delta_sdr_mean': round(sdr_d_m, 3),
        'delta_sdr_std': round(sdr_d_s, 3),
    }


def main():
    parser = argparse.ArgumentParser(description='Danh gia SI-SNR (SI-SDR) va SDR cho mo hinh CRN')
    parser.add_argument(
        '--model_path',
        default=os.path.join('Saved files', 'best_crn_model_lan4.keras'),
        type=str,
    )
    parser.add_argument('--split_file', default='./dataset_split.json', type=str)
    parser.add_argument('--chunk_sec', default=3.0, type=float)
    parser.add_argument('--n_samples', default=30, type=int, help='So mau moi cap (loai nhieu, SNR)')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--out_details', default='evaluation_details.csv', type=str)
    parser.add_argument('--out_summary', default='evaluation_summary.csv', type=str)
    args = parser.parse_args()

    # Dung SimpleNamespace nhu app.py de tranh loi tuple tu config.get_parser()
    cfg = SimpleNamespace(sr=16000, n_fft=512, hop_length=256)
    chunk_len = int(cfg.sr * args.chunk_sec)

    with open(args.split_file, 'r', encoding='utf-8') as f:
        splits = json.load(f)

    val_speech = splits['val_speech']
    val_noise = splits['val_noise']

    print(f'Dang nap mo hinh: {args.model_path}')
    model = keras.models.load_model(args.model_path)

    snr_levels = [-5.0, 0.0, 5.0, 10.0]
    interf_types = ['ESC-50', 'Speech']
    rng = random.Random(args.seed)

    details = []
    for interf_type in interf_types:
        interf_pool = val_noise if interf_type == 'ESC-50' else val_speech
        for snr_db in snr_levels:
            print(f'Dang danh gia | Nhieu: {interf_type:<6} | Input SNR: {snr_db:+.0f} dB ({args.n_samples} mau)...')
            for idx in range(args.n_samples):
                clean, clean_path = load_non_silent_chunk(val_speech, chunk_len, rng)
                noise, noise_path = load_non_silent_chunk(interf_pool, chunk_len, rng)
                noisy, clean_ref = mix_at_snr(clean, noise, snr_db)

                enhanced = enhance_audio(model, noisy, cfg)

                si_noisy = compute_si_sdr(clean_ref, noisy)
                si_enh = compute_si_sdr(clean_ref, enhanced)
                sdr_noisy = compute_sdr(clean_ref, noisy)
                sdr_enh = compute_sdr(clean_ref, enhanced)

                details.append({
                    'interf_type': interf_type,
                    'input_snr_db': snr_db,
                    'sample_idx': idx + 1,
                    'clean_file': os.path.basename(clean_path),
                    'interf_file': os.path.basename(noise_path),
                    'si_sdr_noisy': round(si_noisy, 4),
                    'si_sdr_enh': round(si_enh, 4),
                    'delta_si_sdr': round(si_enh - si_noisy, 4),
                    'sdr_noisy': round(sdr_noisy, 4),
                    'sdr_enh': round(sdr_enh, 4),
                    'delta_sdr': round(sdr_enh - sdr_noisy, 4),
                })

    # Luu chi tiet tung mau
    with open(args.out_details, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)

    # Tong hop theo (loai nhieu, SNR), theo tung SNR (gop ca 2), va trung binh chung
    summary_rows = []
    for interf_type in interf_types:
        for snr_db in snr_levels:
            grp = [r for r in details if r['interf_type'] == interf_type and r['input_snr_db'] == snr_db]
            summary_rows.append({'interf_type': interf_type, 'input_snr_db': str(snr_db), **summarize_group(grp)})

    for snr_db in snr_levels:
        grp = [r for r in details if r['input_snr_db'] == snr_db]
        summary_rows.append({'interf_type': 'ALL', 'input_snr_db': str(snr_db), **summarize_group(grp)})

    summary_rows.append({'interf_type': 'ALL', 'input_snr_db': 'OVERALL', **summarize_group(details)})

    with open(args.out_summary, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print('\n=== KET QUA TONG HOP SI-SNR (SI-SDR) & SDR (dB) ===')
    header = f"{'Loai nhieu':<10} {'SNR_in':>8} | {'SI-SDR Noisy':>12} {'Enh':>8} {'Delta':>8} | {'SDR Noisy':>10} {'Enh':>8} {'Delta':>8}"
    print(header)
    print('-' * len(header))
    for r in summary_rows:
        print(
            f"{r['interf_type']:<10} {r['input_snr_db']:>8} | "
            f"{r['si_sdr_noisy_mean']:>12.2f} {r['si_sdr_enh_mean']:>8.2f} {r['delta_si_sdr_mean']:>+8.2f} | "
            f"{r['sdr_noisy_mean']:>10.2f} {r['sdr_enh_mean']:>8.2f} {r['delta_sdr_mean']:>+8.2f}"
        )

    print(f'\nDa luu chi tiet tai: {args.out_details}')
    print(f'Da luu bang tong hop tai: {args.out_summary}')


if __name__ == '__main__':
    main()