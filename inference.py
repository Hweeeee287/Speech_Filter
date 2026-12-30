import argparse
import math
import os
import sys
import numpy as np
import soundfile as sf
import tensorflow as tf
import keras
from scipy.signal import resample_poly

try:
    from config import build_parser as build_base_parser
except ImportError:
    from config import get_parser
    build_base_parser = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT_DIR = './checkpoints'


def resample_if_needed(audio, orig_sr, target_sr):
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f'Tan so lay mau khong hop le: orig_sr={orig_sr}, target_sr={target_sr}')

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) == 0:
        return audio

    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    if orig_sr != target_sr:
        gcd = math.gcd(int(orig_sr), int(target_sr))
        audio = resample_poly(audio, int(target_sr) // gcd, int(orig_sr) // gcd).astype(np.float32)

    # Dong bo rang buoc bien do <= 1.0 nhu mix_at_snr trong dataset.py (tranh overshoot sau resample)
    max_val = float(np.max(np.abs(audio)))
    if max_val > 1.0:
        audio = audio / max_val
    return audio.astype(np.float32)


def _get_expected_freq_bins(model):
    input_shape = getattr(model, 'input_shape', None)
    if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 3:
        if isinstance(input_shape[0], (list, tuple)):
            input_shape = input_shape[0]
        if len(input_shape) == 4 and isinstance(input_shape[2], int):
            return input_shape[2]
    return None


def _enhance_single_segment(model, wav_seg, n_fft, hop_length):
    orig_len = len(wav_seg)
    freq_bins = n_fft // 2

    # Pad dau 1 hop de loai bo suy giam bien do o hop_length mau dau tien (16 ms @ 16 kHz)
    padded_wav = np.pad(wav_seg, (hop_length, 0), mode='constant')
    noisy_tensor = tf.convert_to_tensor(padded_wav, dtype=tf.float32)

    noisy_stft = tf.signal.stft(
        noisy_tensor, frame_length=n_fft, frame_step=hop_length, pad_end=True
    )
    noisy_mag = tf.abs(noisy_stft)
    noisy_phase = tf.math.angle(noisy_stft)

    model_input = noisy_mag[:, :freq_bins][tf.newaxis, ..., tf.newaxis]
    pred_out = model(model_input, training=False)
    pred_mag_256 = tf.cast(pred_out[0, ..., 0], tf.float32)

    # Dem 0 cho bin Nyquist (8 kHz) de khop chieu 257 bin khi iSTFT
    nyquist_pad = tf.zeros_like(pred_mag_256[:, :1])
    pred_mag_257 = tf.concat([pred_mag_256, nyquist_pad], axis=-1)

    real_part = pred_mag_257 * tf.cos(noisy_phase)
    imag_part = pred_mag_257 * tf.sin(noisy_phase)
    enhanced_stft = tf.complex(real_part, imag_part)

    enhanced_wav = tf.signal.inverse_stft(
        enhanced_stft,
        frame_length=n_fft,
        frame_step=hop_length,
        window_fn=tf.signal.inverse_stft_window_fn(hop_length),
    ).numpy()

    enhanced_wav = enhanced_wav[hop_length : hop_length + orig_len]
    return np.nan_to_num(enhanced_wav, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def enhance_audio(model, noisy_wav, cfg, peak_limit=0.99, chunk_sec=30.0, overlap_sec=2.0):
    if not (0.0 < peak_limit <= 1.0):
        raise ValueError(f'peak_limit phai nam trong (0, 1], nhan duoc: {peak_limit}')

    n_fft = int(cfg.n_fft)
    hop_length = int(cfg.hop_length)
    sr = int(getattr(cfg, 'sr', 16000))

    if n_fft <= 0 or n_fft % 2 != 0:
        raise ValueError(f'n_fft phai la so nguyen duong chan, nhan duoc: {n_fft}')
    if hop_length <= 0 or hop_length > n_fft:
        raise ValueError(f'hop_length khong hop le ({hop_length}) voi n_fft={n_fft}')

    freq_bins = n_fft // 2
    expected_bins = _get_expected_freq_bins(model)
    if expected_bins is not None and freq_bins != expected_bins:
        raise ValueError(
            f'Lech chieu tan so: n_fft//2={freq_bins} nhung mo hinh yeu cau {expected_bins} bins'
        )

    noisy_wav = np.asarray(noisy_wav, dtype=np.float32)
    if noisy_wav.ndim > 1:
        noisy_wav = np.mean(noisy_wav, axis=1)
    orig_len = len(noisy_wav)
    if orig_len == 0:
        return noisy_wav

    noisy_wav = np.nan_to_num(noisy_wav, nan=0.0, posinf=1.0, neginf=-1.0)

    # Xu ly mot luot voi file ngan (khong doi logic so voi danh gia); chia doan co overlap cho file dai
    chunk_len = int(sr * chunk_sec) if (chunk_sec is not None and chunk_sec > 0) else 0
    if chunk_len == 0 or orig_len <= chunk_len:
        enhanced_wav = _enhance_single_segment(model, noisy_wav, n_fft, hop_length)
    else:
        overlap_len = max(0, int(sr * overlap_sec))
        overlap_len = min(overlap_len, chunk_len // 2)
        step = chunk_len - overlap_len

        out = np.zeros(orig_len, dtype=np.float32)
        weight_sum = np.zeros(orig_len, dtype=np.float32)

        start = 0
        while start < orig_len:
            end = min(start + chunk_len, orig_len)
            seg_len = end - start
            seg_enh = _enhance_single_segment(model, noisy_wav[start:end], n_fft, hop_length)

            win = np.ones(seg_len, dtype=np.float32)
            if overlap_len >= 2:
                if start > 0:
                    fade_in_len = min(overlap_len, seg_len)
                    win[:fade_in_len] *= np.linspace(0.0, 1.0, fade_in_len, dtype=np.float32)
                if end < orig_len:
                    fade_out_len = min(overlap_len, seg_len)
                    win[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)

            out[start:end] += seg_enh * win
            weight_sum[start:end] += win

            if end >= orig_len:
                break
            start += step

        enhanced_wav = np.divide(
            out,
            np.maximum(weight_sum, 1e-8),
            out=np.zeros_like(out),
            where=weight_sum > 0,
        ).astype(np.float32)

    max_val = float(np.max(np.abs(enhanced_wav)))
    if max_val > peak_limit:
        enhanced_wav = enhanced_wav / max_val * peak_limit

    return enhanced_wav.astype(np.float32)


def resolve_model_path(explicit_path, checkpoint_dir):
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(f'Khong tim thay mo hinh tai: {explicit_path}')
        return explicit_path

    candidates = [os.path.join(checkpoint_dir, 'best_crn_model.keras')]
    is_default_ckpt = os.path.normpath(checkpoint_dir) == os.path.normpath(DEFAULT_CHECKPOINT_DIR)
    if is_default_ckpt:
        candidates.extend([
            os.path.join(BASE_DIR, 'Saved files', 'best_crn_model_lan4.keras'),
            os.path.join(BASE_DIR, 'best_crn_model_lan4.keras'),
        ])

    for path in candidates:
        if os.path.isfile(path):
            if path != candidates[0]:
                print(f'[Luu y] Khong thay {candidates[0]}, tu dong dung checkpoint: {path}')
            return path

    checked = ', '.join(candidates)
    raise FileNotFoundError(f'Khong tim thay file checkpoint (.keras). Da kiem tra: {checked}')


def _add_inference_args(parser):
    parser.add_argument('--input_wav', required=True, type=str, help='Duong dan file am thanh nhieu')
    parser.add_argument('--output_wav', default='./enhanced_output.wav', type=str, help='Duong dan luu file da loc')
    parser.add_argument(
        '--model_path',
        default=None,
        type=str,
        help='Duong dan file .keras (mac dinh uu tien <checkpoint_dir>/best_crn_model.keras)',
    )
    parser.add_argument(
        '--peak_limit',
        default=0.99,
        type=float,
        help='Gioi han bien do dinh dau ra (mac dinh 0.99 de tranh sat tran 0 dBFS)',
    )
    parser.add_argument(
        '--infer_chunk_sec',
        default=30.0,
        type=float,
        help='Do dai moi doan chia nho khi loc file dai (giay, 0 de tat)',
    )
    parser.add_argument(
        '--infer_overlap_sec',
        default=2.0,
        type=float,
        help='Do dai vung chong lap crossfade giua cac doan (giay)',
    )
    return parser


def parse_args(argv=None):
    if build_base_parser is not None:
        parser = argparse.ArgumentParser(
            parents=[build_base_parser(add_help=False)],
            description='Loc nhieu file am thanh bang mo hinh CRN da huan luyen',
        )
        _add_inference_args(parser)
        return parser.parse_args(argv)

    # Tuong thich nguoc neu dang dung config.py cu chi co get_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    inf_parser = argparse.ArgumentParser(
        description='Loc nhieu file am thanh bang mo hinh CRN da huan luyen'
    )
    _add_inference_args(inf_parser)
    if '-h' in raw_argv or '--help' in raw_argv:
        inf_parser.print_help()
        raise SystemExit(0)
    cfg = get_parser()
    inf_args, _ = inf_parser.parse_known_args(raw_argv)
    for k, v in vars(inf_args).items():
        setattr(cfg, k, v)
    return cfg


def main(argv=None):
    args = parse_args(argv)

    if not os.path.isfile(args.input_wav):
        raise FileNotFoundError(f'Khong tim thay file am thanh dau vao: {args.input_wav}')
    if not (0.0 < args.peak_limit <= 1.0):
        raise ValueError(f'--peak_limit phai nam trong (0, 1], nhan duoc: {args.peak_limit}')

    model_path = resolve_model_path(args.model_path, args.checkpoint_dir)
    print(f'Dang nap mo hinh tu: {model_path}')
    model = keras.models.load_model(model_path)

    audio, sr = sf.read(args.input_wav, dtype='float32')
    if audio.size == 0:
        raise ValueError(f'File am thanh dau vao bi rong: {args.input_wav}')
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio_16k = resample_if_needed(audio, sr, args.sr)

    print('Dang tien hanh loc nhieu...')
    cleaned_audio = enhance_audio(
        model,
        audio_16k,
        args,
        peak_limit=args.peak_limit,
        chunk_sec=args.infer_chunk_sec,
        overlap_sec=args.infer_overlap_sec,
    )

    out_dir = os.path.dirname(os.path.abspath(args.output_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(args.output_wav, cleaned_audio, args.sr)
    print(f'Xong! Da xuat file am thanh sach tai: {args.output_wav}')


if __name__ == '__main__':
    main()