import json
import random
import numpy as np
import soundfile as sf
import tensorflow as tf

def load_chunk(file_path, target_len, rng):
    audio, _ = sf.read(file_path, dtype='float32') 
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) >= target_len:
        start = rng.randint(0, len(audio) - target_len)
        return audio[start : start + target_len]
    else:
        pad_width = target_len - len(audio)
        return np.pad(audio, (0, pad_width), mode='constant')
    
def mix_at_snr(clean, noise, snr_db):
    eps = 1e-8
    p_clean = np.mean(clean ** 2) + eps
    p_noise = np.mean(noise ** 2) + eps

    scale = np.sqrt(p_clean / (p_noise * (10.0 ** (snr_db / 10.0))))
    noisy = clean + scale * noise
    
    max_val = np.max(np.abs(noisy))
    if max_val > 1.0:
        noisy = noisy / max_val
        clean = clean / max_val
    return noisy.astype(np.float32), clean.astype(np.float32)

def build_datasets(cfg):
    with open(cfg.split_file, 'r', encoding='utf-8') as f:
        splits = json.load(f)

    chunk_len = int(cfg.sr * cfg.chunk_sec)
    freq_bins = cfg.n_fft // 2

    def make_generator(speech_list, noise_list, is_train):
        def generator():
            rng = random.Random() if is_train else random.Random(42)
            while True:
                clean_path = rng.choice(speech_list)
                clean = load_chunk(clean_path, chunk_len, rng)

                if rng.random() < 0.5 and len(noise_list) > 0:
                    interf_path = rng.choice(noise_list)
                else:
                    interf_path = rng.choice(speech_list)

                noise = load_chunk(interf_path, chunk_len, rng)
                snr_db = rng.uniform(-5.0, 15.0) if is_train else rng.choice([0.0, 5.0, 10.0])

                noisy, clean = mix_at_snr(clean, noise, snr_db)
                yield noisy, clean
        
        return generator

    def wav_to_mag(noisy_wav, clean_wav):
        noisy_stft = tf.signal.stft(noisy_wav, frame_length=cfg.n_fft, frame_step=cfg.hop_length, pad_end=True)
        clean_stft = tf.signal.stft(clean_wav, frame_length=cfg.n_fft, frame_step=cfg.hop_length, pad_end=True)

        noisy_mag = tf.expand_dims(tf.abs(noisy_stft)[..., :freq_bins], axis=-1)
        clean_mag = tf.expand_dims(tf.abs(clean_stft)[..., :freq_bins], axis=-1)
        return noisy_mag, clean_mag

    out_put_sig = (
        tf.TensorSpec(shape=(chunk_len,), dtype=tf.float32),
        tf.TensorSpec(shape=(chunk_len,), dtype=tf.float32),
    )

    train_ds = (
        tf.data.Dataset.from_generator(
            make_generator(splits['train_speech'], splits['train_noise'], is_train=True),
            output_signature=out_put_sig
        )
        .map(wav_to_mag, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(cfg.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_generator(
            make_generator(splits['val_speech'], splits['val_noise'], is_train=False),
            output_signature=out_put_sig
        )
        .map(wav_to_mag, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(cfg.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds, len(splits['train_speech']), len(splits['val_speech'])
