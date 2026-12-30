import argparse


def build_parser(add_help=True):#Just added on 30/12 to avoid conflict with sys.argv when using get_parser() in app.py
    parser = argparse.ArgumentParser(
        description='Loc nhieu tieng noi bang mang CRN (Speech Enhancement)',
        add_help=add_help,
    )
    
    parser.add_argument('--batch_size', default=8, type=int, help='batch size')
    parser.add_argument('--lr', default=0.0001, type=float, help='learning rate init')
    parser.add_argument('--drop_rate', default=0.5, type=float, help='dropout rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay')
    parser.add_argument('--epochs', type=int, default=35, help='number of total epochs to run')
    parser.add_argument('--early_stop', type=int, default=12, help='patience epochs for early stopping')

    
    parser.add_argument('--speech_dir', default='./LibriSpeech', type=str, help='Thu muc chua file LibriSpeech')
    parser.add_argument('--noise_dir', default='./ESC-50-master', type=str, help='Thu muc chua file ESC-50-master')
    parser.add_argument('--processed_noise_dir', default='./data_processed/noise_16k', type=str, help='Thu muc luu nhieu da chuyen ve 16kHz')
    parser.add_argument('--split_file', default='./dataset_split.json', type=str, help='File JSON luu danh sach train/val')
    parser.add_argument('--checkpoint_dir', default='./checkpoints', type=str, help='Thu muc luu trong so model')

    
    parser.add_argument('--sr', default=16000, type=int, help='Tan so lay mau chuan/Sample rate (Hz)')
    parser.add_argument('--chunk_sec', default=3.0, type=float, help='Do dai moi doan cat train (giay)')
    parser.add_argument('--n_fft', default=512, type=int, help='Kich thuoc cua so bien doi FFT')
    parser.add_argument('--hop_length', default=256, type=int, help='Buoc nhay khung STFT')
    return parser


def get_parser():
    cfg, _ = build_parser().parse_known_args()
    return cfg