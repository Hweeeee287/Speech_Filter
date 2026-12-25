import os
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import keras
from config import get_parser
from dataset import build_datasets
from model import build_crn_model

def save_loss_plot(history, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss (L1)')
    plt.plot(history.history['val_loss'], label='Validation Loss (L1)')
    plt.title('Qua trinh huan luyen mo hinh CRN Speech Enhancement')
    plt.xlabel('Epoch')
    plt.ylabel('Magnitude L1 Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def main():
    cfg = get_parser()
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

 
    train_ds, val_ds, n_train, n_val = build_datasets(cfg)
    steps_per_epoch = max(1, n_train // cfg.batch_size)
    val_steps = max(1, n_val // cfg.batch_size)

    freq_bins = cfg.n_fft // 2
    model = build_crn_model(freq_bins=freq_bins, drop_rate=cfg.drop_rate)


    optimizer = keras.optimizers.AdamW(
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.MeanAbsoluteError()
    )


    best_model_path = os.path.join(cfg.checkpoint_dir, 'best_crn_model.keras')
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=cfg.early_stop,
            restore_best_weights=True,
            verbose=1
        )
    ]

    print(f"Bat dau train | Steps/epoch: {steps_per_epoch} | Val steps: {val_steps}")
    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=val_steps,
        epochs=cfg.epochs,
        callbacks=callbacks
    )

    plot_path = os.path.join(cfg.checkpoint_dir, 'loss_curve.png')
    save_loss_plot(history, plot_path)
    print(f"Hoan tat! Model tot nhat luu tai: {best_model_path}")
    print(f"Bieu do loss luu tai: {plot_path}")

if __name__ == '__main__':
    main()