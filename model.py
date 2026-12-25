import keras
from keras import layers, models

def build_crn_model(freq_bins=256, drop_rate=0.5):
    """
    Xây dựng mạng Convolutional Recurrent Network (CRN) kết hợp Time-Frequency Masking.
    Input shape: (Batch, Time, 256, 1) 
    """
    inputs = layers.Input(shape=(None, freq_bins, 1), name='noisy_spectrogram')

    e1 = layers.Conv2D(16, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(inputs)
    e1 = layers.BatchNormalization()(e1)
    e1 = layers.ELU()(e1)

    e2 = layers.Conv2D(32, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(e1)
    e2 = layers.BatchNormalization()(e2)
    e2 = layers.ELU()(e2)


    e3 = layers.Conv2D(64, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(e2)
    e3 = layers.BatchNormalization()(e3)
    e3 = layers.ELU()(e3)


    e4 = layers.Conv2D(128, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(e3)
    e4 = layers.BatchNormalization()(e4)
    e4 = layers.ELU()(e4)


    bottleneck_dim = (freq_bins // 16) * 128
    rnn_in = layers.Reshape((-1, bottleneck_dim))(e4)

    rnn_out = layers.LSTM(512, return_sequences=True, dropout=drop_rate)(rnn_in)
    rnn_out = layers.LSTM(512, return_sequences=True, dropout=drop_rate)(rnn_out)


    rnn_proj = layers.Dense(bottleneck_dim, activation='elu')(rnn_out)
    d_in = layers.Reshape((-1, freq_bins // 16, 128))(rnn_proj)


    d4 = layers.Concatenate(axis=-1)([d_in, e4])
    d4 = layers.Conv2DTranspose(64, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(d4)
    d4 = layers.BatchNormalization()(d4)
    d4 = layers.ELU()(d4)


    d3 = layers.Concatenate(axis=-1)([d4, e3])
    d3 = layers.Conv2DTranspose(32, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(d3)
    d3 = layers.BatchNormalization()(d3)
    d3 = layers.ELU()(d3)


    d2 = layers.Concatenate(axis=-1)([d3, e2])
    d2 = layers.Conv2DTranspose(16, kernel_size=(1, 3), strides=(1, 2), padding='same', use_bias=False)(d2)
    d2 = layers.BatchNormalization()(d2)
    d2 = layers.ELU()(d2)


    d1 = layers.Concatenate(axis=-1)([d2, e1])
    irm_mask = layers.Conv2DTranspose(
        1, kernel_size=(1, 3), strides=(1, 2), padding='same', activation='sigmoid', name='irm_mask'
    )(d1)


    cleaned_mag = layers.Multiply(name='cleaned_spectrogram')([inputs, irm_mask])

    model = models.Model(inputs=inputs, outputs=cleaned_mag, name='CRN_Speech_Enhancement')
    return model

if __name__ == '__main__':
    test_model = build_crn_model(freq_bins=256, drop_rate=0.5)
    test_model.summary()