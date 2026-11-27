"""Custom Keras layers: SpectralConv2D, FNOBlock2D, FiLM."""
import tensorflow as tf
from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization


class SpectralConv2D(tf.keras.layers.Layer):
    def __init__(self, filters, modes1, modes2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.modes1  = modes1
        self.modes2  = modes2

    def build(self, input_shape):
        in_ch = input_shape[-1]
        self.W1_re = self.add_weight(
            'W1_re', [self.modes1, self.modes2, in_ch, self.filters],
            initializer='glorot_uniform',
            regularizer=tf.keras.regularizers.l2(1e-4))
        self.W1_im = self.add_weight(
            'W1_im', [self.modes1, self.modes2, in_ch, self.filters],
            initializer='glorot_uniform',
            regularizer=tf.keras.regularizers.l2(1e-4))
        self.W2_re = self.add_weight(
            'W2_re', [self.modes1, self.modes2, in_ch, self.filters],
            initializer='glorot_uniform',
            regularizer=tf.keras.regularizers.l2(1e-4))
        self.W2_im = self.add_weight(
            'W2_im', [self.modes1, self.modes2, in_ch, self.filters],
            initializer='glorot_uniform',
            regularizer=tf.keras.regularizers.l2(1e-4))

    def compl_mul2d(self, x, W_re, W_im):
        real_part = (
            tf.einsum('bxyc,xycf->bxyf', tf.math.real(x), W_re) -
            tf.einsum('bxyc,xycf->bxyf', tf.math.imag(x), W_im)
        )
        imag_part = (
            tf.einsum('bxyc,xycf->bxyf', tf.math.real(x), W_im) +
            tf.einsum('bxyc,xycf->bxyf', tf.math.imag(x), W_re)
        )
        return tf.complex(real_part, imag_part)

    def call(self, x):
        B  = tf.shape(x)[0]
        Nx = x.shape[1]
        Ny = x.shape[2]

        x_ft = tf.signal.rfft2d(
            tf.transpose(x, [0, 3, 1, 2]))
        x_ft = tf.transpose(x_ft, [0, 2, 3, 1])
        x_ft = tf.cast(x_ft, tf.complex64)

        x_top = x_ft[:,  :self.modes1, :self.modes2, :]
        x_bot = x_ft[:, -self.modes1:, :self.modes2, :]

        top = self.compl_mul2d(x_top, self.W1_re, self.W1_im)
        bot = self.compl_mul2d(x_bot, self.W2_re, self.W2_im)

        pad_mid_x = Nx - 2 * self.modes1
        pad_mid_y = Ny // 2 + 1 - self.modes2

        zeros_y_top = tf.zeros([B, self.modes1, pad_mid_y, self.filters], dtype=tf.complex64)
        zeros_y_bot = tf.zeros([B, self.modes1, pad_mid_y, self.filters], dtype=tf.complex64)
        zeros_mid   = tf.zeros([B, pad_mid_x,   Ny // 2 + 1, self.filters], dtype=tf.complex64)

        top_padded = tf.concat([top, zeros_y_top], axis=2)
        bot_padded = tf.concat([bot, zeros_y_bot], axis=2)
        out_ft     = tf.concat([top_padded, zeros_mid, bot_padded], axis=1)

        out = tf.math.real(
            tf.signal.irfft2d(
                tf.transpose(out_ft, [0, 3, 1, 2])
            )
        )
        out = tf.transpose(out, [0, 2, 3, 1])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'modes1': self.modes1, 'modes2': self.modes2})
        return config


class FNOBlock2D(tf.keras.layers.Layer):
    def __init__(self, filters, modes1, modes2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.modes1  = modes1
        self.modes2  = modes2

    def build(self, input_shape):
        self.spectral = SpectralConv2D(self.filters, self.modes1, self.modes2)
        self.conv     = Conv2D(self.filters, 1, padding='same', use_bias=True)
        self.bn       = BatchNormalization()

    def call(self, x, training=False):
        return tf.keras.activations.relu(
            self.bn(self.spectral(x) + self.conv(x), training=training)
        )

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'modes1': self.modes1, 'modes2': self.modes2})
        return config


class FiLM(tf.keras.layers.Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.gamma_dense = Dense(self.filters, bias_initializer='ones')
        self.beta_dense  = Dense(self.filters, bias_initializer='zeros')

    def call(self, x, conditioning):
        gamma = tf.reshape(self.gamma_dense(conditioning), (-1, 1, 1, self.filters))
        beta  = tf.reshape(self.beta_dense(conditioning),  (-1, 1, 1, self.filters))
        return gamma * x + beta

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


class PeriodicPadX(tf.keras.layers.Layer):
    """Pad x (axis 1) by wrapping around (periodic channel) and y (axis 2) with zeros (walls)."""
    def __init__(self, pad, **kwargs):
        super().__init__(**kwargs)
        self.pad = pad

    def call(self, x):
        p = self.pad
        x = tf.concat([x[:, -p:], x, x[:, :p]], axis=1)
        return tf.pad(x, [[0, 0], [0, 0], [p, p], [0, 0]])

    def get_config(self):
        config = super().get_config()
        config.update({'pad': self.pad})
        return config
