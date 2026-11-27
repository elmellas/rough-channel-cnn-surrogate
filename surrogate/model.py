"""
U-Net encoder/decoder + FNO bottleneck + FiLM(Re, dx, dy) conditioning.

Inputs : image (256,128,C)  C = 1 (mask) or 2 (mask + signed distance)
         re (1,), dx (1,), dy (1,)
Outputs: [flow (256,128,2), press (256,128), fric (1,)]  (+ fric_flow (1,) if fric_flow_head)

With every new switch off (film_encoder, press_branch, sdf False; fric_flow_head True;
l2 = 2e-3) the layers are built in exactly the v1 order, so v1 weight files load.
"""
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Conv2D, UpSampling2D, BatchNormalization,
                                     Activation, Add, Concatenate, Lambda)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2 as L2

from .layers import FNOBlock2D, FiLM, PeriodicPadX
from .geometry import W, H

ACT = 'relu'
MODES1, MODES2 = 8, 4


def conv(x, filters, k, periodic_x, strides=1, **kw):
    """Conv2D with 'same'-sized output; x-edges wrapped when periodic_x."""
    if periodic_x and k > 1:
        x = PeriodicPadX(k // 2)(x)
        return Conv2D(filters, k, strides=strides, padding='valid', **kw)(x)
    return Conv2D(filters, k, strides=strides, padding='same', **kw)(x)


def res_block(x, filters, P, reg):
    shortcut = x
    x = conv(x, filters, 3, P, kernel_regularizer=L2(reg))
    x = BatchNormalization()(x); x = Activation(ACT)(x)
    x = conv(x, filters, 3, P, kernel_regularizer=L2(reg))
    x = BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding='same', kernel_regularizer=L2(reg))(shortcut)
    return Activation(ACT)(Add()([shortcut, x]))


def build_model(cfg, st):
    P, reg = cfg['periodic_x'], cfg['l2']
    C = 2 if cfg['sdf'] else 1

    img_in = Input((W, H, C), name='mask_input')
    re_in  = Input((1,), name='re_input')
    dx_in  = Input((1,), name='dx_input')
    inputs = [img_in, re_in, dx_in]
    if cfg['use_dy']:
        inputs.append(Input((1,), name='dy_input'))
    cond = Concatenate()(inputs[1:])
    mask = Lambda(lambda t: t[..., 0:1], name='fluid_mask')(img_in)

    def film_enc(x, n, name):
        return FiLM(n, name=name)(x, cond) if cfg['film_encoder'] else x

    # ---------------- encoder ----------------
    x = conv(img_in, 32, 3, P, kernel_regularizer=L2(reg))
    x = BatchNormalization()(x); x = Activation(ACT)(x)
    x = res_block(x, 32, P, reg);  x = film_enc(x, 32, 'film_enc1');  s1 = x      # 256x128
    x = conv(x, 32, 3, P, strides=2, kernel_regularizer=L2(reg))
    x = res_block(x, 64, P, reg);  x = film_enc(x, 64, 'film_enc2');  s2 = x      # 128x64
    x = conv(x, 64, 3, P, strides=2, kernel_regularizer=L2(reg))
    x = res_block(x, 128, P, reg); x = film_enc(x, 128, 'film_enc3'); s3 = x      # 64x32
    x = conv(x, 128, 3, P, strides=2, kernel_regularizer=L2(reg))
    x = res_block(x, 64, P, reg);  x = film_enc(x, 64, 'film_enc4');  s4 = x      # 32x16
    x = conv(x, 64, 3, P, strides=2, kernel_regularizer=L2(reg))

    # ---------------- bottleneck: FNO + FiLM ----------------
    x = FNOBlock2D(64, MODES1, MODES2, name='fno_1')(x)                          # 16x8
    x = FNOBlock2D(64, MODES1, MODES2, name='fno_2')(x)
    x = FiLM(64, name='film_bottleneck')(x, cond)
    x = tf.keras.layers.SpatialDropout2D(0.1)(x)
    bottleneck = x

    # ---------------- friction head (bottleneck) ----------------
    fh = tf.keras.layers.GlobalAveragePooling2D()(bottleneck)
    fh = Dense(64, activation=ACT, kernel_regularizer=L2(reg))(fh)
    fh = BatchNormalization()(fh)
    fric = Dense(1, activation='linear', name='fric_output', kernel_regularizer=L2(1e-4))(fh)

    # ---------------- decoder ----------------
    for skip, n, drop, name in ((s4, 64, True, 'film_dec4'), (s3, 128, True, 'film_dec3'),
                                (s2, 64, False, 'film_dec2'), (s1, 32, False, 'film_dec1')):
        x = UpSampling2D((2, 2))(x)
        x = Concatenate()([x, skip])
        x = res_block(x, n, P, reg)
        x = FiLM(n, name=name)(x, cond)
        if drop:
            x = tf.keras.layers.SpatialDropout2D(0.1)(x)
    dec = x                                                                       # 256x128x32

    x = conv(dec, 16, 3, P, activation=ACT, kernel_regularizer=L2(reg))

    # ---------------- flow output with hard no-slip ----------------
    flow_raw = conv(x, 2, 3, P, activation='linear', kernel_regularizer=L2(reg), name='flow_raw')
    mask2 = Concatenate()([mask, mask])
    wall = tf.constant([-st['mean_u'] / st['std_u'], -st['mean_v'] / st['std_v']], tf.float32)
    flow = Lambda(lambda t: t[0] * t[1] + wall * (1.0 - t[1]), name='flow_output')([flow_raw, mask2])

    # ---------------- v1 friction head from the flow ----------------
    if cfg['fric_flow_head']:
        fw = conv(flow, 16, 3, P, strides=2, activation=ACT, name='fricflow_conv1')
        fw = conv(fw, 8, 3, P, strides=2, activation=ACT, name='fricflow_conv2')
        fw = tf.keras.layers.GlobalAveragePooling2D()(fw)
        fw = Dense(16, activation=ACT, name='fricflow_dense')(fw)
        fric_flow = Dense(1, activation='linear', name='fric_flow_output')(fw)

    # ---------------- pressure ----------------
    if cfg['press_branch']:
        pb = conv(dec, 32, 3, P, activation=ACT, kernel_regularizer=L2(reg), name='press_conv1')
        pb = conv(pb, 16, 3, P, activation=ACT, kernel_regularizer=L2(reg), name='press_conv2')
        press_raw = conv(pb, 1, 3, P, activation='linear', kernel_regularizer=L2(reg),
                         name='press_output_act')
    else:
        press_raw = conv(x, 1, 3, P, activation='linear', kernel_regularizer=L2(reg),
                         name='press_output_act')
    press = tf.keras.layers.Reshape((W, H), name='press_output')(press_raw)

    outputs = [flow, press, fric] + ([fric_flow] if cfg['fric_flow_head'] else [])
    return Model(inputs, outputs, name='fracture_cnn_v2')
