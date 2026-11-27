"""
Physical quantities <-> normalised network inputs/outputs.

Used by training, evaluation and predict.py alike, so a released model always sees
its inputs exactly the way it was trained. Only numpy is needed here.

`st` is the stats dict saved with every run (see data.fit_stats). It also records which
transforms were used (re_transform, press_norm, fric_target, sdf, use_dy).
"""
import numpy as np


# ---------------------------------------------------------------- inputs
def encode_re(Re, st):
    Re = np.asarray(Re, dtype=np.float64)
    x = np.log(Re) if st['re_transform'] == 'log' else Re
    return ((x - st['re_mean']) / st['re_std']).astype(np.float32).reshape(-1, 1)


def encode_dx(dx, st):
    dx = np.asarray(dx, dtype=np.float64)
    return ((dx - st['dx_min']) / (st['dx_max'] - st['dx_min'])).astype(np.float32).reshape(-1, 1)


def encode_dy(dy, st):
    dy = np.asarray(dy, dtype=np.float64)
    return ((dy - st['dy_min']) / (st['dy_max'] - st['dy_min'])).astype(np.float32).reshape(-1, 1)


def image_input(mask, sdf, st):
    """mask, sdf: (N, W, H) -> (N, W, H, C)."""
    chans = [mask.astype(np.float32)]
    if st['sdf']:
        chans.append(sdf.astype(np.float32))
    return np.stack(chans, axis=-1)


def model_inputs(mask, sdf, Re, dx, dy, st):
    """List of arrays in the order the model expects."""
    N = len(mask)
    X = [image_input(mask, sdf, st),
         encode_re(np.broadcast_to(Re, (N,)), st),
         encode_dx(np.broadcast_to(dx, (N,)), st)]
    if st['use_dy']:
        X.append(encode_dy(np.broadcast_to(dy, (N,)), st))
    return X


# ---------------------------------------------------------------- targets
def press_scale(Re, st):
    """Mean and std used to normalise p' at this Re (arrays of shape (N,))."""
    Re = np.atleast_1d(np.asarray(Re, dtype=np.float64))
    if st['press_norm'] == 'per_re':
        lr = np.log(st['p_table_re'])
        m = np.interp(np.log(Re), lr, st['p_table_mean'])
        s = np.interp(np.log(Re), lr, st['p_table_std'])
    else:
        m = np.full(Re.shape, st['p_mean'])
        s = np.full(Re.shape, st['p_std'])
    return m.astype(np.float32), s.astype(np.float32)


def encode_flow(flow, st):
    out = np.empty_like(flow, dtype=np.float32)
    out[..., 0] = (flow[..., 0] - st['mean_u']) / st['std_u']
    out[..., 1] = (flow[..., 1] - st['mean_v']) / st['std_v']
    return out


def decode_flow(flow_n, st):
    out = np.empty_like(flow_n, dtype=np.float32)
    out[..., 0] = flow_n[..., 0] * st['std_u'] + st['mean_u']
    out[..., 1] = flow_n[..., 1] * st['std_v'] + st['mean_v']
    return out


def encode_press(p, Re, st):
    m, s = press_scale(Re, st)
    return ((p - m[:, None, None]) / s[:, None, None]).astype(np.float32)


def decode_press(p_n, Re, st):
    m, s = press_scale(Re, st)
    return (p_n * s[:, None, None] + m[:, None, None]).astype(np.float32)


def _fric_raw(f, Re, st):
    f = np.asarray(f, dtype=np.float64)
    if st['fric_target'] == 'log_fRe':
        return np.log(f * np.asarray(Re, dtype=np.float64) / 12.0)
    return np.log(f)


def encode_fric(f, Re, st):
    return ((_fric_raw(f, Re, st) - st['f_mean']) / st['f_std']).astype(np.float32)


def decode_fric(f_n, Re, st):
    y = np.asarray(f_n, dtype=np.float64) * st['f_std'] + st['f_mean']
    if st['fric_target'] == 'log_fRe':
        return (np.exp(y) * 12.0 / np.asarray(Re, dtype=np.float64)).astype(np.float32)
    return np.exp(y).astype(np.float32)


def decode_outputs(outs, Re, mask, st):
    """Model outputs -> physical u, v, p', f (and f from the flow head if present)."""
    flow = decode_flow(np.asarray(outs[0]), st)
    fluid = mask > 0.5
    flow[~fluid] = 0.0
    res = dict(u=flow[..., 0], v=flow[..., 1],
               p=decode_press(np.asarray(outs[1]), Re, st),
               f=decode_fric(np.asarray(outs[2])[:, 0], Re, st))
    if len(outs) > 3:
        res['f_flow'] = decode_fric(np.asarray(outs[3])[:, 0], Re, st)
    return res
