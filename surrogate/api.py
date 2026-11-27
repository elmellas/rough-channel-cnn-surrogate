"""
Stand-alone use of a trained model (what collaborators need).

    from surrogate.api import Surrogate
    sm  = Surrogate.load('weights')                       # model.weights.h5 + model.json
    res = sm.predict_surface('examples/surface_q3.dat', re=[100, 300, 500, 1000])
    res['f'], res['u'], res['v'], res['p'], res['H_hyd']
"""
import datetime
import json
import os

import numpy as np

from . import encoding as enc
from .geometry import W, load_surface, normalise_surface, choose_n_tiles, build_mask, signed_distance, check_inputs


def setup_gpu():
    """Use GPU memory on demand (call before anything else uses TensorFlow). Works without a GPU too."""
    import tensorflow as tf
    for g in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    return tf.config.list_physical_devices('GPU')


class Surrogate:
    def __init__(self, model, cfg, st):
        self.model, self.cfg, self.st = model, cfg, st

    @classmethod
    def load(cls, folder='weights'):
        from .model import build_model
        with open(os.path.join(folder, 'model.json')) as f:
            meta = json.load(f)
        model = build_model(meta['config'], meta['stats'])
        model.load_weights(os.path.join(folder, 'model.weights.h5'))
        return cls(model, meta['config'], meta['stats'])

    @staticmethod
    def load_walls(surface):
        """CSV path or (x, top, bottom) arrays -> normalised walls (mean gap 1, centred, x from 0)."""
        x, top, bot = load_surface(surface) if isinstance(surface, str) else map(np.asarray, surface)
        x, top, bot, gap = normalise_surface(np.asarray(x, float), np.asarray(top, float), np.asarray(bot, float))
        if abs(gap - 1.0) > 1e-3:
            print(f'geometry scaled by its mean gap {gap:g} (model units: mean gap = 1)')
        return x, top, bot

    def window_length(self):
        """Length of the model input window in mean gaps (centre of the training range)."""
        return 0.5 * (self.st['dx_min'] + self.st['dx_max']) * (W - 1)

    def geometry(self, surface, n_tiles=None, periodic=True, quiet=False):
        """surface: CSV path or (x, top, bottom) arrays for one period."""
        x, top, bot = self.load_walls(surface) if not quiet else normalise_surface(*map(np.asarray, surface))[:3]
        period = x[-1] - x[0] + (x[1] - x[0])
        n_tiles = n_tiles or choose_n_tiles(period, self.st['dx_min'], self.st['dx_max'])
        geo = build_mask(x, top, bot, n_tiles)
        geo['sdf'] = signed_distance(geo['mask'], geo['dx'], geo['dy'], self.cfg['periodic_x'])
        geo['reliable'] = check_inputs(top, bot, geo, self.st, periodic=periodic)
        if not geo['reliable']:
            print('WARNING: geometry far outside the training range -> prediction NOT reliable')
        return geo

    def predict_geometry(self, geo, re):
        re = np.atleast_1d(np.asarray(re, dtype=np.float64))
        lo, hi = self.st['Re_range']
        if re.min() < lo or re.max() > hi:
            print(f'warning: Re outside the training range [{lo:g}, {hi:g}] — extrapolation')
        N = len(re)
        mask = np.repeat(geo['mask'][None], N, 0)
        sdf = np.repeat(geo['sdf'][None], N, 0)
        X = enc.model_inputs(mask, sdf, re, geo['dx'], geo['dy'], self.st)
        outs = [np.asarray(o) for o in self.model(X, training=False)]
        res = enc.decode_outputs(outs, re, mask, self.st)
        fluid = geo['mask'] > .5
        res['u_b'] = np.array([res['u'][i][fluid].mean() for i in range(N)])
        res['Re'] = re
        res['fRe_12'] = res['f'] * re / 12.0
        # hydraulic aperture from the model at Re = 100 (same definition as the data checks)
        r100 = enc.decode_outputs([np.asarray(o) for o in self.model(
            enc.model_inputs(geo['mask'][None], geo['sdf'][None], [100.0], geo['dx'], geo['dy'], self.st),
            training=False)], np.array([100.0]), geo['mask'][None], self.st)
        ub100 = r100['u'][0][fluid].mean()
        res['H_hyd'] = float(np.sqrt(12 * ub100 / (100 * r100['f'][0])))
        res['Re_h'] = res['u_b'] * res['H_hyd'] * re
        res['f_h'] = res['f'] * res['H_hyd'] / res['u_b'] ** 2
        return res

    def predict_surface(self, surface, re=(100, 300, 500, 1000), n_tiles=None, windows='auto', n_windows=None):
        """Predict one geometry. Periods longer than the model window (~7.5 mean gaps) are split into
        windows (windows='auto'), see predict_windows. windows=False forces a single (squeezed) image; n_windows = minimum number of windows."""
        x, top, bot = self.load_walls(surface)
        period = x[-1] - x[0] + (x[1] - x[0])
        if windows == 'auto':
            windows = period > 1.03 * self.st['dx_max'] * (W - 1)
        if windows:
            return self.predict_windows(x, top, bot, re, n_windows)
        geo = self.geometry((x, top, bot), n_tiles, quiet=True)
        res = self.predict_geometry(geo, re)
        res['geo'] = geo
        res['reliable'] = geo['reliable']
        res['mode'] = 'single'
        return res

    def predict_windows(self, x, top, bot, re, n_windows=None):
        """Long period P: m >= P / L windows starting at k P/m (m raised until they cover the domain), each exactly L of its OWN mean gaps
        long (so it is at the training resolution after local rescaling). Each window is predicted as if periodic, in its own
        units (local mean gap g_i). At the same flow rate Q the local Re is the same, and pressure drops add in
        series: f = mean_i f_i / g_i^3 (global units: mean gap 1, bulk velocity 1). Approximation: the flow at
        the window ends and structures longer than L are not exact."""
        re = np.atleast_1d(np.asarray(re, dtype=np.float64))
        dx0 = x[1] - x[0]
        P = x[-1] - x[0] + dx0
        L = self.window_length()
        def cut(x0):                                    # window at x0, exactly L of its own mean gaps long
            ell = L
            for _ in range(20):
                xw = np.arange(int(round(ell / dx0))) * dx0
                tk = np.interp(x0 + xw, x - x[0], top, period=P)
                bk = np.interp(x0 + xw, x - x[0], bot, period=P)
                g = float(np.mean(tk - bk))
                if abs(ell - L * g) < dx0:
                    break
                ell = min(L * g, P)
            return xw, tk, bk, g

        m = max(int(np.ceil(P / L)), n_windows or 0)
        while True:                                     # every window must cover its segment P/m
            seg = P / m
            cuts = [cut(k * seg) for k in range(m)]
            if min(c[0][-1] + dx0 for c in cuts) >= seg or m > 4 * P / L + (n_windows or 0):
                break
            m += 1
        res_re = np.unique(np.concatenate([re, [100.0]]))
        wins, fw, ok = [], [], True
        print(f'period {P:.1f} mean gaps > model window {L:.1f}: {m} windows of {L:.1f} local mean gaps (approximation)')
        for k, (xw, tk, bk, g) in enumerate(cuts):
            x0 = k * seg
            yc = float(np.mean(tk + bk)) / 2
            geo = self.geometry((xw, tk, bk), n_tiles=1, periodic=False, quiet=True)
            ok &= geo['reliable']
            r = self.predict_geometry(geo, res_re)
            fw.append(r['f'] / g ** 3)                  # pressure drop per length, global units
            wins.append(dict(x0=x0, g=g, yc=yc, geo=geo,
                             u=r['u'] / g, v=r['v'] / g, p=r['p'] / g ** 2,      # global units
                             x=x0 + geo['x_grid'] * g, y=yc + geo['y_grid'] * g))
        fw = np.array(fw)                               # (m, len(res_re))
        f_all = fw.mean(0)
        idx = np.searchsorted(res_re, re)
        f = f_all[idx]
        H_hyd = float(np.sqrt(12.0 / (100.0 * f_all[np.searchsorted(res_re, 100.0)])))
        for w in wins:
            for key in ('u', 'v', 'p'):
                w[key] = w[key][idx]
        if not ok:
            print('WARNING: some windows far outside the training range -> prediction NOT reliable')
        return dict(mode='windows', Re=re, f=f, f_windows=fw[:, idx], fRe_12=f * re / 12.0,
                    H_hyd=H_hyd, Re_h=H_hyd * re, f_h=f * H_hyd, u_b=np.ones_like(re),
                    windows=wins, segment=seg, period=P, x_wall=x - x[0], top=top, bot=bot,
                    reliable=bool(ok))


def export_release(model, cfg, st, folder='weights', extra=None):
    """Write model.weights.h5 + model.json (config, normalisation stats, metadata)."""
    import tensorflow as tf
    os.makedirs(folder, exist_ok=True)
    model.save_weights(os.path.join(folder, 'model.weights.h5'))
    meta = dict(config=cfg, stats=st,
                info=dict(date=datetime.date.today().isoformat(), tensorflow=tf.__version__,
                          **(extra or {})))
    with open(os.path.join(folder, 'model.json'), 'w') as f:
        json.dump(meta, f, indent=2, default=float)
    print(f'Release written to {folder}/ (model.weights.h5, model.json)')
