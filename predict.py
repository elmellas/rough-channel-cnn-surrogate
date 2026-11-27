"""
Predict u, v, p' and friction factor f for a periodic rough channel.

Usage:
    python predict.py examples/surface_q3.dat --re 100 300 500 1000
    python predict.py my_surface.dat --re 500 --out results/ --no-plots

Input: CSV with columns x,top,bottom — one period, any length unit (rescaled internally so the mean gap = 1).
Periods longer than the model window (~7.5 mean gaps) are predicted in windows (approximation, see README).
"""
import argparse
import os

import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('surface', help='CSV with columns x,top,bottom (one period)')
    ap.add_argument('--re', type=float, nargs='+', default=[100, 300, 500, 1000])
    ap.add_argument('--weights', default='weights', help='folder with model.weights.h5 + model.json')
    ap.add_argument('--tiles', type=int, default=None, help='periods along x (default: auto)')
    ap.add_argument('--out', default='results')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--windows', type=int, default=None,
                    help='long periods: minimum number of windows (default: as few as cover the domain)')
    ap.add_argument('--no-windows', action='store_true',
                    help='never split long periods into windows (squeezes them: NOT reliable)')
    return ap.parse_args()


def plot(res, name, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    geo = res['geo']
    fluid = geo['mask'] > 0
    ext = [geo['x_grid'][0], geo['x_grid'][-1], geo['y_grid'][0], geo['y_grid'][-1]]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.imshow(geo['mask'].T, origin='lower', aspect='auto', cmap='gray', extent=ext)
    ax.plot(geo['x_grid'], geo['y_top'], 'r-', lw=1)
    ax.plot(geo['x_grid'], geo['y_bot'], 'b-', lw=1)
    for k in range(1, geo['n_tiles']):
        ax.axvline(k * geo['period'], color='orange', ls='--', lw=0.8)
    ax.set_title(f'{name} — model input ({geo["n_tiles"]} periods, white = fluid)')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f'{name}_geometry.png'), dpi=150); plt.close(fig)

    n = len(res['Re'])
    fig, axes = plt.subplots(n, 3, figsize=(18, 3 * n), squeeze=False)
    for i, Re in enumerate(res['Re']):
        for j, key in enumerate(('u', 'v', 'p')):
            vis = res[key][i].astype(float); vis[~fluid] = np.nan
            im = axes[i, j].imshow(vis.T, origin='lower', aspect='auto', cmap='RdBu_r', extent=ext)
            fig.colorbar(im, ax=axes[i, j])
            axes[i, j].plot(geo['x_grid'], geo['y_top'], 'k-', lw=0.8)
            axes[i, j].plot(geo['x_grid'], geo['y_bot'], 'k-', lw=0.8)
            axes[i, j].set_title(f"{key}   Re={Re:g}   f={res['f'][i]:.4f}")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f'{name}_fields.png'), dpi=150); plt.close(fig)


def plot_windows(res, name, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seg, P = res['segment'], res['period']
    n = len(res['Re'])
    fig, axes = plt.subplots(n, 3, figsize=(min(6 + 1.2 * P, 40), 3 * n), squeeze=False)
    for i, Re in enumerate(res['Re']):
        for j, key in enumerate(('u', 'v', 'p')):
            ax = axes[i, j]
            lo = min(np.nanmin(np.where(w['geo']['mask'] > 0, w[key][i], np.nan)) for w in res['windows'])
            hi = max(np.nanmax(np.where(w['geo']['mask'] > 0, w[key][i], np.nan)) for w in res['windows'])
            for w in res['windows']:
                keep = w['x'] <= w['x0'] + seg + 1e-9             # each window over its own segment (windows overlap)
                vis = np.where(w['geo']['mask'] > 0, w[key][i], np.nan)[keep]
                im = ax.pcolormesh(w['x'][keep], w['y'], vis.T, cmap='RdBu_r', vmin=lo, vmax=hi, shading='auto')
                ax.axvline(w['x0'], color='orange', ls='--', lw=0.6)
            ax.plot(res['x_wall'], res['top'], 'k-', lw=0.8); ax.plot(res['x_wall'], res['bot'], 'k-', lw=0.8)
            ax.set_xlim(0, P)
            fig.colorbar(im, ax=ax)
            ax.set_title(f"{key}   Re={Re:g}   f={res['f'][i]:.4f}   ({len(res['windows'])} windows)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f'{name}_fields.png'), dpi=120); plt.close(fig)


def main():
    args = parse_args()
    from surrogate.api import setup_gpu
    setup_gpu()
    from surrogate.api import Surrogate

    sm = Surrogate.load(args.weights)
    res = sm.predict_surface(args.surface, re=args.re, n_tiles=args.tiles,
                             windows=False if args.no_windows else 'auto', n_windows=args.windows)
    name = os.path.splitext(os.path.basename(args.surface))[0]
    os.makedirs(args.out, exist_ok=True)
    out_npz = os.path.join(args.out, f'{name}_pred.npz')

    if res['mode'] == 'windows':
        print(f'{name}: period {res["period"]:.2f} mean gaps, {len(res["windows"])} windows, '
              f'hydraulic aperture H_hyd={res["H_hyd"]:.4f}')
        for i, (Re, f, fr) in enumerate(zip(res['Re'], res['f'], res['fRe_12'])):
            print(f'  Re={Re:6g}   f={f:.5f}   f*Re/12={fr:.3f}   '
                  f'(windows: {" ".join(f"{v:.4f}" for v in res["f_windows"][:, i])})')
        extra = {}
        for k, w in enumerate(res['windows']):
            extra.update({f'w{k}_{q}': w[q] for q in ('u', 'v', 'p', 'x', 'y')})
            extra[f'w{k}_mask'] = w['geo']['mask']
        np.savez(out_npz, Re=res['Re'], f=res['f'], f_windows=res['f_windows'], H_hyd=res['H_hyd'],
                 Re_h=res['Re_h'], f_h=res['f_h'], x_wall=res['x_wall'], top=res['top'], bot=res['bot'],
                 segment=res['segment'], n_windows=len(res['windows']), **extra)
        print(f'Saved -> {out_npz}')
        if not args.no_plots:
            plot_windows(res, name, args.out)
            print(f'Plots -> {args.out}/{name}_fields.png')
        return

    geo = res['geo']
    print(f'{name}: {geo["n_tiles"]} periods, dx={geo["dx"]:.5f}, dy={geo["dy"]:.5f}, '
          f'fluid fraction={geo["mask"].mean():.3f}, hydraulic aperture H_hyd={res["H_hyd"]:.4f}')
    for Re, f, fr in zip(res['Re'], res['f'], res['fRe_12']):
        print(f'  Re={Re:6g}   f={f:.5f}   f*Re/12={fr:.3f}')
    np.savez(out_npz, Re=res['Re'], u=res['u'], v=res['v'], p=res['p'], f=res['f'],
             H_hyd=res['H_hyd'], Re_h=res['Re_h'], f_h=res['f_h'],
             **{k: geo[k] for k in ('mask', 'sdf', 'x_grid', 'y_grid', 'y_top', 'y_bot',
                                    'period', 'n_tiles', 'dx', 'dy')})
    print(f'Saved -> {out_npz}')
    if not args.no_plots:
        plot(res, name, args.out)
        print(f'Plots -> {args.out}/{name}_geometry.png, {name}_fields.png')


if __name__ == '__main__':
    main()
