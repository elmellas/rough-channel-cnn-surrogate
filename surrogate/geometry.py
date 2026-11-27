"""
Wall profiles -> 256x128 model input (fluid mask, signed distance to the wall).

Grid convention matches the training data (VTI sampling includes both ends):
    x_grid = linspace(0, L_total, W)                 dx = L_total / (W - 1)
    y_grid = linspace(min(bottom), max(top), H)      dy = (y_max - y_min) / (H - 1)

The y-window is cropped to the channel (lowest bottom-wall point to highest top-wall
point), exactly like the random-geometry training VTIs.
"""
import warnings
import numpy as np

W, H = 256, 128
Y_BOX = 0.8          # half-height of the Nek5000 box used for the random training geometries
SDF_SCALE = 0.5      # distances are divided by half the mean gap (mean gap = 1)
SDF_CLIP = (-1.0, 2.0)


def load_surface(path):
    """Read one period of wall profiles from a CSV with columns x,top,bottom.
    Header lines ('x,top,bottom' or '#' comment lines) are skipped."""
    rows = []
    with open(path) as f:
        for line in f:
            s = line.split('#')[0].strip()
            if not s:
                continue
            try:
                rows.append([float(v) for v in s.split(',')[:3]])
            except ValueError:
                continue                     # text header
    d = np.asarray(rows)
    return d[:, 0], d[:, 1], d[:, 2]


def normalise_surface(x, top, bot):
    """Scale lengths by the mean gap (model units: mean gap = 1) and centre the channel on y = 0.
    Any unit works (mm, m, ...). Returns x, top, bottom, mean gap in the input units."""
    gap = float(np.mean(top - bot))
    yc = float(np.mean(top + bot)) / 2
    return (x - x[0]) / gap, (top - yc) / gap, (bot - yc) / gap, gap


def choose_n_tiles(period, dx_min, dx_max):
    """Number of periods so that dx = n*period/(W-1) is closest to the training range centre."""
    target = 0.5 * (dx_min + dx_max)
    return max(1, int(round(target * (W - 1) / period)))


def build_mask(x, top, bot, n_tiles):
    """Tile one period n_tiles times along x and rasterise to a (W, H) fluid mask."""
    from scipy.interpolate import interp1d
    x0     = x - x[0]
    period = x0[-1] + (x0[1] - x0[0])
    x_wall = np.concatenate([x0 + k * period for k in range(n_tiles)])
    y_top  = np.tile(top, n_tiles)
    y_bot  = np.tile(bot, n_tiles)

    L_total = n_tiles * period
    x_grid  = np.linspace(0.0, L_total, W)
    top_g   = interp1d(x_wall, y_top, fill_value='extrapolate')(x_grid)
    bot_g   = interp1d(x_wall, y_bot, fill_value='extrapolate')(x_grid)

    y_min, y_max = bot_g.min(), top_g.max()
    y_grid  = np.linspace(y_min, y_max, H)

    mask = ((y_grid[None, :] >= bot_g[:, None]) &
            (y_grid[None, :] <= top_g[:, None])).astype(np.float32)

    return dict(mask=mask, x_grid=x_grid, y_grid=y_grid, y_top=top_g, y_bot=bot_g,
                period=period, n_tiles=n_tiles,
                dx=L_total / (W - 1), dy=(y_max - y_min) / (H - 1))


def signed_distance(mask, dx, dy, periodic_x=True):
    """
    Signed distance to the nearest wall, in units of half the mean gap.
    > 0 in the fluid, < 0 in the solid, clipped to SDF_CLIP.

    Beyond the image in y is treated as solid (the window is cropped to the channel),
    and x wraps around when periodic_x.
    """
    from scipy.ndimage import distance_transform_edt
    fluid = mask > 0.5
    nrep = 3 if periodic_x else 1
    m = np.concatenate([fluid] * nrep, axis=0)
    m = np.pad(m, ((0, 0), (1, 1)), constant_values=False)     # solid row above and below
    d_fluid = distance_transform_edt(m,  sampling=(dx, dy))     # fluid point -> nearest solid
    d_solid = distance_transform_edt(~m, sampling=(dx, dy))     # solid point -> nearest fluid
    sd = np.where(m, d_fluid, -d_solid)[:, 1:-1]
    if periodic_x:
        sd = sd[W:2 * W]
    return np.clip(sd / SDF_SCALE, *SDF_CLIP).astype(np.float32)


def check_inputs(top, bot, geo, stats, periodic=True):
    """Warn when the geometry is outside what the model was trained on.
    Returns False when the prediction is NOT reliable (resolution far outside training)."""
    ok = True
    if periodic and (abs(top[0] - top[-1]) > 0.05 or abs(bot[0] - bot[-1]) > 0.05):
        warnings.warn("wall profiles do not look periodic (first and last points differ)")
    dx_min, dx_max = stats['dx_min'], stats['dx_max']
    if not (0.97 * dx_min <= geo['dx'] <= 1.03 * dx_max):
        L_lo, L_hi = (W - 1) * dx_min, (W - 1) * dx_max
        warnings.warn(f"dx = {geo['dx']:.5f} outside training range [{dx_min:.5f}, {dx_max:.5f}]: "
                      f"the period ({geo['period']:.2f} mean gaps) does not fit the model window. "
                      f"Use a period of {L_lo:.1f}-{L_hi:.1f} mean gaps, or that divided by 2, 3, ...")
        if not (0.8 * dx_min <= geo['dx'] <= 1.2 * dx_max):
            ok = False
    dy_min, dy_max = stats['dy_min'], stats['dy_max']
    if not (0.97 * dy_min <= geo['dy'] <= 1.03 * dy_max):
        warnings.warn(f"dy = {geo['dy']:.5f} outside training range [{dy_min:.5f}, {dy_max:.5f}] "
                      f"(wall roughness larger or smaller than in training)")
        if not (0.8 * dy_min <= geo['dy'] <= 1.2 * dy_max):
            ok = False
    return ok
