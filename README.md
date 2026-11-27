# CNN flow surrogate for 2D rough channels and fractures

Ismail El Mellas, A. Stroh, K. Fukami

A convolutional neural network that predicts the steady (or time-averaged) flow in a periodic 2D
rough channel or fracture from the wall geometry and the Reynolds number, in a few seconds on a
normal CPU instead of hours of direct numerical simulation (DNS). Made for parameter sweeps over
many geometries.

**Input:** one period of the two walls (`x, top, bottom`) and Re (100–1000).
**Output:** velocity field (u, v), pressure fluctuation p′, friction factor f, hydraulic aperture.

![example](examples/fields_q3.png)
*Prediction for `examples/surface_q3.dat` at Re = 100, 300, 500, 1000: streamwise velocity u,
wall-normal velocity v and pressure fluctuation p′.*

## Quick start

Needs **Python 3.10 or 3.11** (TensorFlow 2.15). A GPU is not needed: on a CPU one geometry takes
a few seconds. A separate environment avoids conflicts with other TensorFlow versions:

```bash
git clone https://github.com/elmellas/Channel-cnn-surrogate.git
cd Channel-cnn-surrogate
python3.11 -m venv ~/venvs/cnn_surrogate          # or: conda create -n cnn_surrogate python=3.11
source ~/venvs/cnn_surrogate/bin/activate
pip install -r requirements.txt
python predict.py examples/surface_q3.dat --re 100 300 500 1000
```

Output:

```
surface_q3: 1 periods, dx=0.02933, dy=0.01170, fluid fraction=0.668, hydraulic aperture H_hyd=0.7070
  Re=   100   f=0.24384   f*Re/12=2.032
  ...
Saved -> results/surface_q3_pred.npz
Plots -> results/surface_q3_geometry.png, surface_q3_fields.png
```

`results/<name>_pred.npz` holds the fields u, v, p′ on the 256 × 128 grid, the fluid mask, f,
the hydraulic aperture and the grid coordinates.

### From Python

```python
from surrogate.api import Surrogate
sm  = Surrogate.load('weights')
res = sm.predict_surface('examples/surface_q3.dat', re=[100, 300, 500, 1000])
res['f'], res['u'], res['H_hyd']

# walls as arrays, e.g. inside a parameter sweep
import numpy as np
x   = np.linspace(0, 1, 200, endpoint=False)
res = sm.predict_surface((x, 0.5 + 0.1 * np.sin(2 * np.pi * x), -0.5 + 0.1 * np.sin(2 * np.pi * x)), re=500)
```

`demo.ipynb` (needs `pip install notebook`, or open it in VS Code) shows: one geometry at several
Re, a sweep in Re, a sweep in a geometry parameter, and a whole folder of geometry files -> CSV.

## Input format

A text file with three comma-separated columns `x, top, bottom`: one period of the two walls.
Header lines (`x,top,bottom` or lines starting with `#`) are skipped.

- **Any length unit** (mm, m, …): the geometry is rescaled internally so that the mean aperture is 1.
- **Periodic:** the profile is one period; it is repeated in x.
- **Period length:** the model was built for periods up to about **7.5 mean apertures** (the length
  of its input window). Shorter periods are repeated to fill the window. This is where the model is
  accurate.
- **Longer periods** are split automatically into windows of 7.5 mean apertures, combined in series
  (pressure drops add up at the same flow rate); `--windows N` sets the number. This is only a
  **rough estimate**: the flow at the window ends is not exact and f depends on the number of
  windows by several percent. Never squeeze a long period into one image (`--no-windows`): the
  resolution is then far outside the training data and the output is meaningless.

## Examples

`examples/` contains six random rough fractures (Gaussian surfaces made with
[pySimFrac](https://github.com/lanl/pySimFrac)), in mm with mean aperture μ = 0.5 mm.
σ/μ is the aperture standard deviation and λ/μ the correlation length, both relative to μ.

![surfaces](examples/surfaces.png)

```bash
for f in examples/surface_*.dat; do python predict.py $f; done
```

| file | σ/μ | λ/μ | period/μ | f, Re = 100 | f, Re = 300 | f, Re = 500 | f, Re = 1000 |
|---|---|---|---|---|---|---|---|
| `surface_q1` | 0.05 | 0.5 | 7.5 | 0.133 | 0.046 | 0.028 | 0.016 |
| `surface_q2` | 0.10 | 1 | 7.5 | 0.150 | 0.054 | 0.034 | 0.021 |
| `surface_q3` | 0.20 | 0.5 | 7.5 | 0.244 | 0.095 | 0.070 | 0.057 |
| `surface_q4` | 0.275 | 0.25 | 7.5 | 0.679 | 0.309 | 0.261 | 0.224 |
| `surface_x1` | 0.02 | 0.25 | 20 | 0.125 | 0.043 | 0.026 | 0.014 |
| `surface_x24` | 0.15 | 1 | 20 | 0.177 | 0.067 | 0.044 | 0.031 |
| smooth channel | 0 | – | – | 0.120 | 0.040 | 0.024 | 0.012 |

`surface_x1` and `surface_x24` are longer than the model window and are predicted in windows
(rough estimate).

## Conventions

- Lengths are scaled by the **mean aperture** h̄ and velocities by the **bulk velocity** U_b
  (flow rate / mean aperture).
- Re = U_b h̄ / ν.
- f = −(dp/dx) h̄ / (ρ U_b²); a smooth channel has f = 12/Re.
- p′ is the pressure minus the mean pressure gradient, scaled by ρ U_b².
- Hydraulic aperture H_hyd: the smooth-channel aperture with the same flow rate and pressure
  gradient, from the prediction at Re = 100 (H_hyd = √(12 U_b / (Re f)) in units of h̄).

## Accuracy

Validated on 208 cases from 52 geometries never seen in training (geometry-grouped split):

| | R² u | R² v | R² p′ | f error, mean | f error, median |
|---|---|---|---|---|---|
| all | 0.992 | 0.868 | 0.889 | 5.2 % | 1.8 % |
| sinusoidal walls | 0.997 | 0.28 | 0.72 | 1.2 % | 1.0 % |
| square ribs | 0.999 | 0.84 | 0.93 | 3.7 % | 1.5 % |
| sinusoidal, phase-shifted | 0.998 | 0.92 | 0.94 | 1.8 % | 0.7 % |
| triangular ribs | 0.997 | 0.79 | 0.93 | 5.7 % | 2.2 % |
| random walls | 0.978 | 0.91 | 0.88 | 9.1 % | 6.1 % |
| Re = 100 | 0.998 | 0.99 | 0.98 | 2.8 % | 1.2 % |
| Re = 1000 | 0.987 | 0.72 | 0.75 | 16 % | 6.8 % |

Hydraulic aperture error: 1.0 %. The largest errors are at Re = 1000, where many
DNS cases are unsteady and the target is a time-averaged field.

## Validity range

- Re: 100–1000.
- Roughness: up to σ/μ ≈ 0.3; above that the walls are rougher than any training case.
- Period: up to ≈ 7.5 mean apertures for full accuracy (see Input format).
- Warnings are printed for inputs outside the training range. `WARNING: ... NOT reliable` means the
  result should not be used.

## Model and training data

U-Net encoder–decoder with a Fourier-neural-operator bottleneck; Re and the grid spacing condition
every layer through FiLM. Inputs: fluid mask and signed distance to the wall on a 256 × 128 grid.
Trained on ~1000 Nek5000 DNS cases at Re = 100, 300, 500, 1000: sinusoidal walls (in phase and
phase-shifted), square and triangular ribs, and random rough walls. After supervised training the
model was fine-tuned with the Navier–Stokes residual, which lowered the residual by about 60 %
without changing the accuracy.

Sinusoidal walls were simulated body-fitted; ribs and random walls with an immersed-boundary
method, in which the flow rate was imposed through the inlet section. All cases were rescaled to
bulk velocity 1 by dynamic similarity.

The training code and the DNS data are not included.

## Layout

```
surrogate/      prediction code (model, geometry, API)
weights/        trained model (model.weights.h5 + model.json)
examples/       example geometries and figures
predict.py      command-line prediction
demo.ipynb      prediction examples and sweeps
```

## Licence and citation

MIT licence (see `LICENSE`): free to use, including the trained weights, with attribution.
If you use this model, please for any question, like training data, just ask me iemash@cid.csic.es
