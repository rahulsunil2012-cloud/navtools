# navtools

Four small naval-architecture tools written from first principles in Python, each checked against exact
or analytic results. It is a learning and portfolio project: public formulas, synthetic data, no client
or employer material.

| Tool | What it does | Checked against |
|---|---|---|
| `navtools.hydrostatics` | Displacement, centres, waterplane properties, BM, and a righting-arm (GZ) curve from any closed triangle mesh | Box barge (exact), Wigley hull (analytic), wall-sided GZ formula |
| `navtools.mooring` | Quasi-static elastic catenary line (seabed contact) and spread-mooring restoring curves | `T = H + w·h` for inextensible lines, geometry closure, symmetry |
| `navtools.extremes` | Seed-maxima Gumbel fit (MPM, P90) and peaks-over-threshold GPD fit with return levels | Recovery of known Gumbel/GPD parameters, cross-check between the two methods |
| `navtools.surrogate` | Parametric hull family, Michell thin-ship wave resistance, ML surrogate (GP vs boosted trees vs random forest) | Michell scaling laws, convergence, held-out accuracy, extrapolation failure shown on purpose |

![hydrostatics](docs/img/hydrostatics.png)

## Install and run

```
pip install -r requirements.txt
python -m pytest -q                 # 43 tests, about 10 s
python examples/ex1_hydrostatics.py # each example prints results and writes a figure to docs/img/
python examples/ex2_mooring.py
python examples/ex3_extremes.py
python examples/ex4_surrogate.py    # about 1 min
```

Conventions: x forward, y to starboard, z up from the keel line; SI units.

## 1. Hydrostatics and stability

Triangles are clipped against the waterplane. Volume and centroid use the divergence theorem with tetrahedra
built on a reference point *in* the waterplane, so the waterplane cap contributes zero and never needs meshing.
Waterplane area and inertias come from Green's theorem over the cut segments. Heeled curves rotate the hull,
re-solve the draft at constant displacement, and take `GZ = y_G − y_B`.

```python
from navtools import mesh, hydrostatics as hs
v, f = mesh.parametric_hull(L=100, B=16, T=6, D=10)      # or mesh.read_stl("hull.stl")
h = hs.at_draft(v, f, 6.0)
sc = hs.stability_curve(v, f, h.volume, kg=6.0)
print(h.kb, h.bm_t, sc.gm0, sc.max_gz(), sc.imo_style_check())
```

Results of the checks: the box barge matches exact values to machine precision (volume, KB, BM, waterplane area,
wetted area) and the wall-sided GZ formula to 1e-6 m up to 25° heel. The Wigley hull (`Cb = 4/9`,
`KB = 5T/8`, `BM = 3B²/(35T)`) matches within about 0.1% on a 80×40 grid.

Limits: rigid hull, fixed displacement, no trim, no free-surface correction, no downflooding points.
`imo_style_check()` uses the general criteria values of the 2008 IS Code as I remember them. It is an
illustration, so verify the thresholds and applicability before relying on it.

## 2. Mooring lines and systems

Elastic catenary with a frictionless flat seabed (the formulation used in Jonkman 2007, MAP++ and MoorPy).
Unknown horizontal and vertical fairlead tensions are solved so the line spans the anchor-fairlead distance and
rises through the water depth. `MooringSystem` adds fairlead/anchor geometry, vessel offset and yaw, and a
restoring curve with tension and safety factor against a minimum breaking load.

![mooring](docs/img/mooring.png)

Checked: for an inextensible line with seabed contact the fairlead tension equals `H + w·h` to 1e-6; the solved
profile ends at `(X, h)` to 1e-4 m; a symmetric spread gives zero net force at zero offset and an odd,
hardening restoring curve. The example line and vessel are illustrative values, not a design.

Not modelled: seabed friction, line dynamics, current, clump weights/buoys, multi-segment lines.

## 3. Extreme tension statistics

`fit_gumbel` (MLE, method of moments, L-moments) on seed maxima gives the MPM and fractiles. `declustered_peaks`
and `fit_gpd` give a peaks-over-threshold alternative with return levels, and `threshold_stability` shows how
much the answer moves with the threshold. Demo on synthetic tension (30 seeds × 3 h): MPM 2.80 MN from the
Gumbel fit; the POT estimate on a separate 36 h record gives 2.80 to 2.85 MN across thresholds, so the two
methods agree. Synthetic data only. Always check the probability plot and the threshold sensitivity.

![extremes](docs/img/extremes.png)

## 4. Hull family and ML surrogate

A five-parameter hull family (L/B, B/T, bow-stern exponent, section exponent, Froude number) is evaluated by
meshing it, computing hydrostatics, and integrating Michell's thin-ship wave-resistance formula. Latin-hypercube
samples train three regressors for `log10(Cw)`.

| model | R² (held out) | RMSE (log10 units) |
|---|---|---|
| Gaussian process | 0.9997 | 0.006 |
| Gradient boosting | 0.949 | 0.072 |
| Random forest | 0.888 | 0.106 |

The GP predicts in about 0.08 ms against 44 ms for the direct evaluation (roughly 500× faster). The reason it
wins is that the target is smooth, noise-free and low-dimensional. Trees do not interpolate smoothly.

![surrogate](docs/img/surrogate.png)

**Be careful with this one.** Michell's integral is a classical thin-ship theory. It reproduces the humps and
hollows qualitatively but overpredicts magnitudes, and it has no viscous resistance, trim, bulb or transom. The
surrogate learns *that* model, not real ship resistance. The right-hand plot also shows the surrogate failing
badly outside its training range (error up to 5 log10 units at Fn = 0.15), while inside the range the worst
error on that hull is 0.017. Surrogates interpolate. They do not extrapolate.

## Layout

```
navtools/   mesh.py  hydrostatics.py  mooring.py  extremes.py  surrogate.py
tests/      one test module per tool
examples/   runnable demos that regenerate docs/img
```

## References

Michell (1898) *The wave-resistance of a ship*; Jonkman (2007) *Dynamics Modeling and Loads Analysis of an Offshore
Floating Wind Turbine*, NREL/TP-500-41958; the Wigley hull as a standard analytic test form; Coles (2001) *An
Introduction to Statistical Modeling of Extreme Values*; Rasmussen and Williams (2006) *Gaussian Processes for
Machine Learning*.

## Roadmap

Seabed friction and multi-segment lines; trim and free-surface effects in stability; validation against published
hull data and an independent mooring solver; a 3-D panel or Rankine-source wave-resistance model for the surrogate.

MIT licence.
