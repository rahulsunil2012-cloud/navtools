"""Extreme tension: seed maxima + Gumbel, and peaks-over-threshold + GPD, on synthetic data."""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navtools import extremes as ex

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
series = [ex.synthetic_tension(duration_s=3 * 3600, dt=0.5, seed=s)[1] for s in range(30)]
mx = ex.seed_maxima(series)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
t, x0 = ex.synthetic_tension(duration_s=1800, dt=0.5, seed=0)
ax[0].plot(t / 60, x0 / 1e6, lw=0.6); ax[0].set(xlabel="time (min)", ylabel="tension (MN)", title="Synthetic tension (first 30 min of seed 0)")
ax[0].grid(alpha=0.3)

print("Block maxima, 30 seeds x 3 h")
xs, yr = ex.gumbel_probability_plot_data(mx)
ax[1].plot(xs / 1e6, yr, "o", ms=4, label="seed maxima")
for method, col in (("mle", "C1"), ("lmom", "C2")):
    g = ex.fit_gumbel(mx, method)
    ax[1].plot(xs / 1e6, (xs - g.loc) / g.scale, col, label=f"{method.upper()} fit")
    print(f"  {method:5s} MPM {g.mpm()/1e6:.3f} MN   scale {g.scale/1e3:.1f} kN   P90 {g.fractile(0.9)/1e6:.3f} MN")
print(f"  sample max {mx.max()/1e6:.3f} MN")
ax[1].set(xlabel="tension (MN)", ylabel="Gumbel reduced variate", title="Gumbel probability plot")
ax[1].legend(); ax[1].grid(alpha=0.3)

print("\nPeaks over threshold, one 36 h record")
t, x = ex.synthetic_tension(duration_s=36 * 3600, dt=1.0, seed=99)
rows = ex.threshold_stability(t, x, quantiles=(0.88, 0.90, 0.93, 0.95, 0.97), record_hours=36.0)
print(f"  {'quantile':>8} {'thr MN':>7} {'n exc':>6} {'shape':>7} {'3h MPM MN':>10}")
for q, thr, n, xi, mpm in rows:
    print(f"  {q:8.2f} {thr/1e6:7.3f} {n:6d} {xi:7.3f} {mpm/1e6:10.3f}")
ax[2].plot([r[0] for r in rows], [r[4] / 1e6 for r in rows], "o-")
ax[2].axhline(ex.fit_gumbel(mx).mpm() / 1e6, color="C1", ls="--", label="Gumbel MPM (seeds)")
ax[2].set(xlabel="threshold quantile", ylabel="3-h MPM (MN)", title="POT threshold sensitivity"); ax[2].legend(); ax[2].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "extremes.png", dpi=130)
