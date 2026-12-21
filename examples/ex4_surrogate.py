"""ML surrogate of Michell wave resistance over a parametric hull family."""
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navtools import surrogate as su

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
print("Building datasets (mesh + hydrostatics + Michell integral per sample) ...")
Xtr, Ytr, per = su.build_dataset(400, seed=1)
Xte, Yte, _ = su.build_dataset(120, seed=2)
print(f"  direct evaluation: {per*1000:.0f} ms per hull\n")

models, fig, ax = {}, plt.figure(figsize=(15, 4.2)), None
print(f"{'model':6} {'R2':>7} {'RMSE':>8} {'MAE':>8}   (target: log10 Cw, held-out set of {len(Xte)})")
for i, kind in enumerate(("gp", "gbr", "rf")):
    m = su.HullSurrogate(kind).fit(Xtr, Ytr[:, 4]); models[kind] = m
    p = m.predict(Xte); mt = su.regression_metrics(Yte[:, 4], p)
    print(f"{kind:6} {mt['R2']:7.4f} {mt['RMSE']:8.4f} {mt['MAE']:8.4f}")
    a = fig.add_subplot(1, 4, i + 1)
    a.plot(Yte[:, 4], p, ".", ms=4); lim = [Yte[:, 4].min(), Yte[:, 4].max()]; a.plot(lim, lim, "k-", lw=0.7)
    a.set(xlabel="true log10 Cw", ylabel="predicted", title=f"{kind.upper()}  R2={mt['R2']:.3f}"); a.grid(alpha=0.3)

t0 = time.time(); [models["gp"].predict(x) for x in Xte[:100]]; per_pred = (time.time() - t0) / 100
print(f"\nSurrogate prediction: {per_pred*1000:.2f} ms per hull  (~{per/per_pred:.0f}x faster than direct evaluation)")

# Fn sweep for one hull: truth vs surrogate, including a deliberate extrapolation region
p0 = dict(L_over_B=8.0, B_over_T=2.5, n_x=2.5, n_z=2.0)
Fn = np.linspace(0.15, 0.50, 36)
truth = np.array([np.log10(su.evaluate_hull(p0["L_over_B"], p0["B_over_T"], p0["n_x"], p0["n_z"], f).cw) for f in Fn])
pred = models["gp"].predict(np.array([[p0["L_over_B"], p0["B_over_T"], p0["n_x"], p0["n_z"], f] for f in Fn]))
a = fig.add_subplot(1, 4, 4)
a.plot(Fn, truth, "k-", label="Michell (truth)"); a.plot(Fn, pred, "r--", label="GP surrogate")
a.axvspan(0.15, 0.20, color="gray", alpha=0.2); a.axvspan(0.40, 0.50, color="gray", alpha=0.2, label="outside training range")
a.set(xlabel="Froude number", ylabel="log10 Cw", title="One hull: Fn sweep"); a.legend(fontsize=7); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "surrogate.png", dpi=130)
inside = (Fn >= 0.2) & (Fn <= 0.4)
print(f"Fn sweep error: inside training range max |err| {np.abs(pred-truth)[inside].max():.3f} log10 units; "
      f"outside range max |err| {np.abs(pred-truth)[~inside].max():.3f}")
