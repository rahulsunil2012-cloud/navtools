"""Hydrostatics and stability of a Wigley-family hull (also writes the mesh as STL)."""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navtools import hydrostatics as hs
from navtools import mesh

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
L, B, T, D = 100.0, 16.0, 6.0, 10.0
v, f = mesh.parametric_hull(L, B, T, D, nx=80, nz_wet=40)
mesh.write_stl(OUT / "wigley_hull.stl", v, f)

h = hs.at_draft(v, f, T)
print(f"Wigley hull L={L} B={B} T={T}")
print(f"  displacement {h.displacement_t:.0f} t   Cb {h.cb:.3f}   Cwp {h.cwp:.3f}")
print(f"  KB {h.kb:.3f} m   BM_T {h.bm_t:.3f} m   KM_T {h.km_t:.3f} m   LCB {h.lcb:+.3f} m")
print(f"  analytic: V {4/9*L*B*T:.1f} m3 (mesh {h.volume:.1f}), KB {5*T/8:.3f}, BM {3*B**2/(35*T):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for kg in (5.0, 6.0, 6.5):
    sc = hs.stability_curve(v, f, h.volume, kg, heels_deg=np.arange(0, 81, 2.5))
    ax[0].plot(sc.heel_deg, sc.gz, label=f"KG = {kg} m (GM = {sc.gm0:.2f} m)")
    print(f"\nKG {kg} m  GM0 {sc.gm0:.2f} m  max GZ {sc.max_gz()[0]:.2f} m at {sc.max_gz()[1]:.0f} deg")
    for k, (val, ok) in sc.imo_style_check().items():
        print(f"   {'PASS' if ok else 'FAIL'}  {k:32s} value {val:.3f}")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set(xlabel="heel (deg)", ylabel="GZ (m)", title="Righting-arm curves (fixed displacement)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

drafts = np.linspace(1.5, 8.5, 29)
rows = [hs.at_draft(v, f, d) for d in drafts]
ax[1].plot(drafts, [r.kb for r in rows], label="KB")
ax[1].plot(drafts, [r.km_t for r in rows], label="KM (transverse)")
ax[1].set(xlabel="draft (m)", ylabel="height above keel (m)", title="Hydrostatic curves")
ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "hydrostatics.png", dpi=130)
