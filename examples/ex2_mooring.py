"""Quasi-static spread mooring: line profiles, restoring curve, tension and safety factor.
Line and vessel numbers are ILLUSTRATIVE, not a real design."""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from navtools.mooring import CatenaryLine, symmetric_spread

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
line = CatenaryLine(length=1100.0, w=2400.0, EA=1.0e9, depth=300.0, mbl=9.0e6)
system = symmetric_spread(line, groups=4, lines_per_group=3, group_spread_deg=5.0, anchor_radius=1000.0, fairlead_radius=40.0)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for X in (940, 980, 1010, 1040):
    r = line.solve(X)
    ax[0].plot(r.x, r.z, label=f"X = {X} m, T = {r.T_fairlead/1e6:.2f} MN, grounded {r.grounded_length:.0f} m")
ax[0].set(xlabel="distance from anchor (m)", ylabel="height above seabed (m)", title="Line profiles")
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)

off = np.linspace(-60, 60, 49)
for d, name in ((0, "surge"), (22.5, "22.5 deg off-axis")):
    c = system.restoring_curve(off, d)
    ax[1].plot(off, c["force"] / 1e6, label=name)
ax[1].set(xlabel="vessel offset (m)", ylabel="restoring force (MN)", title="System restoring force")
ax[1].legend(); ax[1].grid(alpha=0.3)

c = system.restoring_curve(np.linspace(0, 80, 41))
ax[2].plot(c["offset"], c["max_tension"] / 1e6, label="max line tension")
ax[2].axhline(line.mbl / 1e6, color="r", ls="--", label="MBL")
ax[2].axhline(line.mbl / 1.67 / 1e6, color="orange", ls=":", label="MBL / 1.67 (example limit)")
ax[2].set(xlabel="surge offset (m)", ylabel="tension (MN)", title="Most loaded line")
ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "mooring.png", dpi=130)

r0 = system.force(0, 0)
print(f"At zero offset: net force {np.hypot(r0[0], r0[1]):.1f} N, pretension (fairlead) {r0[3][0].T_fairlead/1e6:.2f} MN, "
      f"safety factor {line.safety_factor(r0[3][0]):.2f}")
print(f"{'offset':>7} {'force MN':>9} {'max T MN':>9} {'SF':>6}")
c = system.restoring_curve(np.array([0, 10, 20, 40, 60, 80.0]))
for o, F, T, sf in zip(c["offset"], c["force"], c["max_tension"], c["safety_factor"]):
    print(f"{o:7.0f} {F/1e6:9.3f} {T/1e6:9.3f} {sf:6.2f}")
