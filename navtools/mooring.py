"""Quasi-static elastic catenary mooring lines and simple spread-mooring systems.

Single line: classical elastic catenary with a frictionless, flat seabed (Jonkman 2007, MAP++ and
MoorPy use the same equations). Unknowns are the horizontal fairlead tension H and the vertical
fairlead tension V; they are solved so that the line spans the horizontal distance X between anchor
and fairlead and rises through the water depth h.

Not modelled: seabed friction, line dynamics, current loads, bending stiffness, multi-segment lines,
clump weights and buoys. Quasi-static results are a first screening tool, not a design-basis analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root


@dataclass
class LineResult:
    X: float
    H: float  # horizontal tension (constant along the line)
    V: float  # vertical tension at the fairlead
    T_fairlead: float
    T_anchor: float
    grounded_length: float  # length lying on the seabed
    x: np.ndarray = field(repr=False, default=None)  # profile, x measured from the anchor
    z: np.ndarray = field(repr=False, default=None)
    converged: bool = True

    @property
    def angle_deg(self):
        return float(np.degrees(np.arctan2(self.V, self.H)))


@dataclass
class CatenaryLine:
    length: float  # unstretched length (m)
    w: float  # submerged weight per unit length (N/m)
    EA: float  # axial stiffness (N); use a very large value for an inextensible line
    depth: float  # vertical distance, seabed to fairlead (m)
    mbl: float | None = None  # minimum breaking load (N), optional

    # ---- geometry for a given (H, V) -------------------------------------------------------
    def _xz(self, H, V):
        L, w, EA = self.length, self.w, self.EA
        if V <= w * L:  # part of the line rests on the seabed
            LB = L - V / w
            x = LB + (H / w) * np.arcsinh(V / H) + H * L / EA
            z = (H / w) * (np.sqrt(1 + (V / H) ** 2) - 1) + V**2 / (2 * EA * w)
        else:  # fully suspended
            Va = V - w * L
            x = (H / w) * (np.arcsinh(V / H) - np.arcsinh(Va / H)) + H * L / EA
            z = (H / w) * (np.sqrt(1 + (V / H) ** 2) - np.sqrt(1 + (Va / H) ** 2)) + (V * L - 0.5 * w * L**2) / EA
        return x, z

    def _initial_guess(self, X):
        L, w, h = self.length, self.w, self.depth
        if X <= 1e-9:
            lam = 1e6
        elif np.hypot(X, h) >= L:
            lam = 0.2
        else:
            lam = np.sqrt(3.0 * ((L**2 - h**2) / X**2 - 1.0))
        H0 = max(abs(w * X / (2 * lam)), 1e-3 * w * h)
        V0 = 0.5 * w * (h / np.tanh(lam) + L)
        return H0, V0

    def solve(self, X: float, n_profile: int = 120) -> LineResult:
        """Solve the line for horizontal anchor-fairlead distance X."""
        h, w, L = self.depth, self.w, self.length
        scale_f = w * h
        # Slack limit: with H -> 0 the line hangs vertically and the rest lies on the seabed.
        V_s = self.EA * (np.sqrt(1.0 + 2.0 * w * h / self.EA) - 1.0)
        if X <= L - V_s / w:
            return self._result(X, 1e-6 * scale_f, V_s, n_profile)
        H0, V0 = self._initial_guess(X)

        def resid(u):
            H, V = abs(u[0]) * scale_f + 1e-9, u[1] * scale_f
            x, z = self._xz(H, V)
            return [(x - X) / h, (z - h) / h]

        best = None
        for fac in (1.0, 0.3, 3.0, 0.1, 10.0):
            sol = root(resid, [fac * H0 / scale_f, V0 / scale_f], method="hybr", tol=1e-12)
            if sol.success and np.max(np.abs(sol.fun)) < 1e-8 and sol.x[1] > 0:
                best = sol
                break
        if best is None:
            raise RuntimeError(f"catenary solution did not converge for X={X:.2f} m")
        H, V = abs(best.x[0]) * scale_f, best.x[1] * scale_f
        return self._result(X, H, V, n_profile)

    def _result(self, X, H, V, n):
        L, w, EA = self.length, self.w, self.EA
        LB = max(L - V / w, 0.0)
        Va = max(V - w * L, 0.0)
        s0 = LB
        s = np.linspace(0.0, L, n)
        Vs = np.where(s <= s0, 0.0, Va + w * (s - s0))
        x = np.where(
            s <= s0,
            s * (1 + H / EA),
            LB * (1 + H / EA) + (H / w) * (np.arcsinh(Vs / H) - np.arcsinh(Va / H)) + H * (s - s0) / EA,
        )
        Ts = np.sqrt(H**2 + Vs**2)
        T0 = np.sqrt(H**2 + Va**2)
        d = s - s0
        z = np.where(s <= s0, 0.0, (Ts - T0) / w + (Va * d + 0.5 * w * d**2) / EA)
        T_anchor = H if LB > 0 else float(np.sqrt(H**2 + Va**2))
        return LineResult(X, float(H), float(V), float(np.hypot(H, V)), float(T_anchor), float(LB), x, z)

    def safety_factor(self, res: LineResult):
        return None if self.mbl is None else self.mbl / res.T_fairlead


@dataclass
class MooringSystem:
    """Spread mooring: identical line type, any number of lines.

    Anchors are fixed in the earth frame; fairleads are fixed in the vessel frame and move with
    the vessel's (x, y) offset and yaw. Forces are the horizontal forces the lines apply to the vessel."""

    line: CatenaryLine
    anchors: np.ndarray  # (n,2) earth-frame anchor positions
    fairleads: np.ndarray  # (n,2) vessel-frame fairlead positions (relative to the centre of rotation)

    def line_results(self, dx=0.0, dy=0.0, yaw_deg=0.0):
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        R = np.array([[c, -s], [s, c]])
        fl = (R @ self.fairleads.T).T + np.array([dx, dy])
        d = fl - self.anchors
        X = np.linalg.norm(d, axis=1)
        return fl, d, [self.line.solve(xi) for xi in X]

    def force(self, dx=0.0, dy=0.0, yaw_deg=0.0):
        """Returns (Fx, Fy, Mz, per-line results) acting on the vessel."""
        fl, d, res = self.line_results(dx, dy, yaw_deg)
        X = np.linalg.norm(d, axis=1)
        u = d / X[:, None]  # unit vector anchor -> fairlead
        F = -np.array([r.H for r in res])[:, None] * u  # line pulls the fairlead towards the anchor
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        arm = (np.array([[c, -s], [s, c]]) @ self.fairleads.T).T
        Mz = float(np.sum(arm[:, 0] * F[:, 1] - arm[:, 1] * F[:, 0]))
        return float(F[:, 0].sum()), float(F[:, 1].sum()), Mz, res

    def restoring_curve(self, offsets, direction_deg=0.0):
        """Restoring force along a direction vs vessel offset. Returns dict of arrays."""
        ca, sa = np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))
        F, Tmax, SF = [], [], []
        for o in offsets:
            fx, fy, _, res = self.force(o * ca, o * sa)
            F.append(fx * ca + fy * sa)
            tmax = max(r.T_fairlead for r in res)
            Tmax.append(tmax)
            SF.append(None if self.line.mbl is None else self.line.mbl / tmax)
        return {"offset": np.asarray(offsets, float), "force": np.array(F), "max_tension": np.array(Tmax), "safety_factor": SF}


def symmetric_spread(line: CatenaryLine, groups=4, lines_per_group=3, group_spread_deg=5.0,
                     anchor_radius=1200.0, fairlead_radius=40.0, first_heading_deg=45.0):
    """Typical symmetric spread: `groups` clusters equally spaced in azimuth, each of `lines_per_group` lines
    fanned over `group_spread_deg`. Anchor radius is measured from the vessel centre."""
    anchors, fairleads = [], []
    for g in range(groups):
        base = first_heading_deg + g * 360.0 / groups
        offs = np.linspace(-group_spread_deg / 2, group_spread_deg / 2, lines_per_group) if lines_per_group > 1 else [0.0]
        for o in offs:
            a = np.radians(base + o)
            anchors.append([anchor_radius * np.cos(a), anchor_radius * np.sin(a)])
            fairleads.append([fairlead_radius * np.cos(a), fairlead_radius * np.sin(a)])
    return MooringSystem(line, np.array(anchors), np.array(fairleads))
