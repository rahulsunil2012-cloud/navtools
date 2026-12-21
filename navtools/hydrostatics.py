"""Hydrostatics and intact stability curve from a closed, outward-oriented triangle mesh.

Method
    Triangles are clipped against the waterplane z = d. Volume and centroid come from the
    divergence theorem using tetrahedra built on a reference point lying IN the waterplane,
    so the (unmeshed) waterplane cap contributes exactly zero and never has to be built.
    Waterplane area, centroid and second moments come from Green's theorem over the oriented
    intersection segments.

Limits (deliberately simple): rigid hull, fixed displacement, no trim, no free surface, no
downflooding points, appendages and openings not modelled. The mesh must be closed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._compat import trapezoid
from scipy.optimize import brentq

RHO_SW = 1025.0  # kg/m3
G = 9.80665


@dataclass
class Hydrostatics:
    draft: float
    volume: float  # m3
    displacement_t: float  # tonnes (seawater by default)
    lcb: float  # m from midships (x of centre of buoyancy)
    tcb: float
    kb: float  # height of centre of buoyancy above baseline
    awp: float  # waterplane area
    lcf: float
    i_t: float  # transverse waterplane inertia about its centroid
    i_l: float  # longitudinal waterplane inertia about its centroid
    bm_t: float
    bm_l: float
    wetted_area: float
    cb: float | None = None
    cwp: float | None = None
    lwl: float | None = None
    bwl: float | None = None

    @property
    def km_t(self):
        return self.kb + self.bm_t

    def gm_t(self, kg: float) -> float:
        return self.km_t - kg


def _clip(vertices, faces, d):
    """Clip to z <= d. Returns (submerged triangles (m,3,3), oriented cap-boundary segments (k,2,2))."""
    tri = vertices[faces]  # (n,3,3)
    s = tri[:, :, 2] - d
    below = s < 0
    nb = below.sum(axis=1)
    out = []
    segs = []

    full = tri[nb == 3]
    if len(full):
        out.append(full)

    def interp(p, q, sp, sq):
        t = (sp / (sp - sq))[:, None]
        return p + t * (q - p)

    # --- one vertex below ---
    m1 = nb == 1
    if m1.any():
        t1, s1, b1 = tri[m1], s[m1], below[m1]
        k = np.argmax(b1, axis=1)  # index of the lone below vertex
        r = np.arange(len(t1))
        v0 = t1[r, k]; v1 = t1[r, (k + 1) % 3]; v2 = t1[r, (k + 2) % 3]
        s0 = s1[r, k]; sv1 = s1[r, (k + 1) % 3]; sv2 = s1[r, (k + 2) % 3]
        p01 = interp(v0, v1, s0, sv1)
        p02 = interp(v0, v2, s0, sv2)
        out.append(np.stack([v0, p01, p02], axis=1))
        segs.append(np.stack([p02[:, :2], p01[:, :2]], axis=1))  # cap boundary runs p02 -> p01

    # --- two vertices below ---
    m2 = nb == 2
    if m2.any():
        t2, s2, b2 = tri[m2], s[m2], below[m2]
        k = np.argmin(b2, axis=1)  # index of the lone ABOVE vertex
        r = np.arange(len(t2))
        v0 = t2[r, k]; v1 = t2[r, (k + 1) % 3]; v2 = t2[r, (k + 2) % 3]
        s0 = s2[r, k]; sv1 = s2[r, (k + 1) % 3]; sv2 = s2[r, (k + 2) % 3]
        p01 = interp(v0, v1, s0, sv1)
        p02 = interp(v0, v2, s0, sv2)
        out.append(np.stack([p01, v1, v2], axis=1))
        out.append(np.stack([p01, v2, p02], axis=1))
        segs.append(np.stack([p01[:, :2], p02[:, :2]], axis=1))  # cap boundary runs p01 -> p02

    sub = np.concatenate(out) if out else np.zeros((0, 3, 3))
    seg = np.concatenate(segs) if segs else np.zeros((0, 2, 2))
    return sub, seg


def properties_at(vertices, faces, d, rho=RHO_SW) -> Hydrostatics:
    """Hydrostatic properties of the hull with the waterplane at z = d (hull axes, no heel)."""
    sub, seg = _clip(vertices, faces, d)
    if len(sub) == 0:
        raise ValueError("hull is not immersed at this draft")
    ref = np.array([0.0, 0.0, d])
    a, b, c = (sub[:, i] - ref for i in range(3))
    vol_i = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    vol = vol_i.sum()
    cen = ((sub.sum(axis=1) + ref) / 4.0 * vol_i[:, None]).sum(axis=0) / vol
    wetted = 0.5 * np.linalg.norm(np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0]), axis=1).sum()

    p, q = seg[:, 0], seg[:, 1]
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = 0.5 * cross.sum()
    if abs(area) < 1e-12:
        raise ValueError("no waterplane found (hull fully submerged or above water)")
    xf = ((p[:, 0] + q[:, 0]) * cross).sum() / (6 * area)
    yf = ((p[:, 1] + q[:, 1]) * cross).sum() / (6 * area)
    ixx = ((p[:, 1] ** 2 + p[:, 1] * q[:, 1] + q[:, 1] ** 2) * cross).sum() / 12.0  # integral y^2 dA
    iyy = ((p[:, 0] ** 2 + p[:, 0] * q[:, 0] + q[:, 0] ** 2) * cross).sum() / 12.0  # integral x^2 dA
    i_t, i_l = ixx - area * yf**2, iyy - area * xf**2

    xs = np.concatenate([p[:, 0], q[:, 0]]); ys = np.concatenate([p[:, 1], q[:, 1]])
    lwl, bwl = xs.max() - xs.min(), ys.max() - ys.min()
    zmin = vertices[:, 2].min()
    f = float
    h = Hydrostatics(
        draft=f(d - zmin), volume=f(vol), displacement_t=f(vol * rho / 1000.0), lcb=f(cen[0]), tcb=f(cen[1]),
        kb=f(cen[2] - zmin), awp=f(area), lcf=f(xf), i_t=f(i_t), i_l=f(i_l), bm_t=f(i_t / vol), bm_l=f(i_l / vol),
        wetted_area=f(wetted), lwl=f(lwl), bwl=f(bwl),
    )
    h.cb = vol / (lwl * bwl * h.draft) if h.draft > 0 else None
    h.cwp = area / (lwl * bwl)
    return h


def at_draft(vertices, faces, draft, rho=RHO_SW) -> Hydrostatics:
    """Hydrostatics at a given draft measured from the lowest point of the hull."""
    return properties_at(vertices, faces, vertices[:, 2].min() + draft, rho)


def _volume_at(vertices, faces, d):
    sub, _ = _clip(vertices, faces, d)
    if len(sub) == 0:
        return 0.0
    ref = np.array([0.0, 0.0, d])
    a, b, c = (sub[:, i] - ref for i in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def draft_for_volume(vertices, faces, volume, tol=1e-9):
    """Waterplane height z = d giving the requested underwater volume (upright)."""
    zmin, zmax = vertices[:, 2].min(), vertices[:, 2].max()
    return brentq(lambda d: _volume_at(vertices, faces, d) - volume, zmin + 1e-9, zmax - 1e-9, xtol=tol)


def draft_for_displacement(vertices, faces, mass_t, rho=RHO_SW):
    d = draft_for_volume(vertices, faces, mass_t * 1000.0 / rho)
    return d - vertices[:, 2].min()


def _rotate_x(vertices, phi):
    c, s = np.cos(phi), np.sin(phi)
    out = vertices.copy()
    out[:, 1] = vertices[:, 1] * c - vertices[:, 2] * s
    out[:, 2] = vertices[:, 1] * s + vertices[:, 2] * c
    return out


@dataclass
class StabilityCurve:
    heel_deg: np.ndarray
    gz: np.ndarray
    draft: np.ndarray
    gm0: float
    kg: float
    volume: float

    def area(self, lo_deg: float, hi_deg: float) -> float:
        """Area under the GZ curve between two heel angles, in m.rad (trapezoid on a fine interpolation)."""
        a = np.linspace(lo_deg, hi_deg, 400)
        return float(trapezoid(np.interp(a, self.heel_deg, self.gz), np.radians(a)))

    def max_gz(self):
        i = int(np.argmax(self.gz))
        return float(self.gz[i]), float(self.heel_deg[i])

    def vanishing_angle(self):
        pos = np.where(self.gz > 0)[0]
        if len(pos) == 0:
            return 0.0
        last = pos[-1]
        if last == len(self.gz) - 1:
            return float("nan")  # curve never crosses zero within the range computed
        g0, g1 = self.gz[last], self.gz[last + 1]
        a0, a1 = self.heel_deg[last], self.heel_deg[last + 1]
        return float(a0 + (a1 - a0) * g0 / (g0 - g1))

    def gz_at(self, deg: float) -> float:
        return float(np.interp(deg, self.heel_deg, self.gz))

    def imo_style_check(self):
        """Illustrative check against the general intact-stability criteria of the IMO 2008 IS Code
        (A.749-style numbers). Verify the thresholds and the applicability for your vessel type before use."""
        mg, ang = self.max_gz()
        res = {
            "GM0 >= 0.15 m": (self.gm0, self.gm0 >= 0.15),
            "area 0-30 deg >= 0.055 m.rad": (self.area(0, 30), self.area(0, 30) >= 0.055),
            "area 0-40 deg >= 0.090 m.rad": (self.area(0, 40), self.area(0, 40) >= 0.090),
            "area 30-40 deg >= 0.030 m.rad": (self.area(30, 40), self.area(30, 40) >= 0.030),
            "GZ at 30 deg >= 0.20 m": (self.gz_at(30), self.gz_at(30) >= 0.20),
            "angle of max GZ >= 25 deg": (ang, ang >= 25),
        }
        return res


def stability_curve(vertices, faces, volume, kg, heels_deg=None, trim_xcentre=0.0):
    """Righting-arm (GZ) curve at fixed displacement volume. Hull is heeled about the x-axis; the draft
    is re-solved at each angle. KG is measured from the baseline (z=0 at the keel).

    GZ is positive when the righting moment opposes the heel (stable)."""
    if heels_deg is None:
        heels_deg = np.arange(0, 91, 5)
    heels_deg = np.asarray(heels_deg, float)
    gz, dr = [], []
    zmin = vertices[:, 2].min()
    h0 = at_draft(vertices, faces, draft_for_volume(vertices, faces, volume) - zmin)
    for deg in heels_deg:
        phi = np.radians(deg)
        v = _rotate_x(vertices, phi)
        try:
            d = draft_for_volume(v, faces, volume)
            hs = properties_at(v, faces, d)
            yg = -kg * np.sin(phi)  # transverse position of G in the earth-fixed frame
            gz.append(yg - hs.tcb)
            dr.append(d - v[:, 2].min())
        except ValueError:
            gz.append(np.nan)
            dr.append(np.nan)
    return StabilityCurve(heels_deg, np.array(gz), np.array(dr), h0.gm_t(kg), kg, volume)
