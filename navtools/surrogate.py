"""Parametric hull family, thin-ship (Michell) wave resistance, and an ML surrogate.

Pipeline
    1. a 5-parameter hull family  (L/B, B/T, bow/stern exponent n_x, section exponent n_z, Froude number)
    2. 'expensive' physics: mesh -> hydrostatics (navtools.hydrostatics) and Michell's thin-ship
       integral for wave-making resistance
    3. a surrogate model trained on Latin-hypercube samples of (1)-(2)

IMPORTANT - what the physics is and is not
    Michell's integral is a classical thin-ship theory. It captures the humps and hollows of the wave
    resistance curve qualitatively but typically over-predicts the magnitude, and it ignores viscous
    resistance, trim/sinkage, bulbous bows and transom sterns. The target here is Cw from Michell's
    integral, so the surrogate is only as good as that model. Use it to learn about surrogate
    modelling (accuracy, speed-up, where it fails), not to predict real ship resistance.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from . import hydrostatics as hs
from . import mesh
from ._compat import trapezoid

G = 9.80665
RHO = 1025.0

PARAM_NAMES = ["L/B", "B/T", "n_x", "n_z", "Fn"]
PARAM_BOUNDS = np.array([[5.0, 10.0], [1.6, 4.0], [1.5, 3.5], [1.5, 3.0], [0.20, 0.40]])


# --------------------------------------------------------------------------- Michell integral
def michell_resistance(L, B, T, n_x, n_z, U, rho=RHO, g=G, n_u=320, n_x_pts=3200, u_max=5.0):
    """Wave-making resistance (N) of the Wigley-family hull
        y(x,z) = B/2 (1 - |2x/L|^n_x)(1 - (|z|/T)^n_z),  -T <= z <= 0
    from Michell's thin-ship integral
        R = (4 rho g^2 / (pi U^2)) * Int_0^inf (P^2 + Q^2) cosh^2(u) du,   lambda = cosh u,
        P + iQ = Int Int  dy/dx * exp(k0 lambda^2 z) * exp(i k0 lambda x)  dx dz,   k0 = g/U^2.
    The double integral separates into an x-part and a z-part for this family.
    """
    k0 = g / U**2
    u = np.linspace(0.0, u_max, n_u)
    lam = np.cosh(u)
    x = np.linspace(-L / 2, L / 2, n_x_pts)
    xi = 2.0 * x / L
    fprime = -n_x * (2.0 / L) * np.abs(xi) ** (n_x - 1.0) * np.sign(xi)
    kappa = k0 * lam
    # x-part: Int f'(x) exp(i kappa x) dx  (trapezoid)
    ph = np.exp(1j * np.outer(kappa, x))
    Fx = trapezoid(ph * fprime[None, :], x, axis=1)
    # z-part: Int_{-T}^0 (1 - (-z/T)^n_z) exp(mu z) dz
    s = np.linspace(0.0, T, 800)
    gz = 1.0 - (s / T) ** n_z
    mu = k0 * lam**2
    Gz = trapezoid(gz[None, :] * np.exp(-np.outer(mu, s)), s, axis=1)
    A = 0.5 * B * Fx * Gz
    integrand = np.abs(A) ** 2 * lam**2
    return float(4.0 * rho * g**2 / (np.pi * U**2) * trapezoid(integrand, u))


# --------------------------------------------------------------------------- physics evaluation
@dataclass
class HullEval:
    cb: float
    cwp: float
    kb_over_T: float
    bm_over_B: float
    cw: float  # R_w / (0.5 rho U^2 S)
    wetted_area: float


def evaluate_hull(L_over_B, B_over_T, n_x, n_z, Fn, L=1.0, mesh_res=(40, 16, 2)):
    """Full 'expensive' evaluation: mesh -> hydrostatics -> Michell wave resistance coefficient."""
    B = L / L_over_B
    T = B / B_over_T
    D = 1.5 * T
    nx, nzw, nzd = mesh_res
    v, f = mesh.parametric_hull(L, B, T, D, n_x=n_x, n_z=n_z, nx=nx, nz_wet=nzw, nz_dry=nzd)
    h = hs.at_draft(v, f, T)
    U = Fn * np.sqrt(G * L)
    Rw = michell_resistance(L, B, T, n_x, n_z, U)
    cw = Rw / (0.5 * RHO * U**2 * h.wetted_area)
    return HullEval(h.cb, h.cwp, h.kb / T, h.bm_t / B, cw, h.wetted_area)


# --------------------------------------------------------------------------- dataset + surrogate
def sample_parameters(n, seed=0, bounds=PARAM_BOUNDS):
    sampler = qmc.LatinHypercube(d=bounds.shape[0], seed=seed)
    return qmc.scale(sampler.random(n), bounds[:, 0], bounds[:, 1])


def build_dataset(n, seed=0, verbose=False):
    X = sample_parameters(n, seed)
    Y = np.zeros((n, 5))
    t0 = time.time()
    for i, p in enumerate(X):
        e = evaluate_hull(*p)
        Y[i] = [e.cb, e.cwp, e.kb_over_T, e.bm_over_B, np.log10(e.cw)]
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} samples ({time.time() - t0:.1f}s)")
    return X, Y, (time.time() - t0) / n


TARGET_NAMES = ["Cb", "Cwp", "KB/T", "BM/B", "log10(Cw)"]


def _gp_model(d):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    k = ConstantKernel(1.0, (1e-2, 1e4)) * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(1e-5, (1e-12, 1e-1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)


class HullSurrogate:
    """Gaussian-process surrogate (inputs scaled to [0,1]) for one target."""

    def __init__(self, kind="gp"):
        self.kind = kind

    def fit(self, X, y):
        self.lo, self.hi = PARAM_BOUNDS[:, 0], PARAM_BOUNDS[:, 1]
        Z = (X - self.lo) / (self.hi - self.lo)
        if self.kind == "gp":
            self.m = _gp_model(X.shape[1])
        elif self.kind == "gbr":
            from sklearn.ensemble import GradientBoostingRegressor
            self.m = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=0)
        elif self.kind == "rf":
            from sklearn.ensemble import RandomForestRegressor
            self.m = RandomForestRegressor(n_estimators=300, random_state=0)
        else:
            raise ValueError(self.kind)
        self.m.fit(Z, y)
        return self

    def predict(self, X):
        return self.m.predict((np.atleast_2d(X) - self.lo) / (self.hi - self.lo))


def regression_metrics(y_true, y_pred):
    err = y_pred - y_true
    ss_res, ss_tot = np.sum(err**2), np.sum((y_true - y_true.mean()) ** 2)
    return {"R2": float(1 - ss_res / ss_tot), "RMSE": float(np.sqrt(np.mean(err**2))), "MAE": float(np.mean(np.abs(err)))}
