import numpy as np
import pytest

from navtools import surrogate as su


def test_michell_scales_with_beam_squared():
    L, U = 100.0, 0.3 * np.sqrt(su.G * 100.0)
    r1 = su.michell_resistance(L, 10, 6, 2, 2, U)
    r2 = su.michell_resistance(L, 20, 6, 2, 2, U)
    assert r2 / r1 == pytest.approx(4.0, rel=1e-9)


def test_michell_is_positive_and_converged():
    L, U = 100.0, 0.3 * np.sqrt(su.G * 100.0)
    r = su.michell_resistance(L, 10, 6, 2, 2, U)
    fine = su.michell_resistance(L, 10, 6, 2, 2, U, n_u=640, n_x_pts=6400, u_max=7.0)
    assert r > 0 and r == pytest.approx(fine, rel=1e-3)


def test_evaluate_hull_wigley_block_coefficient():
    e = su.evaluate_hull(10, 1.6, 2, 2, 0.3)
    assert e.cb == pytest.approx(4 / 9, rel=3e-3)
    assert e.cwp == pytest.approx(2 / 3, rel=3e-3)
    assert 1e-4 < e.cw < 1e-2


def test_sampling_is_reproducible_and_in_bounds():
    a, b = su.sample_parameters(50, seed=3), su.sample_parameters(50, seed=3)
    assert np.array_equal(a, b)
    assert np.all(a >= su.PARAM_BOUNDS[:, 0]) and np.all(a <= su.PARAM_BOUNDS[:, 1])


def test_gp_surrogate_learns_wave_resistance():
    Xtr, Ytr, _ = su.build_dataset(150, seed=11)
    Xte, Yte, _ = su.build_dataset(40, seed=12)
    m = su.HullSurrogate("gp").fit(Xtr, Ytr[:, 4])
    assert su.regression_metrics(Yte[:, 4], m.predict(Xte))["R2"] > 0.95
