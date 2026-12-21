import numpy as np
import pytest

from navtools.mooring import CatenaryLine, symmetric_spread

H_DEPTH, W = 300.0, 1500.0


def inextensible():
    return CatenaryLine(length=900.0, w=W, EA=1e15, depth=H_DEPTH)


@pytest.mark.parametrize("X", [650.0, 700.0, 750.0, 800.0])
def test_inextensible_fairlead_tension_is_H_plus_wh(X):
    r = inextensible().solve(X)
    assert r.grounded_length > 0  # classical result needs seabed contact
    assert r.T_fairlead == pytest.approx(r.H + W * H_DEPTH, rel=1e-6)


@pytest.mark.parametrize("EA", [1e15, 5e8])
@pytest.mark.parametrize("X", [700.0, 800.0, 860.0])
def test_solution_satisfies_geometry(EA, X):
    r = CatenaryLine(length=900.0, w=W, EA=EA, depth=H_DEPTH).solve(X)
    assert r.x[-1] == pytest.approx(X, abs=1e-4)
    assert r.z[-1] == pytest.approx(H_DEPTH, abs=1e-4)
    assert np.all(np.diff(r.z) >= -1e-9)  # profile never goes down


def test_tension_increases_with_offset():
    ln = CatenaryLine(length=1100.0, w=2400.0, EA=1.0e9, depth=H_DEPTH)
    T = [ln.solve(X).T_fairlead for X in np.linspace(900, 1040, 15)]
    assert np.all(np.diff(T) > 0)


def test_slack_line_has_no_horizontal_force():
    r = inextensible().solve(500.0)
    assert r.H < 1e-3 * W * H_DEPTH
    assert r.V == pytest.approx(W * H_DEPTH, rel=1e-6)


def test_stiff_elastic_line_approaches_inextensible():
    a = inextensible().solve(750.0)
    b = CatenaryLine(length=900.0, w=W, EA=1e13, depth=H_DEPTH).solve(750.0)
    assert b.H == pytest.approx(a.H, rel=1e-3)


def test_taut_line_tension_close_to_elastic_estimate():
    ln = CatenaryLine(length=900.0, w=W, EA=5e8, depth=H_DEPTH)
    X = 880.0  # chord length is 929.8 m, ~3.3% longer than the line -> strongly taut
    r = ln.solve(X)
    strain = (np.hypot(X, H_DEPTH) - ln.length) / ln.length
    assert r.T_fairlead == pytest.approx(ln.EA * strain, rel=0.1)


def test_safety_factor():
    ln = CatenaryLine(length=900.0, w=W, EA=1e15, depth=H_DEPTH, mbl=5e6)
    r = ln.solve(700.0)
    assert ln.safety_factor(r) == pytest.approx(5e6 / r.T_fairlead)


def test_unreachable_offset_raises():
    with pytest.raises(RuntimeError):
        inextensible().solve(2000.0)


def system():
    ln = CatenaryLine(length=1100.0, w=2400.0, EA=1.0e9, depth=H_DEPTH, mbl=9e6)
    return symmetric_spread(ln, groups=4, lines_per_group=3, anchor_radius=1000.0, fairlead_radius=40.0)


def test_symmetric_spread_zero_force_at_origin():
    fx, fy, mz, _ = system().force(0, 0)
    assert abs(fx) < 1.0 and abs(fy) < 1.0 and abs(mz) < 10.0


def test_restoring_force_opposes_offset_and_is_odd():
    s = system()
    c = s.restoring_curve(np.array([-40.0, -20.0, 20.0, 40.0]))
    f = c["force"]
    assert f[0] > 0 and f[1] > 0 and f[2] < 0 and f[3] < 0
    assert f[0] == pytest.approx(-f[3], rel=1e-6)
    assert abs(f[3]) > abs(f[2])  # hardening spring
