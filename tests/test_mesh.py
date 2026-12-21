import numpy as np

from navtools import mesh


def test_box_barge_volume():
    v, f = mesh.box_barge(100, 20, 10)
    assert np.isclose(mesh.signed_volume(v, f), 100 * 20 * 10)


def test_parametric_hull_total_volume_matches_analytic():
    L, B, T, D = 100.0, 10.0, 6.0, 9.0
    v, f = mesh.parametric_hull(L, B, T, D, nx=80, nz_wet=40)
    expected = 4 / 9 * L * B * T + 2 / 3 * L * B * (D - T)  # Wigley below T, wall-sided above
    assert np.isclose(mesh.signed_volume(v, f), expected, rtol=1e-3)


def test_stl_roundtrip(tmp_path):
    v, f = mesh.box_barge(10, 4, 3)
    p = tmp_path / "box.stl"
    mesh.write_stl(p, v, f)
    v2, f2 = mesh.read_stl(p)
    assert f2.shape == f.shape
    assert np.isclose(mesh.signed_volume(v2, f2), 10 * 4 * 3, rtol=1e-6)


def test_ascii_stl(tmp_path):
    txt = "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n"
    p = tmp_path / "a.stl"
    p.write_text(txt)
    v, f = mesh.read_stl(p)
    assert v.shape == (3, 3) and f.shape == (1, 3)
