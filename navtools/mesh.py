"""Hull meshes: simple generators and STL reading/writing.

Convention used throughout navtools
    x : forward (+) / aft (-), origin at midships
    y : starboard (+) / port (-), origin on the centreline
    z : up, origin at the keel line (baseline)
Meshes are closed triangle meshes with outward-facing normals (counter-clockwise
winding seen from outside). Units are whatever the caller uses (metres by default).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _clean(vertices: np.ndarray, faces: np.ndarray):
    """Drop zero-area faces (generators produce them at pinched bow/stern lines)."""
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = area > 1e-12 * max(area.max(), 1.0)
    return vertices, faces[keep]


def box_barge(L: float, B: float, D: float):
    """Rectangular barge: length L, beam B, depth D. Keel at z=0, centred in x and y."""
    x, y = L / 2, B / 2
    v = np.array(
        [[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0], [-x, -y, D], [x, -y, D], [x, y, D], [-x, y, D]],
        dtype=float,
    )
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # deck (+z)
            [0, 1, 5], [0, 5, 4],  # port side (-y)
            [3, 7, 6], [3, 6, 2],  # starboard side (+y)
            [0, 4, 7], [0, 7, 3],  # stern (-x)
            [1, 2, 6], [1, 6, 5],  # bow (+x)
        ]
    )
    return v, f


def parametric_hull(L, B, T, D, n_x=2.0, n_z=2.0, nx=60, nz_wet=24, nz_dry=6):
    """Wigley-family hull, symmetric about y=0, with a flat deck.

    half-breadth  y(x, z) = B/2 * (1 - |2x/L|**n_x) * (1 - ((T - z)/T)**n_z)   for z <= T
                  y(x, z) = B/2 * (1 - |2x/L|**n_x)                           for z >  T (wall-sided)
    n_x = n_z = 2 is the classical Wigley hull (Cb = 4/9 at draft T). Larger exponents give fuller ends / sections.
    """
    if D < T:
        raise ValueError("depth D must be >= design draft T")
    u = np.linspace(0, np.pi, nx + 1)
    xs = -0.5 * L * np.cos(u)  # cosine spacing: finer at bow and stern
    zs = np.unique(np.concatenate([np.linspace(0, T, nz_wet + 1), np.linspace(T, D, nz_dry + 1)]))
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    f = 1.0 - np.abs(2 * X / L) ** n_x
    g = np.where(Z <= T, 1.0 - np.clip((T - Z) / T, 0, 1) ** n_z, 1.0)
    Y = 0.5 * B * f * g
    nI, nJ = X.shape

    def grid_vertices(sign):
        return np.stack([X.ravel(), sign * Y.ravel(), Z.ravel()], axis=1)

    vs, vp = grid_vertices(+1), grid_vertices(-1)
    idx = np.arange(nI * nJ).reshape(nI, nJ)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()  # (i,j), (i+1,j)
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()  # (i+1,j+1), (i,j+1)
    # starboard (+y normal): (p00, p11, p10) and (p00, p01, p11)
    fs = np.concatenate([np.stack([a, c, b], 1), np.stack([a, d, c], 1)])
    fp = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]) + nI * nJ
    # deck at z=D between port and starboard top edges
    top = idx[:, -1]
    p0, p1 = top[:-1], top[1:]
    fd = np.concatenate(
        [
            np.stack([p0 + nI * nJ, p1 + nI * nJ, p1], 1),
            np.stack([p0 + nI * nJ, p1, p0], 1),
        ]
    )
    vertices = np.concatenate([vs, vp])
    faces = np.concatenate([fs, fp, fd])
    return _clean(vertices, faces)


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    t = vertices[faces]
    return float(np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0)


def write_stl(path, vertices, faces):
    """Write a binary STL."""
    tri = vertices[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    with open(path, "wb") as fh:
        fh.write(b"navtools".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(tri)))
        for ni, ti in zip(n.astype(np.float32), tri):
            fh.write(struct.pack("<12fH", *ni, *ti.ravel(), 0))


def read_stl(path):
    """Read binary or ASCII STL; returns (vertices, faces) with merged duplicate vertices."""
    raw = Path(path).read_bytes()
    n_tri = struct.unpack("<I", raw[80:84])[0] if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * n_tri:  # binary
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        tri = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)["v"].astype(float)
    else:  # ASCII
        pts = [list(map(float, ln.split()[1:4])) for ln in raw.decode().splitlines() if ln.strip().startswith("vertex")]
        tri = np.array(pts, dtype=float).reshape(-1, 3, 3)
    flat = tri.reshape(-1, 3)
    uniq, inv = np.unique(np.round(flat, 9), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)
