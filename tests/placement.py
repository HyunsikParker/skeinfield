"""Probe whether a painted sheet contributes to a nearby empty one.

Supply the charts and their ink directly. This isolates the 3D placement rule
from chart detection and the ink reader. Coordinates are synthetic.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from skeinfield import charts


def pair(module, gap, tilt, reverse):
    n = 80
    y, x = np.indices((n, n), dtype="f")
    f = np.eye(3, dtype="f")
    mid = (n - 1) / 2
    z = mid + tilt * (x - mid) + 1.6 * np.sin(y / 13.0) + np.cos(x / 10.0)
    a, b = z - gap / 2, z + gap / 2
    if reverse:
        a, b = b, a
    # Use odd lateral dimensions inside a cube with an even side: integer local
    # chart coordinates from -39..39 and half-integer center in the cube.
    yy, xx = np.indices((n - 1, n - 1), dtype="f") + 0.5
    charts = []
    inks = {}
    weights = {}
    for i, h in enumerate((a, b)):
        depth = map_coordinates(h, [yy, xx], order=1) - mid
        support = np.ones_like(depth)
        chart = module.Chart(mid, f, -39, -39, depth, support)
        charts.append(chart)
        inks[id(chart)] = support.copy() if i == 0 else np.zeros_like(support)
        weights[id(chart)] = support.copy()
    axis = np.arange(n, dtype="f")[:, None, None]
    prob = np.exp(-0.5 * (np.minimum(abs(axis - a), abs(axis - b)) / 1.45) ** 2)
    result = module.deposit(prob, f, charts, inks, weights)
    bounds = np.s_[8:-8, 8:-8]

    def read(coord, half):
        slab = np.stack(
            [
                map_coordinates(result, [coord + d, y, x], order=1)[bounds]
                for d in range(-half, half + 1)
            ]
        )
        return slab.max(0)

    own = read(a, 2)
    other = read(b, 2)
    return dict(
        target=float(own.mean()),
        foil=float(other.mean()),
        p99=float(np.percentile(other, 99)),
        center=float(read(b, 0).max()),
    )


def assay(module):
    return [
        pair(module, g, s, r)
        for g in (5.0, 6.0, 7.0, 8.0)
        for s in (0.0, 0.3)
        for r in (True, False)
    ]


def old_deposit(prob, F, contact_list, ink, total):
    out = np.zeros_like(prob)
    points = np.stack(np.nonzero(prob > 0.04))
    if not points.size:
        return out
    loc = F.T @ (points.astype("f") - (len(prob) - 1) * 0.5)
    scores = np.zeros(points.shape[1], "f")
    for chart in contact_list:
        k = id(chart)
        if k not in ink:
            continue
        pix = ink[k] / np.maximum(total[k], 1.0e-7)
        v, u = loc[1] - chart.v, loc[2] - chart.u
        use = (v >= 0) & (v <= pix.shape[0] - 1) & (u >= 0) & (u <= pix.shape[1] - 1)
        use &= (loc[0] >= chart.depth.min() - 6) & (loc[0] <= chart.depth.max() + 6)
        j = np.flatnonzero(use)
        vu = np.stack((v[j], u[j]))
        diff = loc[0, j] - charts.read(chart.depth, vu)
        near = abs(diff) < 4.0
        j = j[near]
        vu = vu[:, near]
        if len(j):
            density = charts.read(pix, vu) * np.sqrt(charts.read(chart.support, vu))
            density *= np.exp(-0.5 * (diff[near] / 1.65) ** 2)
            scores[j] = np.maximum(scores[j], density)
    out[tuple(points)] = scores * prob[tuple(points)] ** 0.22
    return out


if __name__ == "__main__":
    from types import SimpleNamespace

    prior = SimpleNamespace(Chart=charts.Chart, deposit=old_deposit)
    for name, method in [("max", prior), ("ownership", charts)]:
        rows = assay(method)
        print(name, {key: round(float(np.mean([r[key] for r in rows])), 8) for key in rows[0]})
