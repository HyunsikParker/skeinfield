"""Local surface charts and a crop-only ink volume. All arrays are z, y, x."""

from dataclasses import dataclass
from itertools import islice

import numpy as np
from scipy import ndimage as nd


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=0), 1e-6)


def principal_frame(prob):
    """Right-handed frame in array order. Keep the vertical near the scan axis."""
    g = np.stack(
        [
            (
                np.roll(prob, -1, k)[2:-2:3, 2:-2:3, 2:-2:3]
                - np.roll(prob, 1, k)[2:-2:3, 2:-2:3, 2:-2:3]
            ).ravel()
            for k in range(3)
        ]
    )
    n = np.linalg.eigh(g @ g.T)[1][:, -1]
    n *= 1.0 if n[np.argmax(abs(n))] >= 0 else -1.0
    up = np.eye(3, dtype="f")[int(abs(n[0]) > 0.92)]
    v = unit(up - n.dot(up) * n)
    return np.stack([n, v, np.cross(n, v)], axis=1)


def point_grid(frame, center, depth, v, u):
    x = np.asarray(np.broadcast_arrays(depth, v, u), dtype="f")
    return center + (frame @ x.reshape(3, -1)).reshape(x.shape)


def read(a, xyz, mode="constant", order=1):
    return nd.map_coordinates(a, xyz, output=np.float32, order=order, mode=mode)


def ridges(prob, frame, step=4):
    side = len(prob)
    center = (side - 1) * 0.5
    # Project the cube corners to find the enclosing box in the local frame.
    rd, rv, ru = np.ceil(abs(frame).sum(axis=0) * (center + 1) / step).astype(int)
    heights = np.arange(-rd * step, rd * step + 1, dtype="f")
    v = np.arange(-rv, rv + 1, dtype="f") * step
    u = np.arange(-ru, ru + 1, dtype="f") * step
    coords = point_grid(
        frame, center, heights[:, None, None], v[None, :, None], u[None, None, :]
    )
    signal = read(prob, coords)
    sm = nd.gaussian_filter1d(signal, 0.85, axis=0)
    peak = (sm > 0.28) & (sm > np.roll(sm, 1, axis=0)) & (sm >= np.roll(sm, -1, axis=0))
    iz, iv, iu = np.nonzero(peak)
    selection = np.arange(-3, 4)[:, None] + iz
    weight = signal[selection.clip(0, len(heights) - 1), iv, iu]
    mass = weight.sum(0)
    height = heights[iz] + (np.arange(-3, 4, dtype="f") @ weight) / np.maximum(0.01, mass)
    return v, u, iv, iu, height, sm[iz, iv, iu]


def ribbons(iv, iu, h, quality, shape, step=4):
    """Kruskal with an exclusion set. No component has two contacts on one ray."""
    count = len(h)
    ray = iv * shape[1] + iu
    occupied = [1 << int(j) for j in ray]
    root = list(range(count))
    size = [1] * count

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    columns = {}
    for i, c in enumerate(ray.tolist()):
        columns.setdefault(c, []).append(i)
    edges = []
    height = h.tolist()
    conf = quality.tolist()
    max_gap = 1.6 * step
    for r, nodes in columns.items():
        for s in (r + shape[1], r + 1):
            if s not in columns or (s == r + 1 and s % shape[1] == 0):
                continue
            # Both columns are sorted by increasing depth.
            j = 0
            other = columns[s]
            for x in nodes:
                while j < len(other) and height[other[j]] < height[x] - max_gap:
                    j += 1
                for y in other[j:]:
                    dist = abs(height[x] - height[y])
                    if dist > max_gap:
                        break
                    edges.append((dist + 1 - min(conf[x], conf[y]), x, y))
    for _, x, y in sorted(edges):
        i, j = find(x), find(y)
        if i == j or occupied[i] & occupied[j]:
            continue
        if size[i] < size[j]:
            i, j = j, i
        occupied[i] |= occupied[j]
        size[i] += size[j]
        root[j] = i

    groups = {}
    for i in range(count):
        j = find(i)
        if size[j] >= 55:
            groups.setdefault(j, []).append(i)
    return [np.asarray(g) for g in sorted(groups.values(), key=len, reverse=True)]


@dataclass
class Chart:
    center: float
    frame: np.ndarray
    v: int
    u: int
    depth: np.ndarray
    support: np.ndarray

    def points(self):
        a, b = np.ogrid[: self.depth.shape[0], : self.depth.shape[1]]
        return point_grid(self.frame, self.center, self.depth, a + self.v, b + self.u)

    def normals(self):
        dv, du = np.gradient(self.depth)
        x = np.stack([np.ones_like(dv), -dv, -du])
        return unit((self.frame @ x.reshape(3, -1)).reshape(x.shape))


def make_chart(side, F, idx, ridge, step=4):
    v, u, rows, cols, z, quality = ridge
    i, j = rows[idx], cols[idx]
    i0, j0 = i.min(), j.min()
    shape = (i.max() - i0 + 1, j.max() - j0 + 1)
    depth = np.zeros(shape, "f")
    valid = np.zeros(shape, "f")
    key = (i - i0, j - j0)
    depth[key] = z[idx]
    valid[key] = quality[idx]
    # Fill before low-pass filtering to preserve slopes near small holes.
    distance, nn = nd.distance_transform_edt(valid == 0, return_indices=True)
    fill = depth[tuple(nn)]
    h = nd.gaussian_filter(fill, 0.96, mode="nearest")
    cover = np.exp(-0.56 * distance**2).astype("f")
    shape2 = tuple(step * (s - 1) + 1 for s in shape)
    assert min(shape2) > 1
    yy, xx = np.indices(shape2, dtype="f") / step
    return Chart(
        (side - 1) * 0.5,
        F,
        int(v[i0]),
        int(u[j0]),
        read(h, [yy, xx], mode="nearest", order=3),
        read(cover, [yy, xx], mode="nearest"),
    )


def axes(length):
    if length <= 224:
        return [(length - 224) // 2]
    return list(
        np.rint(np.linspace(0, length - 224, int(np.ceil((length - 224) / 168)) + 1)).astype(
            int
        )
    )


def cut(image, v, u):
    # Reflect within the crop, never fetch outside the support.
    def fold(a, n):
        r = np.arange(a, a + 224) % (2 * n - 2)
        return np.minimum(r, 2 * n - 2 - r)

    i, j = fold(v, image.shape[-2]), fold(u, image.shape[-1])
    return image[..., i[:, None], j]


def orient(vol, xyz, normals, support):
    dots = []
    ids = support > 0.9
    x = xyz[:, ids][:, ::4]
    n = normals[:, ids][:, ::4]
    for distance in (3, 5, 7):
        dots.append(
            read(vol, x + n * distance, "nearest") - read(vol, x - n * distance, "nearest")
        )
    return float(np.median(np.mean(dots, axis=0)))


def views(raw, charts):
    # Coiled leaves tend to face the same way across a 1.84 mm cube.
    # A single leaf can have a brighter neighbor on its air side.
    votes = []
    for chart in charts:
        delta = orient(raw, chart.points(), chart.normals(), chart.support)
        votes.append((np.clip(delta, -24.0, 24.0), float(chart.support.sum())))
    decision = sum(delta * area for delta, area in votes)
    depth_sign = -1 if decision >= 0 else 1
    for chart, (contrast, _) in zip(charts, votes):
        xyz = chart.points()
        normals = chart.normals()
        volume = read(
            raw,
            xyz[:, None]
            + (depth_sign * np.arange(-8, 9, dtype="f")[:, None, None]) * normals[:, None],
            "reflect",
        )
        for v in axes(chart.depth.shape[0]):
            for u in axes(chart.depth.shape[1]):
                if cut(chart.support, v, u).sum() > 600:
                    yield chart, v, u, contrast, cut(volume, v, u)


def boxes(shape, v, u):
    R, C = shape
    return (
        (slice(max(0, v), min(v + 224, R)), slice(max(0, u), min(u + 224, C))),
        (slice(max(0, -v), min(224, R - v)), slice(max(0, -u), min(224, C - u))),
    )


def reconstruct(raw, prob, reader, limit=160):
    """Each chart has one depth per ray. Blend only views of the same chart."""
    assert raw.ndim == 3 and raw.shape == prob.shape and len(set(raw.shape)) == 1
    F = principal_frame(prob)
    ridge = ridges(prob, F)
    groups = ribbons(*ridge[2:], (len(ridge[0]), len(ridge[1])))
    charts = []
    for idx in groups[:50]:
        if min(np.ptp(ridge[2][idx]), np.ptp(ridge[3][idx])) < 3:
            continue
        charts.append(make_chart(len(raw), F, idx, ridge))
    info = dict(charts=len(charts), patches=0)
    win = 0.035 + np.hanning(224).astype("f")
    weights = win[:, None] * win
    ink = {}
    total = {}
    todo = islice(views(raw, charts), limit)
    while jobs := list(islice(todo, 2)):
        patches = np.stack([t[-1] for t in jobs])
        estimates = reader(patches, batch=2)
        if not np.isfinite(estimates).all():
            raise ArithmeticError("nonfinite reader probabilities")
        info["patches"] += len(jobs)
        for pred, (chart, v, u, _, _) in zip(estimates, jobs, strict=True):
            k = id(chart)
            if k not in ink:
                ink[k] = np.zeros_like(chart.depth)
                total[k] = np.zeros_like(chart.depth)
            a, b = boxes(chart.depth.shape, v, u)
            ink[k][a] += weights[b] * pred[b]
            total[k][a] += weights[b]
    if not ink:
        return np.zeros_like(prob), info
    return deposit(prob, F, charts, ink, total), info


def deposit(prob, F, charts, ink, total):
    """Assign each voxel to at most one chart, even before weighting by ink."""
    out = np.zeros(prob.shape, dtype="f")
    points = np.stack(np.nonzero(prob > 0.04))
    if not points.size:
        return out
    loc = F.T @ (points.astype("f") - (len(prob) - 1) * 0.5)
    scores = np.zeros(points.shape[1], "f")
    closest = np.full_like(scores, np.inf)
    runner_up = np.full_like(scores, np.inf)
    for chart in charts:
        k = id(chart)
        if k not in ink:
            continue
        pix = ink[k] / np.maximum(total[k], 1.0e-7)
        v, u = loc[1] - chart.v, loc[2] - chart.u
        use = (v >= 0) & (v <= pix.shape[0] - 1) & (u >= 0) & (u <= pix.shape[1] - 1)
        use &= (loc[0] >= chart.depth.min() - 6) & (loc[0] <= chart.depth.max() + 6)
        j = np.flatnonzero(use)
        vu = np.stack((v[j], u[j]))
        diff = loc[0, j] - read(chart.depth, vu)
        near = abs(diff) < 4.0
        j = j[near]
        vu = vu[:, near]
        if len(j):
            support = read(chart.support, vu)
            keep = support >= 0.1
            vu = vu[:, keep]
            dist = np.abs(diff[near][keep])
            j = j[keep]
            density = read(pix, vu) * np.sqrt(support[keep])
            density *= np.exp(-0.5 * (dist / 1.65) ** 2)
            # Resolve the owner by distance, never by which sheet is darker.
            prior = closest[j]
            runner_up[j] = np.minimum(runner_up[j], np.maximum(prior, dist))
            update = dist < prior
            scores[j[update]] = density[update]
            closest[j[update]] = dist[update]
    # In the overlap, taper to zero at equal distance. A single unopposed
    # sheet keeps the original normal profile, even near an edge.
    conflict = np.isfinite(runner_up)
    first = closest[conflict]
    second = runner_up[conflict]
    ratio = np.divide(
        2 * first, first + second, out=np.ones_like(first), where=first + second > 0.0
    )
    scores[conflict] *= 1.0 - ratio**4
    out[tuple(points)] = scores * prob[tuple(points)] ** 0.22
    return out
