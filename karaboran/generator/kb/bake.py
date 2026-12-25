"""Sampled motion -> sparse Catmull-Rom keyframes, using GeckoLib's own spline to measure the error."""
import math
import numpy as np
from numba import njit

FPS = 48


@njit(cache=True)
def spline(v, keys):
    """Evaluate GeckoLib/Blockbench uniform Catmull-Rom through v[keys] at every sample. v: (T,3)"""
    T = v.shape[0]; n = keys.shape[0]
    out = np.empty((T, 3))
    for k in range(1, n):
        a, b = keys[k - 1], keys[k]
        p0 = v[keys[k - 2]] if k >= 2 else v[a]
        p1, p2 = v[a], v[b]
        p3 = v[keys[k + 1]] if k + 1 < n else v[b]
        for i in range(a, b + 1):
            d = (i - a) / (b - a)
            for c in range(3):
                out[i, c] = 0.5 * (2 * p1[c] + (p2[c] - p0[c]) * d + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * d * d
                                   + (3 * p1[c] - p0[c] - 3 * p2[c] + p3[c]) * d * d * d)
    return out


def fit(v, tol, loop, min_gap=2):
    """Greedy refinement with 2:1 grading between neighbouring gaps."""
    T = len(v) - 1
    if np.abs(v - v[0]).max() < tol * 0.6:
        return np.array([0]) if np.abs(v[0]).max() > 1e-3 or True else None
    n0 = max(4 if loop else 2, int(math.ceil(T / FPS / 1.6)))
    keys = sorted({int(round(T * i / n0)) for i in range(n0 + 1)})
    for _ in range(40):
        ka = np.array(keys, np.int64)
        err = np.abs(spline(v, ka) - v).max(1)
        new = set()
        for a, b in zip(keys[:-1], keys[1:]):
            if b - a > min_gap and err[a:b + 1].max() > tol: new.add((a + b) // 2)
        if not new: break
        keys = sorted(set(keys) | new)
        while True:                                                       # grading keeps uniform-parameter splines from overshooting
            g = np.diff(keys); add = set()
            for i in range(len(g)):
                if (i and g[i] > 2.05 * g[i - 1] or i + 1 < len(g) and g[i] > 2.05 * g[i + 1]) and g[i] > min_gap + 1: add.add((keys[i] + keys[i + 1]) // 2)
            if not add: break
            keys = sorted(set(keys) | add)
    return np.array(keys, np.int64)


def reach(model, W0):
    """How far geometry extends from each joint: big lever arms get tighter tolerances."""
    C, I, _ = model.box_corners(W0)
    piv = model.pivots_world(W0)
    n = len(model.bones); r = np.full(n, 6.0)
    for b in range(n):
        q = C[I == b].reshape(-1, 3)
        if len(q): r[b] = max(r[b], np.linalg.norm(q - piv[b], axis=1).max())
    for b in reversed(model.bones):
        if b.parent is not None:
            i, j = b.index, b.parent.index
            r[j] = max(r[j], r[i] + np.linalg.norm(piv[i] - piv[j]))
    return r


def bake(rig, name, fn, length, loop, timeline=(), only=None, ground=True, detail=1.0):
    """fn(t) -> Pose. Returns a dict for the exporters plus the dense samples for the checks."""
    n = int(round(length * FPS)); t = np.linspace(0, length, n + 1)
    rot, pos, scl = rig.solve(fn(t), t, loop == 'loop', ground=ground)
    m = rig.m
    if not hasattr(rig, 'reach'): rig.reach = reach(m, rig.W0)
    d = rot - rig.rest[None]
    d = np.unwrap(d * math.pi / 180, axis=0) * 180 / math.pi
    d -= 360 * np.round(d[:1] / 360)
    bones = {}; gap = 0.0; dense = {}
    for b in m.bones:
        i = b.index
        if only is not None and not only(b.name): continue
        ch = {}
        for key, v, tol, dec, base in (('rotation', d[:, i] * (-1, -1, 1), min(1.6, max(0.16, detail * 4.2 / rig.reach[i] * 57.3)), 2, 0.0),
                                       ('position', pos[:, i] * (-1, 1, 1), 0.8 * detail, 2, 0.0), ('scale', scl[:, i], 0.04 * max(detail, 0.7), 3, 1.0)):
            v = np.array(v)
            if np.abs(v - base).max() < {'rotation': 0.06, 'position': 0.05, 'scale': 0.004}[key]:
                if only is not None and key == 'rotation': ch[key] = [(0.0, (0, 0, 0))]
                continue
            if loop == 'loop':
                gap = max(gap, np.abs(v[-1] - v[0]).max() / (1 if key != 'scale' else 0.05)); v[-1] = v[0]
            v = np.round(v, dec) + 0.0
            ks = fit(v, tol, loop == 'loop')
            ch[key] = [(k / FPS, tuple(v[k])) for k in ks]
        if ch: bones[b.name] = ch
    return dict(id=f'animation.karaboran.{name}', name=name, loop=loop, length=length, bones=bones, timeline=list(timeline), snapping=FPS,
                gap=gap, dense=(t, rot, pos, scl), floor=rig.floor.copy())


def play(rig, a, t):
    """Pose the rig from the exported keyframes (what the game will show), not from the design curves."""
    T, n = len(t), len(rig.m.bones)
    out = dict(rotation=np.tile(rig.rest, (T, 1, 1)), position=np.zeros((T, n, 3)), scale=np.ones((T, n, 3)))
    sign = dict(rotation=(-1, -1, 1), position=(-1, 1, 1), scale=(1, 1, 1))
    for b, chans in a['bones'].items():
        i = rig.idx[b]
        for ch, keys in chans.items():
            kt = np.array([k[0] for k in keys]); kv = np.array([k[1] for k in keys], float)
            if len(kt) == 1: v = np.tile(kv[0], (T, 1))
            else:
                j = np.clip(np.searchsorted(kt, t, 'right'), 1, len(kt) - 1); d = np.clip((t - kt[j - 1]) / (kt[j] - kt[j - 1]), 0, 1)[:, None]
                p1, p2 = kv[j - 1], kv[j]; p0 = np.where((j < 2)[:, None], p1, kv[np.maximum(j - 2, 0)]); p3 = np.where((j + 1 >= len(kt))[:, None], p2, kv[np.minimum(j + 1, len(kt) - 1)])
                v = 0.5 * (2 * p1 + (p2 - p0) * d + (2 * p0 - 5 * p1 + 4 * p2 - p3) * d * d + (3 * p1 - p0 - 3 * p2 + p3) * d ** 3)
            v = v * sign[ch]
            out[ch][:, i] = rig.rest[i] + v if ch == 'rotation' else v
    return t, out['rotation'], out['position'], out['scale']
