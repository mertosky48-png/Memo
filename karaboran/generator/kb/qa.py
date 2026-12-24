"""Measured checks on the baked motion: body parts passing through each other, ground contact, foot slip."""
import warnings
import numpy as np
from numba import njit, prange, NumbaPerformanceWarning
from .rig import fk_batch
from .atlas import _place


warnings.simplefilter('ignore', NumbaPerformanceWarning)


@njit(cache=True)
def sat(ca, Ra, ha, cb, Rb, hb):
    """Penetration depth of two oriented boxes (0 when separated)."""
    d = cb - ca; best = 1e9
    for i in range(3):
        ax = Ra[:, i]; r = ha[i] + hb[0] * abs(ax @ Rb[:, 0]) + hb[1] * abs(ax @ Rb[:, 1]) + hb[2] * abs(ax @ Rb[:, 2]) - abs(ax @ d)
        if r <= 0: return 0.0
        best = min(best, r)
        ax = Rb[:, i]; r = hb[i] + ha[0] * abs(ax @ Ra[:, 0]) + ha[1] * abs(ax @ Ra[:, 1]) + ha[2] * abs(ax @ Ra[:, 2]) - abs(ax @ d)
        if r <= 0: return 0.0
        best = min(best, r)
    for i in range(3):
        for j in range(3):
            ax = np.cross(Ra[:, i], Rb[:, j]); l = np.sqrt(ax @ ax)
            if l < 1e-4: continue
            ax = ax / l
            r = ha[0] * abs(ax @ Ra[:, 0]) + ha[1] * abs(ax @ Ra[:, 1]) + ha[2] * abs(ax @ Ra[:, 2]) + hb[0] * abs(ax @ Rb[:, 0]) + hb[1] * abs(ax @ Rb[:, 1]) + hb[2] * abs(ax @ Rb[:, 2]) - abs(ax @ d)
            if r <= 0: return 0.0
            best = min(best, r)
    return best


@njit(cache=True, parallel=True)
def pairs(C, R, H, rad, A, B):
    """Deepest hit between index sets A and B for every frame. -> depth (T,), a (T,), b (T,)"""
    T = C.shape[0]; out = np.zeros(T); ia, ib = np.zeros(T, np.int64), np.zeros(T, np.int64)
    for t in prange(T):
        for x in A:
            for y in B:
                dx, dy, dz = C[t, x, 0] - C[t, y, 0], C[t, x, 1] - C[t, y, 1], C[t, x, 2] - C[t, y, 2]
                s = rad[x] + rad[y]
                if dx * dx + dy * dy + dz * dz > s * s: continue
                q = sat(C[t, x], R[t, x], H[x], C[t, y], R[t, y], H[y])
                if q > out[t]: out[t] = q; ia[t] = x; ib[t] = y
    return out, ia, ib


class Checker:
    def __init__(self, model):
        self.m = model; self.b = [x for x in model.boxes if x.mat not in ('mane', 'fin')]
        self.L = np.array([_place(x) for x in self.b]); self.bi = np.array([x.bone.index for x in self.b])
        self.cen = np.array([(x.frm + x.to) / 2 for x in self.b]); self.H = np.maximum(np.array([x.size / 2 for x in self.b]), 0.4)
        self.rad = np.linalg.norm(self.H, axis=1)
        g = {}
        def num(n):
            try: return int(n[-2:])
            except ValueError: return 99
        for i, x in enumerate(self.b):
            n = x.bone.name; soft = x.mat == 'membrane'
            for s in ('Center', 'Right', 'Left'):
                if n.startswith(f'{s}_Neck') and num(n) >= 5 or n in (f'{s}_Head', f'{s}_Jaw') or (s == 'Left' and n.startswith('Left_Head')): g.setdefault('neck' + s[0], []).append(i)
                if n in (f'{s}_Head', f'{s}_Jaw') or (s == 'Left' and n.startswith('Left_Head')) or n.startswith(f'{s}_Neck') and num(n) >= 9: g.setdefault('head' + s[0], []).append(i)
                if n.startswith(f'{s}_Tail') and num(n) >= 4: g.setdefault('tail' + s[0], []).append(i)
                if n.startswith(f'{s}_Tail') and num(n) >= 7: g.setdefault('tailend', []).append(i)
                if any(n == f'{s}_{k}' for k in ('Thigh', 'Shin', 'Ankle', 'Foot')) or n.startswith(f'{s}_Toe'): g.setdefault('leg' + s[0], []).append(i)
                if n.startswith(f'{s}_Wing') and not soft and any(k in n for k in ('Forearm', 'Hand', 'Thumb', 'Finger')): g.setdefault('wing' + s[0], []).append(i)
                if n.startswith(f'{s}_Wing') and soft: g.setdefault('skin' + s[0], []).append(i)
            if n in ('Hips', 'Spine', 'Chest') and x.name not in ('collar_r', 'collar_l', 'collar_center', 'collar_plate_r', 'collar_plate_l'): g.setdefault('torso', []).append(i)
            if 'Hip_Sail' in n and x.mat != 'fin': g.setdefault('sails', []).append(i)
            if 'Spire' in n: g.setdefault('spires', []).append(i)
        self.g = {k: np.array(v, np.int64) for k, v in g.items()}
        G = self.g; cat = lambda *k: np.concatenate([G[x] for x in k])
        self.tests = [('neck C-R', G['neckC'], G['neckR']), ('neck C-L', G['neckC'], G['neckL']), ('neck R-L', G['neckR'], G['neckL']), ('heads-torso', cat('headC', 'headR', 'headL'), G['torso']), ('necks-legs', cat('neckC', 'neckR', 'neckL'), cat('legR', 'legL')),
                      ('necks-wings', cat('neckC', 'neckR', 'neckL'), cat('wingR', 'wingL')), ('necks-spires', cat('neckC', 'neckR', 'neckL'), G['spires']), ('tail R-L', G['tailR'], G['tailL']), ('tails-legs', cat('tailR', 'tailL'), cat('legR', 'legL')),
                      ('tails-wings', G['tailend'], cat('wingR', 'wingL')), ('wings-torso', cat('wingR', 'wingL'), G['torso']), ('wings-spires', cat('wingR', 'wingL'), G['spires']), ('wings-legs', cat('wingR', 'wingL'), cat('legR', 'legL')), ('wing R-L', G['wingR'], G['wingL']), ('leg R-L', G['legR'], G['legL']), ('sails-tails', G['sails'], cat('tailR', 'tailL')), ('sails-wings', G['sails'], cat('wingR', 'wingL')), ('sails-legs', G['sails'], cat('legR', 'legL'))]

    def place(self, rot, pos, scl):
        W = fk_batch(self.m, rot, pos, scl)[:, self.bi]                       # (T,n,4,4)
        M = np.einsum('tnij,njk->tnik', W, self.L)
        C = np.einsum('tnij,nj->tni', M[..., :3, :3], self.cen) + M[..., :3, 3]
        R = M[..., :3, :3].copy(); R /= np.maximum(np.linalg.norm(R, axis=2, keepdims=True), 1e-9)
        return C, R

    def low(self, C, R):
        """Lowest point of every box (T,n)."""
        return C[..., 1] - np.einsum('tni,ni->tn', np.abs(R[..., 1, :]), self.H)

    def run(self, dense, floor=None, stride=4):
        t, rot, pos, scl = dense; C, R = self.place(rot[::stride], pos[::stride], scl[::stride])
        res = {}
        for name, A, B in self.tests:
            d, ia, ib = pairs(C, R, self.H, self.rad, A, B); k = int(d.argmax())
            if d[k] > 0: res[name] = (float(d[k]), float(t[::stride][k]), f'{self.b[ia[k]].bone.name}/{self.b[ia[k]].name}', f'{self.b[ib[k]].bone.name}/{self.b[ib[k]].name}', float((d > 4).mean()))
        y = self.low(C, R); y[:, [i for i, x in enumerate(self.b) if 'feeler' in x.name]] = 99
        if floor is not None: y[floor[::stride] < 0.97] = 99
        k = np.unravel_index(y.argmin(), y.shape)
        return res, (float(y.min()), float(t[::stride][k[0]]), f'{self.b[k[1]].bone.name}/{self.b[k[1]].name}'), C, R
