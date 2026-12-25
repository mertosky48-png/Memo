"""Pose solver: a few dozen readable controls -> every bone, for all frames at once.

* legs use IK so planted feet stay planted
* necks and tails are described by world-space curves and then run through a spring chain, which
  gives drag, overlap and settling without hand-keying 68 segments
* wings blend between a spread and a Z-folded pose; membranes shrink with the finger angles
"""
import math
import numpy as np
from numba import njit
from . import shape
from .core import euler

NECKS = ('Center', 'Left', 'Right')
SX = {'Right': 1.0, 'Left': -1.0}
D2R = math.pi / 180


# --------------------------------------------------------------------------- batch math (T,3,3)
def Eul(x, y, z):
    x, y, z = np.broadcast_arrays(*(np.asarray(v, float) * D2R for v in (x, y, z)))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    R = np.empty(x.shape + (3, 3))
    R[..., 0, 0] = cz * cy; R[..., 0, 1] = cz * sy * sx - sz * cx; R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy; R[..., 1, 1] = sz * sy * sx + cz * cx; R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy; R[..., 2, 1] = cy * sx; R[..., 2, 2] = cy * cx
    return R


def toEul(R):
    y = np.arcsin(np.clip(-R[..., 2, 0], -1, 1))
    x = np.arctan2(R[..., 2, 1], R[..., 2, 2]); z = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([x, y, z], -1) / D2R


def T_(R):
    return np.swapaxes(R, -1, -2)


def mv(R, v):
    return np.einsum('...ij,...j->...i', R, v)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --------------------------------------------------------------------------- spring chain
@njit(cache=True)
def springs(target, force, dt, om, zeta, cycles):
    T, n = target.shape
    x, v = target[0].copy(), np.zeros(n)
    out = np.empty((T, n)); sub = 4; h = dt / sub
    for c in range(cycles):
        for i in range(T):
            out[i] = x
            j = i + 1 if i + 1 < T else (1 if cycles > 1 else T - 1)
            for s in range(sub):
                a = s / sub
                for k in range(n):
                    g = target[i, k] + (target[j, k] - target[i, k]) * a
                    f = force[i, k] + (force[j, k] - force[i, k]) * a
                    v[k] += h * (om[k] * om[k] * (g - x[k]) - 2 * zeta * om[k] * v[k] + f)
                    x[k] += h * v[k]
    return out


def cp(vals, n):
    """Four control values at s = 0, 1/3, 2/3, 1 -> smooth profile over n segments. (T,n)"""
    a, b, c, d = (np.atleast_1d(np.asarray(v, float)) for v in vals)
    a, b, c, d = np.broadcast_arrays(a, b, c, d)
    s = np.linspace(0, 1, n)[None, :]
    P = np.stack([a, b, c, d], -1)
    x = np.array([0, 1 / 3, 2 / 3, 1])
    out = 0
    for i in range(4):
        w = 1.0
        for j in range(4):
            if j != i: w = w * (s - x[j]) / (x[i] - x[j])
        out = out + P[:, i:i + 1] * w
    return out


# --------------------------------------------------------------------------- controls
WING_SPREAD = dict(U=(0, 0, 0), F=(0, 0, 0), H=(0, 0, 0), f=(0, 0, 0, 0), b=(0, 0, 0, 0))
# absolute local angles of the folded wing
WING_FOLD = dict(U=(0, -56, 83), F=(0, 117, -5), H=(0, -170, 8), f=(-3, -12, -21, -30), b=(-3, -3, -3, -3), T=(0, -40, 0))


# lowest points of every skull and jaw (head-local, jaw-local)
PROBE = {'Center': ([(0, -14, -100), (0, -15, -40)], [(0, -12, -90), (0, -31, -72)]), 'Right': ([(27, -13, -84), (-27, -13, -84), (54, -28, 6), (-54, -28, 6)], [(20, -22, -95), (-20, -22, -95), (0, -23, -12)]),
         'Left': ([(0, -14, -122), (0, -11, -20)], [(0, -8, -101), (0, -11, -70)])}


class Pose(dict):
    """Control values with defaults. Values may be scalars or arrays over time."""
    def __missing__(self, k):
        return 0.0

    def add(self, **kw):
        for k, v in kw.items(): self[k] = self[k] + v
        return self


class Rig:
    def __init__(self, model):
        self.m = model
        self.idx = {b.name: b.index for b in model.bones}
        self.rest = model.rest()
        W = model.fk(); self.P0 = model.pivots_world(W); self.W0 = W
        self.off = np.array([b.pivot - (b.parent.pivot if b.parent else 0) for b in model.bones])
        self.par = [b.parent.index if b.parent else -1 for b in model.bones]
        self.foot0 = {s: self.P0[self.idx[f'{s}_Foot']].copy() for s in SX}
        self.L1 = np.linalg.norm(self.off[self.idx['Right_Shin']]); self.L2 = np.linalg.norm(self.off[self.idx['Right_Ankle']])
        self.L3 = np.linalg.norm(self.off[self.idx['Right_Foot']])
        self.neck_p = {n: np.array(shape.NECK_REST[n]['pitch'], float) for n in NECKS}
        self.neck_y = {n: np.array(shape.NECK_REST[n]['yaw'], float) for n in NECKS}
        self.tail_p = np.array(shape.TAIL_REST, float)
        self.tail_y = np.cumsum([17.0] + [-0.8] * (shape.TAIL_N - 1))
        self.root_p = np.array(shape.TAIL_ROOT_REST, float)

    # ------------------------------------------------------------------ solve
    def solve(self, p, t, loop, ground=True, only=None):
        """p: Pose, t: (T,) seconds. Returns rot (T,n,3) absolute degrees, pos (T,n,3), scl (T,n,3)."""
        self.T = T = len(t); n = len(self.m.bones); self.dt = t[1] - t[0]; self.loop = loop; self.time = t
        self.rot = np.tile(self.rest, (T, 1, 1)); self.pos = np.zeros((T, n, 3)); self.scl = np.ones((T, n, 3))
        self.R = [None] * n; self.X = [None] * n                       # world rotation / pivot position
        self.p = p; self.ground = ground
        self.floor = np.broadcast_to(np.asarray(p.get('floor', 1.0 if ground else 0.0), float), (T,)).copy()
        A = lambda v: np.broadcast_to(np.asarray(v, float), (T,)).copy()
        self.A = A
        self.world('Root')
        self.setrot('Body', (p['body_pitch'], p['body_yaw'], p['body_roll'])); self.setpos('Body', (p['body_x'], p['body_y'], p['body_z'])); self.world('Body')
        self.addrot('Hips', (p['hips_pitch'], p['hips_yaw'], p['hips_roll'])); self.world('Hips')
        self.addrot('Spine', (p['spine_pitch'], p['spine_yaw'], p['spine_roll'])); self.world('Spine')
        self.addrot('Chest', (p['chest_pitch'], p['chest_yaw'], p['chest_roll']))
        b = A(p['breath']); i = self.idx['Chest']
        self.world('Chest')
        self.torso_extras(b)
        for s in ('Right', 'Left'): self.leg(s)
        for s in ('Right', 'Left'): self.wing(s)
        for nk in NECKS: self.neck(nk)
        self.tails()
        self.hip_sails()
        for bn in self.m.bones:
            if self.R[bn.index] is None: self.world(bn.name)
        return self.rot, self.pos, self.scl

    def setrot(self, name, r):
        i = self.idx[name]
        for a in range(3): self.rot[:, i, a] = self.rest[i, a] + r[a]
    addrot = setrot

    def setpos(self, name, v):
        i = self.idx[name]
        for a in range(3): self.pos[:, i, a] = v[a]

    def world(self, name):
        i = self.idx[name]; r = self.rot[:, i]; L = Eul(r[:, 0], r[:, 1], r[:, 2]); q = self.par[i]
        if q < 0: self.R[i] = L; self.X[i] = self.pos[:, i] + self.off[i]
        else:
            self.R[i] = self.R[q] @ L
            self.X[i] = self.X[q] + mv(self.R[q], (self.off[i] + self.pos[:, i]) * 1.0)
        return self.R[i]

    def from_world(self, name, Rw):
        """Set a bone from a desired world orientation."""
        i = self.idx[name]; q = self.par[i]
        e = toEul(T_(self.R[q]) @ Rw)
        for a in range(3):
            u = np.unwrap(e[:, a] * D2R) / D2R
            u += 360 * np.round((self.rest[i, a] - u[0]) / 360)
            self.rot[:, i, a] = u
        return self.world(name)

    # ------------------------------------------------------------------ torso
    def torso_extras(self, b):
        p, A = self.p, self.A
        i = self.idx['Chest']
        self.scl[:, self.idx['Storm_Core']] = (1 + 0.05 * A(p['core']))[:, None]
        op = A(p['core_open'])
        self.addrot('Storm_Core_Shutter_Right', (0, -58 * op, 0)); self.addrot('Storm_Core_Shutter_Left', (0, 58 * op, 0))
        ring, mane = A(p['ring']), A(p['mane'])
        for k in range(1, 6):
            for s, sx in SX.items():
                lag = 0.3 + 0.7 * k / 5
                self.addrot(f'{s}_Spire_{k}', (4 * ring * (k - 3) / 2 + p['spire_shake'] * math.sin(k * 2.1), 0, -sx * 13 * ring))
        self.addrot('Mane_Top', (-20 * mane + 1.5 * b, 0, 0)); self.addrot('Right_Mane', (-8 * mane, 10 * mane + 1.5 * b, 12 * mane)); self.addrot('Left_Mane', (-8 * mane, -10 * mane - 1.5 * b, -12 * mane))

    # ------------------------------------------------------------------ legs
    def leg(self, s):
        p, A, sx = self.p, self.A, SX[s]
        k = s[0]
        g = lambda n: A(p[f'{n}_{k}'])
        c = lambda n: g(n) + A(p[n])                                      # side value + common value
        foot = self.foot0[s] + np.stack([c('foot_x') * sx, c('foot_y'), c('foot_z')], -1)
        heel, fyaw = c('heel'), c('foot_yaw') * sx
        air = np.clip(g('air') + A(p['air']), 0, 1)
        hi = self.idx['Hips']; ti = self.idx[f'{s}_Thigh']
        H = self.X[hi] + mv(self.R[hi], self.off[ti])
        meta = 46.5 + c('meta') - heel * 0.62                             # lean of the metatarsus from vertical
        yaw0 = fyaw + A(p['body_yaw']) * 0.0
        F = Eul(0, yaw0, 0)
        v = np.where((heel >= 0)[:, None], np.array((0, -4.0, -27.0)), np.array((0, -14.0, 20.0)))
        foot = foot + mv(F, v) - mv(F @ Eul(-heel, 0, 0), v)
        d3 = mv(F, np.stack([np.zeros(self.T), np.cos(meta * D2R), np.sin(meta * D2R)], -1))
        ank = foot + d3 * self.L3
        D = ank - H; dist = np.linalg.norm(D, axis=-1)
        L1, L2 = self.L1, self.L2
        d = np.clip(dist, abs(L1 - L2) + 12, (L1 + L2) * 0.985)
        u = D / dist[:, None]
        # knee side comes from the leg plane itself, so it can never flip when the leg trails behind the hip
        X1 = mv(F, np.tile((1.0, 0, 0), (self.T, 1))); X1 = unit(X1 - u * np.sum(X1 * u, -1, keepdims=True))
        fw = np.cross(X1, u); want = mv(F, np.tile(unit(np.array((0.85 * sx, 0.70, -0.45))), (self.T, 1)))
        k1 = np.unwrap(np.arctan2(np.sum(want * X1, -1), np.sum(want * fw, -1)))    # lying down: knees point outwards and up
        w = np.clip(A(p['knee_out']) / 60.0, 0, 1); k0 = 9.0 * D2R * sx
        ko = k0 + (k1 - 2 * np.pi * np.round((k1[:1] - k0) / (2 * np.pi)) - k0) * w
        pole = fw * np.cos(ko)[:, None] + X1 * np.sin(ko)[:, None]
        ca = (L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d); sa = np.sqrt(np.clip(1 - ca ** 2, 0, 1))
        K = H + (u * ca[:, None] + pole * sa[:, None]) * L1
        A2 = H + u * d[:, None]
        N = unit(np.cross(u, pole))                                       # leg plane normal, points to +X

        def frame(dirn, N):
            y = -unit(dirn); z = np.cross(N, y)
            return np.stack([N, y, z], -1)
        ik = {}
        R1 = frame(K - H, N); R2 = frame(A2 - K, N)
        df = foot - A2
        N3 = unit(mv(F, np.tile((1.0, 0, 0), (self.T, 1)))); y3 = unit(df); N3 = unit(N3 - y3 * np.sum(N3 * y3, -1, keepdims=True))
        R3 = frame(df, N3)
        Rf = Eul(-heel, yaw0, 0)
        for nm, Rw in ((f'{s}_Thigh', R1), (f'{s}_Shin', R2), (f'{s}_Ankle', R3), (f'{s}_Foot', Rf)):
            self.from_world(nm, Rw)
            ik[nm] = self.rot[:, self.idx[nm]].copy()
        if air.max() > 0:                                                 # flight: forward kinematics
            fk = {f'{s}_Thigh': (g('thigh') + A(p['thigh']), 0, sx * (5 + A(p['splay']))), f'{s}_Shin': (g('shin') + A(p['shin']), 0, 0),
                  f'{s}_Ankle': (g('ankle') + A(p['ankle']), 0, 0), f'{s}_Foot': (g('footp') + A(p['footp']), 0, 0)}
            for nm, r in fk.items():
                i = self.idx[nm]
                for a in range(3): self.rot[:, i, a] = ik[nm][:, a] * (1 - air) + r[a] * air
                self.world(nm)
        curl = g('toe') + A(p['toe'])
        for j, w in ((1, 1.0), (2, 1.0), (3, 1.0), (4, -0.8)):
            self.addrot(f'{s}_Toe_{j}', (heel * (1.0 if j < 4 else -0.3) * (1 - air) - curl * abs(w) * air, (4 if j == 3 else -4 if j == 1 else 0) * sx * A(p['toe_spread']), 0))

    # ------------------------------------------------------------------ wings
    def wing(self, s):
        p, A, sx, k = self.p, self.A, SX[s], s[0]
        g = lambda n: A(p[n]) + A(p[f'{n}_{k}'])
        fo = np.clip(g('fold'), -0.2, 1.0)
        f1 = np.clip(fo, 0, 1)
        es = lambda a, b: (lambda q: q * q * (3 - 2 * q))(np.clip((f1 - a) / (b - a), 0, 1))
        fu, ff, fh, fg = es(0, 0.95), es(0.02, 0.98), es(0.05, 1.0), es(0.0, 0.8)
        base = f'{s}_Wing_'
        r = lambda n: self.rest[self.idx[base.replace('Left', 'Right') + n]] if False else self.rest[self.idx['Right_Wing_' + n]]

        def put(n, x, y, z):
            i = self.idx[base + n]
            self.rot[:, i, 0] = x; self.rot[:, i, 1] = y * sx; self.rot[:, i, 2] = z * sx
        R0, U0, F0, H0 = r('Root'), r('Upper'), r('Forearm'), r('Hand')
        lp = lambda a, b, w: a + (b - a) * w
        put('Root', R0[0] + g('root_pitch'), R0[1] + g('root_yaw'), R0[2] + g('root_roll'))
        flap, sw, tw = g('flap'), g('sweep'), g('twist')
        W = WING_FOLD
        put('Upper', lp(U0[0], W['U'][0], fu) + tw, lp(U0[1], W['U'][1], fu) + sw, lp(U0[2], W['U'][2], fu) + flap)
        put('Forearm', lp(F0[0], W['F'][0], ff) + g('twist2'), lp(F0[1], W['F'][1], ff) + g('elbow'), lp(F0[2], W['F'][2], ff) + g('flap2'))
        put('Hand', lp(H0[0], W['H'][0], fh) + g('twist3'), lp(H0[1], W['H'][1], fh) + g('wrist'), lp(H0[2], W['H'][2], fh) + 0.55 * g('flap3'))
        put('Thumb', 0, lp(0, W['T'][1], fh) + g('thumb'), 0)
        spread = g('spread'); bil = g('billow'); flut = g('flutter'); ph = A(p['flutter_phase'])
        ya = []
        for i in range(4):
            y0, b0 = r(f'Finger_{i + 1}A')[1], r(f'Finger_{i + 1}B')[1]
            y = lp(y0, W['f'][i], fg) + spread * (1.5 - i) * -0.0 - spread * i / 3 * 10 + g('fingers')
            yb = lp(b0, W['b'][i], fg)
            put(f'Finger_{i + 1}A', 0, y, (g('flap4') + 0.50 * g('flap3')) * (1.0, 0.74, 0.45, 0.12)[i])   # the bend fans out over the fingers, finger 4 stays with the arm
            put(f'Finger_{i + 1}B', 0, yb + g('tip_yaw'), g('flap5') * (1.0, 0.82, 0.62, 0.40)[i])
            ya.append((y, y0))
        put('Finger_1C', 0, r('Finger_1C')[1], g('flap5') * 0.7)
        sc = lambda n, v: self.scl.__setitem__((slice(None), self.idx[base + n], 2), v)
        for i in range(3):
            now = np.clip(ya[i][0] - ya[i + 1][0], 2.0, 60); rest = ya[i][1] - ya[i + 1][1]
            q = np.tan(now * D2R / 2) / math.tan(rest * D2R / 2)
            sc(f'Membrane_{i + 1}A', np.sin(now * D2R) / math.sin(rest * D2R)); kq = 1 + 0.45 * es(0.05, 0.9); sc(f'Membrane_{i + 1}F', q * kq); sc(f'Membrane_{i + 1}R', q * kq)
            wob = flut * np.sin(ph - i * 1.3 - (0.6 if s == 'Left' else 0))
            put(f'Membrane_{i + 1}F', -bil - wob, 0, 0); put(f'Membrane_{i + 1}R', bil + wob, 0, 0); put(f'Membrane_{i + 1}A', -0.35 * bil, 0, 0)
        # the sheet behind the forearm collapses, swings under the arm and hangs down when folded
        turn = es(0.30, 0.86)
        i0 = r('Membrane_Arm_Edge')[1]; i1 = r('Membrane_Body_Edge')[1]
        wob = flut * np.sin(ph - 4.2 - (0.6 if s == 'Left' else 0))
        put('Membrane_Arm', -0.8 * bil - 0.6 * wob + 158 * turn + 0.11 * g('flap3') * (1 - turn), 0, 0); put('Membrane_Arm_Edge', -0.6 * bil - 1.6 * wob + 10 * turn, i0, 0)
        sc('Membrane_Arm', 1 - 0.80 * np.sin(np.pi * np.clip(f1 / 0.98, 0, 1)) ** 2 - 0.42 * es(0.6, 1.0)); sc('Membrane_Arm_Edge', 1 - 0.45 * es(0.1, 0.9))
        # when the wrist closes, finger 4 swings inwards: the trailing arm sheet narrows with it instead of poking out behind
        hand = lp(H0[1], W['H'][1], fh) + g('wrist'); wc = np.clip((H0[1] - hand) / 34.0, 0, 1.15) * (1 - es(0.5, 0.9))
        self.scl[:, self.idx[base + 'Membrane_Arm_Edge'], 0] = 1 - 0.18 * wc * wc * (3 - 2 * np.clip(wc, 0, 1))
        wob = flut * np.sin(ph - 5.4 - (0.6 if s == 'Left' else 0))
        put('Membrane_Body', -0.6 * bil - 0.5 * wob, 0, 0); put('Membrane_Body_Edge', -0.6 * bil - 1.6 * wob, i1, 0)
        sc('Membrane_Body', 1 - 0.52 * es(0.05, 0.9)); sc('Membrane_Body_Edge', 1 - 0.55 * es(0.05, 0.9))
        for b in self.m.bones:
            if b.name.startswith(base): self.world(b.name)
        self.wing_floor(s, base, sx)
        self.arm_skin(base, sx, es(0.06, 0.34))
        i, j = self.idx[base + 'Membrane_Elbow'], self.idx[base + 'Forearm']     # the gusset stays in the forearm's plane, hinged on the elbow line
        self.rot[:, i, 2] = self.rot[:, j, 2]; self.scl[:, i, 0] = 1 - 0.98 * es(0.42, 0.80); self.scl[:, i, 2] = 1 - 0.7 * es(0.5, 0.9); self.world(base + 'Membrane_Elbow')

    def arm_skin(self, base, sx, w):
        """Half-folded wing: aim the two sheets behind the forearm at finger 4 (knuckle, then tip), so the skin
        follows the bone instead of swinging through the back. w = 0 on the open wing, 1 once folding is under way."""
        if w.max() <= 0: return
        X, R = self.X, self.R; ix = lambda n: self.idx[base + n]; F, B4, A, E = ix('Forearm'), ix('Finger_4B'), ix('Membrane_Arm'), ix('Membrane_Arm_Edge')
        # finger 4 always passes the forearm on its outer side, so the sheet turns 0 -> +90 -> +158 and never the other way round
        side = lambda y, z: (lambda a: np.where(a < -90, a + 360, a))(-np.degrees(np.arctan2(y, z)))
        R0 = self.W0[:, :3, :3]; r0 = R0[F].T @ (self.P0[B4] - self.P0[F]); mix = lambda i, ax, v: self.rot[:, i, ax] * (1 - w) + v * w
        q = mv(T_(R[F]), X[B4] - X[F]); y, z = q[:, 1] - r0[1], q[:, 2]
        self.rot[:, A, 0] = mix(A, 0, side(y, z)); k = np.maximum(np.hypot(y, z) / r0[2], 0.05)
        self.scl[:, A, 2] = self.scl[:, A, 2] * (1 - w) + k * w; self.world(base + 'Membrane_Arm'); k = self.scl[:, A, 2]
        P = X[A] + mv(R[A], self.off[E] * np.stack([np.ones_like(k), np.ones_like(k), k], -1)); T = X[B4] + R[B4][:, :, 0] * 111.0 * sx
        t = mv(T_(R[A]), T - P); t[:, 2] /= k; Ry = Eul(0, self.rest[E, 1], 0); t = mv(np.swapaxes(np.broadcast_to(Ry, (self.T, 3, 3)), 1, 2), t)
        T0 = self.P0[B4] + R0[B4][:, 0] * 111.0 * sx; t0 = Ry.T @ (R0[A].T @ (T0 - self.P0[E]))
        self.rot[:, E, 0] = mix(E, 0, np.clip(-np.degrees(np.arctan2(t[:, 1] - t0[1], np.maximum(t[:, 2], 1.0))), -75, 75))
        self.scl[:, E, 2] = self.scl[:, E, 2] * (1 - w) + np.clip(np.hypot(t[:, 1] - t0[1], t[:, 2]) / t0[2], 0.35, 1.6) * w; self.world(base + 'Membrane_Arm_Edge')

    def wing_floor(self, s, base, sx):
        """Lift the arm chain just enough to keep every finger tip above the ground."""
        fl = self.floor
        if fl.max() <= 0: return
        chain = ['Upper', 'Forearm', 'Hand', 'Finger_1A', 'Finger_1B', 'Finger_1C', 'Finger_2A', 'Finger_2B', 'Finger_3A', 'Finger_3B', 'Finger_4A', 'Finger_4B']
        ends = {'Finger_1C': 64, **{f'Finger_{i + 1}B': shape.FINGERS[i][3] + 28 for i in range(1, 4)}}
        U, F, H = (self.idx[base + n] for n in ('Upper', 'Forearm', 'Hand')); tot = np.zeros(self.T)
        for _ in range(7):
            S0 = self.X[U]; need = np.zeros(self.T)
            for n, L in ends.items():
                q = self.idx[base + n]; tip = self.X[q] + self.R[q][:, :, 0] * L * sx
                r = np.maximum(np.hypot(tip[:, 0] - S0[:, 0], tip[:, 1] - S0[:, 1]), 60)
                d = np.logaddexp(0, (14 - tip[:, 1]) / 5) * 5
                need = np.maximum(need, np.degrees(np.arctan2(d, r)))
            add = np.clip(need * fl * 0.85, 0, 75 - tot); tot += add
            if add.max() < 0.05: break
            for i, w in ((U, 0.70), (F, 0.26), (H, 0.10)): self.rot[:, i, 2] += add * w * sx
            for n in chain: self.world(base + n)
        for b in self.m.bones:
            if b.name.startswith(base): self.world(b.name)

    # ------------------------------------------------------------------ necks
    def accel(self, X):
        """World acceleration of a chain root, lightly smoothed (units / s^2)."""
        if self.loop:
            Y = np.concatenate([X[-9:-1], X, X[1:9]]); v = np.gradient(Y, self.dt, axis=0); a = np.gradient(v, self.dt, axis=0)
            k = np.hanning(9); k /= k.sum(); a = np.stack([np.convolve(a[:, i], k, 'same') for i in range(3)], -1)[8:-8]
        else:
            Y = np.concatenate([np.repeat(X[:1], 8, 0), X, np.repeat(X[-1:], 8, 0)]); v = np.gradient(Y, self.dt, axis=0); a = np.gradient(v, self.dt, axis=0)
            k = np.hanning(9); k /= k.sum(); a = np.stack([np.convolve(a[:, i], k, 'same') for i in range(3)], -1)[8:-8]
        return np.clip(a, -2600, 2600)

    def chain(self, tp, ty, X, sgn, om0, om1, zeta, gain):
        n = tp.shape[1]; s = np.linspace(0, 1, n)
        om = om0 + (om1 - om0) * s
        a = self.accel(X); w = gain * (0.35 + 0.65 * s)
        cyc = 4 if self.loop else 1
        P = springs(tp, (-sgn * a[:, 1:2]) * w, self.dt, om, zeta, cyc)
        Y = springs(ty, (sgn * a[:, 0:1]) * w, self.dt, om, zeta, cyc)
        if not self.loop:                                                 # land exactly on the authored end pose
            m = max(2, int(0.35 / self.dt)); q = np.linspace(0, 1, m); q = (q * q * (3 - 2 * q))[:, None]
            if len(P) > m: P[-m:] = P[-m:] * (1 - q) + tp[-m:] * q; Y[-m:] = Y[-m:] * (1 - q) + ty[-m:] * q
        return P, Y

    def neck(self, n):
        p, A, c = self.p, self.A, n[0]
        N = shape.NECK_N; s = np.linspace(0, 1, N)[None, :]
        g = lambda k: A(p[f'{k}_{c}']) + A(p[k])
        G = lambda k: tuple(g(f'{k}{i}') for i in range(4))
        tp = self.neck_p[n][None, :] + cp(G('np'), N)
        yk = 1 - g('nclose')
        ty = self.neck_y[n][None, :] * yk[:, None] + cp(G('ny'), N)
        amp, ph = g('nwave')[:, None], g('nphase')[:, None]
        tp = tp + amp * np.sin(ph - 5.2 * s) * (0.35 + 0.65 * s)
        ty = ty + g('nsway')[:, None] * np.sin(g('nswayph')[:, None] - 4.2 * s) * (0.25 + 0.75 * s)
        h = shape.NECK_REST[n]['head']
        hp = h[0] + g('head_pitch') + tp[:, -1] * 0 ; hy = h[1] + g('head_yaw'); hr = h[2] + g('head_roll')
        # the head joins the spring chain as its last link
        tp = np.concatenate([tp, (hp + tp[:, -1] * 0.0 + (self.neck_p[n][-1] * 0))[:, None]], 1); ty = np.concatenate([ty, hy[:, None]], 1)
        i0 = self.idx[f'{n}_Neck_01']; X0 = self.X[self.idx['Chest']] + mv(self.R[self.idx['Chest']], self.off[i0])
        stiff = 1 + g('stiff')
        P, Y = self.chain(tp, ty, X0, 1.0, 15.0, 9.5, 0.62, 0.55)
        w = np.clip(g('stiff'), 0, 1)[:, None]
        P, Y = P * (1 - w) + tp * w, Y * (1 - w) + ty * w
        B = Eul(A(p['body_pitch']) * p.get('neck_follow', 0.35), A(p['body_yaw']) * 0.8, A(p['body_roll']) * p.get('neck_roll', 0.35))
        L = shape.NECK_L; hh = {'Center': 37.0, 'Right': 35.0, 'Left': 20.0}[n]; lim = 25.0

        def rest_on_floor(P, k, pos):
            """Necks lie down on the ground instead of sinking into it."""
            t = k / (N - 1); q = (B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k], 0, 0))[:, :, 2] * -L
            rad = 31 - 8 * t; rad = rad if k < N - 3 else rad + max(0, hh - 21) * (k - (N - 4)) / 3
            low = np.logaddexp(0, (rad + 15 * np.clip(-q[:, 1] / L, 0, 1) - (pos[:, 1] + q[:, 1])) / 3.0) * 3.0 * self.floor
            P[:, k] = P[:, k] + np.degrees(np.clip(low / L, 0, 1.6))
            return pos - (B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k], 0, 0))[:, :, 2] * L
        for k in range(1, N + 1): Y[:, k] = np.clip(Y[:, k], Y[:, k - 1] - lim * (1.9 if k == N else 1), Y[:, k - 1] + lim * (1.9 if k == N else 1))
        for _ in range(3):
            pos = X0.copy()
            if self.floor.max() > 0:
                for k in range(N): pos = rest_on_floor(P, k, pos)
            for k in range(N - 2, -1, -1): P[:, k] = np.maximum(P[:, k], P[:, k + 1] - lim)          # start the bend earlier ...
            for k in range(1, N): P[:, k] = np.clip(P[:, k], P[:, k - 1] - lim, P[:, k - 1] + lim)   # ... and spread it over several joints
        P[:, N] = np.clip(P[:, N], P[:, N - 1] - 52, P[:, N - 1] + 52)
        for k in range(N):
            t = k / (N - 1)
            self.from_world(f'{n}_Neck_{k + 1:02d}', B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k], 0, 0) @ Eul(0, 0, hr * t ** 2 * 0.7))
        self.from_world(f'{n}_Head', B @ Eul(0, Y[:, N], 0) @ Eul(P[:, N], 0, 0) @ Eul(0, 0, hr))
        sh = g('shake')
        if np.abs(sh).max() > 0:                                          # roar tremor, whole cycles per clip so loops stay closed
            L = self.time[-1]; f1, f2 = max(1, round(6.4 * L)) / L, max(1, round(8.3 * L)) / L
            o = {'C': 0.0, 'L': 1.7, 'R': 3.1}[c]; tt = self.time * 2 * math.pi
            self.from_world(f'{n}_Head', B @ Eul(0, Y[:, N] + 0.55 * sh * np.sin(tt * f2 + o), 0) @ Eul(P[:, N] + sh * np.sin(tt * f1 + o), 0, 0) @ Eul(0, 0, hr + 0.8 * sh * np.sin(tt * f1 * 1.0 + 1.1 + o)))
            jt = 1.5 * sh * np.sin(tt * f2 + 0.8 + o)
        else: jt = 0
        jaw = np.clip(g('jaw') + jt, 0, 62)
        if self.floor.max() > 0:
            hi, ji = self.idx[f'{n}_Head'], self.idx[f'{n}_Jaw']; joff = self.off[ji]
            HP, JP = PROBE[n]
            for _ in range(6):
                Rh = self.R[hi]; Xh = self.X[hi]; Rj = Rh @ Eul(-jaw, 0, 0); Xj = Xh + mv(Rh, np.broadcast_to(joff, (self.T, 3)))
                need = np.zeros(self.T); jneed = np.zeros(self.T)
                for q in HP:
                    w = Xh + mv(Rh, np.broadcast_to(np.array(q, float), (self.T, 3))); need = np.maximum(need, np.degrees(np.clip((1.5 - w[:, 1]) / 95, 0, 0.5)))
                for q in JP:
                    w = Xj + mv(Rj, np.broadcast_to(np.array(q, float), (self.T, 3))); jneed = np.maximum(jneed, np.degrees(np.clip((1.5 - w[:, 1]) / 85, 0, 0.5)))
                need, jneed = need * self.floor, jneed * self.floor
                if max(need.max(), jneed.max()) < 0.1: break
                cut = np.minimum(jaw, jneed * 0.7); jaw = jaw - cut
                P[:, N] += np.maximum(need, jneed - cut)
                self.from_world(f'{n}_Head', B @ Eul(0, Y[:, N], 0) @ Eul(P[:, N], 0, 0) @ Eul(0, 0, hr))
        self.addrot(f'{n}_Jaw', (-jaw, g('jaw_yaw'), 0))
        ba = g('bulge')
        if ba.max() > 0:                                                  # a surge of energy climbing the neck; each bone undoes its parent's scale
            u = g('bulge_at')[:, None]; k = np.arange(1, N + 1)[None, :]
            sc = 1 + ba[:, None] * np.exp(-((k - u) / 1.9) ** 2)
            prev = np.concatenate([np.ones((self.T, 1)), sc[:, :-1]], 1)
            for j in range(N): self.scl[:, self.idx[f'{n}_Neck_{j + 1:02d}']] = (sc[:, j] / prev[:, j])[:, None]
            self.scl[:, self.idx[f'{n}_Head']] = (1 / sc[:, -1])[:, None]
        if n == 'Left':
            e = g('ears')
            self.addrot('Left_Head_Ear_Right', (0, 24 * e, 16 * e)); self.addrot('Left_Head_Ear_Left', (0, -24 * e, -16 * e))

    def hip_sails(self):
        """Follow the wings with a small delay: open when they open, trail behind the beat."""
        p, A = self.p, self.A
        d = max(1, int(round(0.14 / self.dt)))
        lag = (lambda v: np.roll(v[:-1], d)[np.r_[0:self.T - 1, 0]]) if self.loop else (lambda v: np.concatenate([np.full(d, v[0]), v[:-d]]))
        for s, sx in SX.items():
            k = s[0]; op = lag(1 - np.clip(A(p['fold']) + A(p[f'fold_{k}']), 0, 1)); op = op * op * (3 - 2 * op)
            fl = lag(A(p['flap']) + A(p[f'flap_{k}']))
            for i, (yaw, L) in enumerate(shape.HIP_SAIL):
                w = self.rest[self.idx[f'Right_Hip_Sail_{i + 1}']]
                y = (-79 - 4 * i) + (yaw - (-79 - 4 * i)) * op
                roll = (-9 - 3 * i) * (1 - op) + (w[2] + 0.20 * fl + 11) * op
                j = self.idx[f'{s}_Hip_Sail_{i + 1}']
                self.rot[:, j, 0] = 16 * (1 - op); self.rot[:, j, 1] = y * sx; self.rot[:, j, 2] = roll * sx

    # ------------------------------------------------------------------ tails
    def tails(self):
        p, A = self.p, self.A
        hi = self.idx['Hips']
        B = Eul(A(p['body_pitch']) * p.get('tail_follow', 0.35), A(p['body_yaw']) * 0.8 + A(p['hips_yaw']) * 0.7, A(p['body_roll']) * 0.4)
        g = lambda k: A(p[k])
        r = np.linspace(0, 1, 3)[None, :]
        tp = self.root_p[None, :] + g('tr_pitch')[:, None] * (0.6 + 0.4 * r); ty = np.zeros_like(tp) + g('tr_yaw')[:, None] * (0.4 + 0.6 * r)
        X0 = self.X[hi] + mv(self.R[hi], self.off[self.idx['Tail_Root_01']])
        P, Y = self.chain(tp, ty, X0, -1.0, 16.0, 14.0, 0.7, 0.25)
        for k in range(3): self.from_world(f'Tail_Root_{k + 1:02d}', B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k], 0, 0))
        rootP, rootY = P[:, -1:], Y[:, -1:]
        N = shape.TAIL_N; s = np.linspace(0, 1, N)[None, :]
        for sd, sx in SX.items():
            c = sd[0]
            q = lambda k: A(p[f'{k}_{c}']) + A(p[k])
            tp = self.tail_p[None, :] + cp(tuple(q(f'tp{i}') for i in range(4)), N) + (rootP - self.root_p[-1]) * (1 - 0.6 * s)
            ty = self.tail_y[None, :] * sx * (1 - q('tclose'))[:, None] + cp(tuple(A(p[f'ty{i}']) + sx * A(p[f'tx{i}']) + A(p[f'ty{i}_{c}']) for i in range(4)), N) + rootY * (1 - 0.3 * s)
            tp = tp + q('twave')[:, None] * np.sin(q('tphase')[:, None] - 4.6 * s) * (0.2 + 0.8 * s)
            ty = ty + q('tsway')[:, None] * np.sin(q('tswayph')[:, None] - 4.0 * s) * (0.15 + 0.85 * s)
            X = self.X[self.idx['Tail_Root_03']] + mv(self.R[self.idx['Tail_Root_03']], self.off[self.idx[f'{sd}_Tail_01']])
            P, Y = self.chain(tp, ty, X, -1.0, 13.0, 7.0, 0.55, 0.42)
            w = np.clip(q('tstiff'), 0, 1)[:, None]; P, Y = P * (1 - w) + tp * w, Y * (1 - w) + ty * w
            pos = X.copy()
            for k in range(N):
                Rw = B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k], 0, 0)
                if self.floor.max() > 0:                                  # bend up smoothly instead of digging in
                    L = shape.TAIL_L; rad = shape.tail_dims(min(k + 1, N - 1))[1] / 2 + 4 + (4.5 * max(0, k - 10) if sd == 'Right' else 0)
                    d = Rw[:, :, 2]; y1 = pos[:, 1] + d[:, 1] * L
                    pen = np.logaddexp(0, (rad - y1) / 3.0) * 3.0 * self.floor
                    up = np.clip(pen / L, 0, 1.2)
                    Rw = B @ Eul(0, Y[:, k], 0) @ Eul(P[:, k] - np.degrees(up), 0, 0)
                self.from_world(f'{sd}_Tail_{k + 1:02d}', Rw)
                pos = pos + Rw[:, :, 2] * shape.TAIL_L
            self.addrot(f'{sd}_Tail_Tip', (q('tip_pitch'), q('tip_yaw') * (sx if sd == 'Left' else 1), q('tip_roll')))


def fk_batch(model, rot, pos, scl):
    """Full FK for checks: world (T,n,4,4) including scale."""
    T, n = rot.shape[:2]
    W = np.zeros((T, n, 4, 4)); W[..., 3, 3] = 1
    for b in model.bones:
        i = b.index
        R = Eul(rot[:, i, 0], rot[:, i, 1], rot[:, i, 2]) * scl[:, i, None, :]
        M = np.zeros((T, 4, 4)); M[:, 3, 3] = 1; M[:, :3, :3] = R
        M[:, :3, 3] = b.pivot - mv(R, np.broadcast_to(b.pivot, (T, 3))) + pos[:, i]
        W[:, i] = M if b.parent is None else W[:, b.parent.index] @ M
    return W
