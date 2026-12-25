"""Procedural texture painter.

Every texel knows its 3D position on the resting creature, so scales, cloud marbling and storm
veins run across neighbouring cubes instead of restarting on each face. Values are painted as a
scalar and pushed through hue-shifted colour ramps (violet shadows, icy highlights).
"""
import io
import math
import multiprocessing as mp
import numpy as np
from PIL import Image
from .core import NORMALS, euler
from .noise import fbm, scales, poly_sd, seg_dist, bolt, ao_rays
from .atlas import _place, resolve
from .shape import NECK_L, TAIL_L

RAMPS = {
    'scale': ['#0b0d1b', '#141931', '#1e274b', '#2b3763', '#3b4d7d', '#526a99', '#6f8bb6', '#98b3d4'],
    'cloud': ['#171a2b', '#282e46', '#3e4766', '#586487', '#7684a7', '#98a5c3', '#bac5da', '#d9e1ed'],
    'plate': ['#0f1222', '#1c2239', '#2d3757', '#415076', '#596b93', '#768ab0', '#9aadcb', '#c5d3e5', '#eaf2f9'],
    'belly': ['#25273a', '#3b3f56', '#565c76', '#747b95', '#949bb2', '#b3bacb', '#d0d6e1', '#e9edf2'],
    'neck': ['#090a15', '#0f1224', '#171b35', '#202747', '#2c355a', '#3b4770'],
    'horn': ['#0b0b12', '#161721', '#242632', '#373a48', '#4f5260', '#6f717a', '#96958f', '#c5c0ae', '#e6e1cd'],
    'spire': ['#090b15', '#111728', '#1b2540', '#28375c', '#3a5180', '#5479a8', '#82accf', '#bfe0f0', '#f2fdff'],
    'claw': ['#07070b', '#101118', '#1b1d27', '#2b2e3b', '#424756', '#666d7d', '#98a1ae', '#ccd4db'],
    'tooth': ['#4d3d36', '#7c6a56', '#a8967a', '#cfc1a0', '#e9dfc4', '#faf5e3'],
    'mouth': ['#10040d', '#210919', '#380f2b', '#561b41', '#782c59', '#9c4574'],
    'tongue': ['#280a26', '#451540', '#66255a', '#8a3b74', '#b05b90'],
    'crystal': ['#0b4a78', '#1379ab', '#26a9d4', '#5bd8f2', '#a9f6ff', '#f4ffff'],
    'geode': ['#0a0816', '#16112c', '#261c49', '#3d2e6b', '#5d4a94', '#8a78c4'],
    'membrane': ['#0f0a22', '#1a1138', '#281951', '#3a246c', '#4f3287', '#66469f', '#7f60b8', '#9f86cf'],
    'membrane2': ['#0b1230', '#122049', '#1b3466', '#264d85', '#336ba1', '#468dba', '#69b2cf', '#9ed8e4'],
    'fin': ['#120c28', '#1f1542', '#312260', '#483482', '#6048a3', '#6a74c2', '#6fa8d6', '#93dbe6'],
    'bone': ['#0b0d19', '#151a2d', '#212a45', '#313e60', '#46577d', '#61769d', '#879cbd'],
    'mane': ['#10131f', '#1d2333', '#303a50', '#485570', '#667592', '#8b9ab4', '#b5c2d5', '#dbe5ef', '#f6fbfd'],
    'crest': ['#0c1122', '#17203a', '#243356', '#344b74', '#4b6a92', '#6b8fb0', '#96b8cd'],
}
GLOW = {'cyan': ((0.10, 0.62, 0.98), (0.45, 0.93, 1.0), (0.93, 1.0, 1.0)),
        'violet': ((0.42, 0.16, 0.95), (0.78, 0.45, 1.0), (1.0, 0.92, 1.0)),
        'aqua': ((0.04, 0.72, 0.62), (0.35, 1.0, 0.80), (0.92, 1.0, 0.97))}
EYES = {'C': 'cyan', 'R': 'violet', 'L': 'aqua'}
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - 0.47


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


RGB = {k: np.array([hexrgb(c) for c in v]) for k, v in RAMPS.items()}


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t)
    return a + (b - a) * (t[..., None] if t.ndim == np.ndim(a) - 1 else t)


class Ctx:
    pass


class Painter:
    def __init__(self, model, islands, scale, size=1024):
        self.m, self.isl, self.scale, self.size = model, islands, scale, size
        self.W = model.fk()
        self.base = np.zeros((size, size, 4))
        self.eN, self.eC, self.eW = (np.zeros((size, size, 4)) for _ in range(3))
        self.wing_setup()

    # ------------------------------------------------------------------ ambient occlusion
    def bake_ao(self, rays=40, radius=62):
        m = self.m
        solid = [b for b in m.boxes if b.size.min() > 0.01]
        ids = {id(b): i for i, b in enumerate(solid)}
        inv, half, cen, rad = [], [], [], []
        for b in solid:
            M = self.W[b.bone.index] @ _place(b)
            c = (b.frm + b.to) / 2
            C = np.eye(4); C[:3, 3] = c
            G = M @ C
            inv.append(np.linalg.inv(G)[:3]); half.append(b.size / 2); cen.append(G[:3, 3]); rad.append(np.linalg.norm(b.size) / 2)
        P, N, own, slot = [], [], [], []
        for k, i in enumerate(self.isl):
            gw, gh = max(2, min(10, i.w // 5 + 2)), max(2, min(10, i.h // 5 + 2))
            u, v = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
            users = i.users[:2] if len(i.users) <= 2 else i.users[::max(1, len(i.users) // 3)][:3]
            for b, f, flip in users:
                uu = 1 - u if flip else u
                M = self.W[b.bone.index] @ _place(b)
                q = b.face_point(f, uu.ravel(), v.ravel()) @ M[:3, :3].T + M[:3, 3]
                n = M[:3, :3] @ np.asarray(NORMALS[f], float); n /= np.linalg.norm(n)
                P.append(q); N.append(np.tile(n, (len(q), 1))); own.append(np.full(len(q), ids.get(id(b), -1)))
                slot.append((k, gh, gw))
        rng = np.random.default_rng(3)
        g = (np.arange(rays) + 0.5) / rays
        ph = np.pi * (1 + 5 ** 0.5) * np.arange(rays)
        r = np.sqrt(g); dirs = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1 - g)], 1)
        ao = ao_rays(np.concatenate(P), np.concatenate(N), np.array(inv), np.array(half), np.array(cen), np.array(rad),
                     np.concatenate(own).astype(np.int64), 0, dirs, float(radius))
        res = {}; at = 0
        for (k, gh, gw) in slot:
            n = gh * gw
            res.setdefault(k, []).append(ao[at:at + n].reshape(gh, gw)); at += n
        self.ao = {k: np.mean(v, 0) for k, v in res.items()}

    def ao_map(self, k, w, h):
        a = self.ao[k]; gh, gw = a.shape
        x = np.clip((np.arange(w) + 0.5) / w * gw - 0.5, 0, gw - 1); y = np.clip((np.arange(h) + 0.5) / h * gh - 0.5, 0, gh - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, gw - 1), np.minimum(y0 + 1, gh - 1)
        fx, fy = x - x0, (y - y0)[:, None]
        return (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy

    # ------------------------------------------------------------------ helpers
    def ramp(self, name, v, c, steps=3.0, dith=0.55):
        R = RGB[name]; n = len(R) - 1
        q = np.clip(v, 0, 1) * n * steps
        q = np.floor(q + 0.5 + BAYER[np.ix_(c.yy % 4, c.xx % 4)] * dith) / steps
        q = np.clip(q, 0, n)
        i = np.minimum(np.floor(q).astype(int), n - 1)
        return mix(R[i], R[i + 1], q - i)

    def flow(self, b):
        n = b.bone.name
        if 'Wing' in n and 'Root' not in n: return np.array((1., 0, 0))
        if any(k in n for k in ('Thigh', 'Shin', 'Ankle')): return np.array((0, -1., 0))
        if 'Foot' in n or 'Toe' in n: return np.array((0, 0, -1.))
        return np.array((0, 0, 1.))

    def ctx(self, k, i):
        c = Ctx(); b, f = i.box, i.face
        c.k, c.i, c.b, c.f, c.meta, c.w, c.h = k, i, b, f, b.meta, i.w, i.h
        c.xx, c.yy = np.arange(i.w), np.arange(i.h)
        u, v = np.meshgrid((c.xx + 0.5) / i.w, (c.yy + 0.5) / i.h)
        c.u, c.v = u, v
        c.W, c.H = b.face_dims(f)
        M = b.matrix()
        p = b.face_point(f, u.ravel(), v.ravel())
        c.pb = p.reshape(i.h, i.w, 3)
        c.P = (p @ M[:3, :3].T + M[:3, 3]).reshape(i.h, i.w, 3)
        w = self.W[b.bone.index]
        q = (c.P.reshape(-1, 3) + b.bone.pivot) @ w[:3, :3].T + w[:3, 3]
        c.Pw = q.reshape(i.h, i.w, 3)
        o, du, dv = (M[:3, :3] @ b.face_point(f, np.array(a), np.array(e)) for a, e in ((0., 0.), (1., 0.), (0., 1.)))
        du, dv = du - o, dv - o
        c.du, c.dv = du / max(np.linalg.norm(du), 1e-9), dv / max(np.linalg.norm(dv), 1e-9)
        c.n = w[:3, :3] @ M[:3, :3] @ np.asarray(NORMALS[f], float)
        F = self.flow(b); a, e = F @ c.du, F @ c.dv
        c.cap = math.hypot(a, e) < 0.45
        if c.cap: a, e = 0.0, 1.0
        l = math.hypot(a, e); c.fu, c.fv = a / l, e / l
        fl, ac = c.fu * c.du + c.fv * c.dv, -c.fv * c.du + c.fu * c.dv
        c.A, c.B = c.P @ fl, c.P @ ac
        c.eL, c.eR, c.eT, c.eB = u * c.W, (1 - u) * c.W, v * c.H, (1 - v) * c.H
        c.edge = np.minimum(np.minimum(c.eL, c.eR), np.minimum(c.eT, c.eB))
        c.ao = self.ao_map(k, i.w, i.h)
        c.rng = np.random.default_rng(abs(hash((b.bone.name.replace('Left', 'Right'), b.name, f))) % 2 ** 32 if False else (k * 7919 + 13))
        c.px = 1.0 / (self.scale * b.dens * i.k)          # units per pixel
        c.alpha = np.ones((i.h, i.w))
        c.eN = np.zeros((i.h, i.w, 4)); c.eC = np.zeros((i.h, i.w, 4)); c.eW = np.zeros((i.h, i.w, 4))
        return c

    def noise(self, P, scale, seed, oct=4):
        return fbm(P.reshape(-1, 3), scale, seed, oct).reshape(P.shape[:-1])

    def glow(self, inten, colour='cyan'):
        """Intensity 0..1 -> RGBA emissive (deep halo, coloured body, white-hot core)."""
        a, b, w = (np.array(x) for x in GLOW[colour])
        t = np.clip(inten, 0, 1)
        col = mix(np.broadcast_to(a, t.shape + (3,)), np.broadcast_to(b, t.shape + (3,)), smooth(0.15, 0.6, t))
        col = mix(col, np.broadcast_to(w, t.shape + (3,)), smooth(0.7, 1.0, t))
        return np.concatenate([col, np.clip(t * 1.25, 0, 1)[..., None]], -1)

    def put(self, dst, src):
        """Alpha-over for emissive layers."""
        a = src[..., 3:4]; ab = dst[..., 3:4]
        o = a + ab * (1 - a)
        rgb = np.where(o > 1e-6, (src[..., :3] * a + dst[..., :3] * ab * (1 - a)) / np.maximum(o, 1e-6), 0)
        dst[...] = np.concatenate([rgb, o], -1)

    def vein(self, P, scale, seed, width, stretch=(1, 1, 1), oct=4):
        """Constant-width iso-lines of a warped noise field: reads as branching storm veins."""
        Q = P * np.array(stretch)
        eps = scale * 0.02
        flat = Q.reshape(-1, 3)
        w = np.stack([fbm(flat, scale * 0.5, seed + 40 + a, 2) for a in range(3)], -1) - 0.5
        def f(q): return fbm(q + w * scale * 0.55, scale, seed, oct, 0.55)
        n0 = f(flat)
        g2 = np.zeros(len(flat))
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            g2 += ((f(flat + d) - n0) / (eps / stretch[a])) ** 2
        d = np.abs(n0 - 0.5) / np.maximum(np.sqrt(g2), 1e-4)
        return (d / width).reshape(P.shape[:-1])

    def line(self, d):
        """distance/width -> intensity with a hot core and soft halo"""
        return np.clip(np.exp(-(d * 0.9) ** 2) + 0.42 * np.exp(-(d * 0.36) ** 2), 0, 1)

    # ------------------------------------------------------------------ materials
    def m_scale(self, c, fine=1.0, ramp='scale', lift=0.0):
        P, Pw = c.P, c.Pw
        rs, cs = 6.6 * fine, 8.6 * fine
        wob = (self.noise(P, 26, 5, 2) - 0.5) * 5
        sh, rim, rid = scales((c.A + wob).ravel(), c.B.ravel(), rs, cs, 11)
        sh, rim, rid = (x.reshape(c.A.shape) for x in (sh, rim, rid))
        big = self.noise(Pw * (1, 1, 0.6), 58, 21, 3)
        v = 0.17 + 0.54 * sh + 0.20 * rim + (rid - 0.5) * 0.17 + (big - 0.5) * 0.36 + lift
        v += 0.10 * (rid > 0.93)
        v += 0.12 * (c.n[1] * 0.5 + 0.5 - 0.45)
        v -= (1 - c.ao) * 0.32
        v -= 0.16 * np.exp(-c.edge / 1.6)
        col = self.ramp(ramp, v, c)
        # thundercloud marbling: ash-grey swirls flowing along the body
        Q = Pw * (1, 1.25, 0.55)
        warp = np.stack([self.noise(Q, 46, 60 + a, 3) for a in range(3)], -1) - 0.5
        cl = self.noise(Q + warp * 70, 52, 77, 4)
        t = smooth(0.47, 0.585, cl)
        edge = np.exp(-((cl - 0.468) / 0.020) ** 2)
        col = mix(col, self.ramp('cloud', v * 0.86 + 0.06 + 0.10 * smooth(0.55, 0.72, cl), c), t * 0.85)
        col = mix(col, RGB['scale'][1], edge * 0.45)
        c.col = col; c.cloud = t; c.v = v
        return c

    def m_plate(self, c, ramp='plate', lift=0.0, fine=1.0):
        P = c.P
        n1, n2 = self.noise(P, 16, 31, 4), self.noise(P, 4.2, 32, 2)
        L = c.A if not c.cap else c.B
        rings = 0.5 + 0.5 * np.sin((L + (n1 - 0.5) * 9) / (2.1 * fine))
        along = (c.u - 0.5) * c.W * c.fu + (c.v - 0.5) * c.H * c.fv
        half = abs(c.fu) * c.W / 2 + abs(c.fv) * c.H / 2
        rear = np.clip(along / max(half, 1e-6) * 0.5 + 0.5, 0, 1)            # 0 front .. 1 free edge
        v = 0.34 + 0.16 * rear + (n1 - 0.5) * 0.34 + (n2 - 0.5) * 0.12 - 0.055 * (rings > 0.72) + lift
        v += 0.17 * (c.n[1] * 0.5 + 0.5 - 0.4)
        across = (c.u - 0.5) * c.W * -c.fv + (c.v - 0.5) * c.H * c.fu
        hw = abs(c.fv) * c.W / 2 + abs(c.fu) * c.H / 2
        if hw > 7 and half > 6:                                             # central keel
            v += 0.13 * np.exp(-(across / 1.5) ** 2) - 0.08 * np.exp(-((np.abs(across) - 3.2) / 1.3) ** 2)
        # bevel: light upper-left, dark lower-right, chipped and worn rim
        w = 1.45 * max(c.px, 0.8)
        chip = self.noise(P, 5.0, 33, 2)
        rimw = w * (1 + 1.4 * smooth(0.60, 0.75, chip))
        lt = np.minimum(c.eT, c.eL); dk = np.minimum(c.eB, c.eR)
        v += 0.30 * (lt < rimw) * (chip > 0.30); v -= 0.20 * ((dk < w) & (lt >= rimw))
        v += 0.20 * ((dk >= w) & (dk < 2 * w) & (lt >= rimw)) * (chip > 0.45)
        # scratches
        rng = c.rng; ns = int(c.W * c.H / 420)
        if ns:
            x, y = rng.uniform(0, c.W, ns), rng.uniform(0, c.H, ns); a = rng.uniform(-0.6, 0.6, ns) + math.atan2(c.fv, c.fu); l = rng.uniform(4, 15, ns)
            S = np.stack([x, y, x + np.cos(a) * l, y + np.sin(a) * l, np.full(ns, 0.55 * max(c.px, 0.8))], 1)
            d = seg_dist((c.u * c.W).ravel(), (c.v * c.H).ravel(), S).reshape(c.u.shape)
            v += 0.20 * (d < 1.0); v -= 0.13 * ((d >= 1.0) & (d < 2.2))
        v += 0.08 - (1 - c.ao) * 0.30
        col = self.ramp(ramp, v, c)
        iri = smooth(0.55, 0.75, self.noise(c.Pw, 44, 91, 3))               # faint violet sheen
        c.col = mix(col, col * np.array((1.04, 0.90, 1.22)), iri * 0.8); c.v = v
        return c

    def m_headscale(self, c):
        self.m_scale(c, fine=0.66, lift=0.13); self.face_marks(c); return c

    def m_headplate(self, c):
        self.m_plate(c, lift=0.12, fine=0.7); self.face_marks(c); return c

    def face_marks(self, c):
        """Sink the eye sockets so the lit eyes read from far away; soot around the lips."""
        n = c.b.bone.name
        E = {'Center_Head': (20.6, 10, -41), 'Right_Head': (23.2, 9, -39.5), 'Left_Head': (16, 8, -28)}.get(n)
        if E is not None:
            d = np.linalg.norm((np.abs(c.P) if False else c.P * (np.sign(c.P[..., :1]) * (1, 0, 0) + (0, 1, 1))) - np.array(E), axis=-1)
            c.col = c.col * (1 - 0.62 * np.exp(-(d / 9.5) ** 2))[..., None]

    def m_belly(self, c):
        P = c.P
        n1, n2 = self.noise(P, 14, 41, 4), self.noise(P, 3.6, 42, 2)
        L = c.A
        per = 8.0
        fr = (L + (n1 - 0.5) * 2.4) / per; fr = fr - np.floor(fr)
        v = 0.46 + 0.22 * fr + (n1 - 0.5) * 0.36 + (n2 - 0.5) * 0.16
        v -= 0.34 * (fr < 0.13); v += 0.10 * (fr > 0.86)
        across = np.abs(c.u - 0.5) * 2 if abs(c.fv) > abs(c.fu) else np.abs(c.v - 0.5) * 2
        v -= 0.26 * smooth(0.55, 1.0, across)
        v += 0.14 * (c.n[1] * 0.5 + 0.5 - 0.35)
        v -= (1 - c.ao) * 0.50
        v -= 0.14 * np.exp(-c.edge / 1.4)
        c.col = self.ramp('belly', v, c); c.v = v
        return c

    def m_neck(self, c):
        """Dark hide between the armour plates; carries the storm veins of the neck."""
        k = c.meta.get('k', 0)
        S = c.P - np.array((0, 0, k * NECK_L))
        wr = 0.5 + 0.5 * np.sin((S[..., 2] + (self.noise(S, 9, 51, 3) - 0.5) * 11) / 1.45)
        n = self.noise(S, 13, 52, 4)
        v = 0.28 + 0.20 * wr + (n - 0.5) * 0.5 - (1 - c.ao) * 0.35 + 0.10 * (c.n[1] * 0.5)
        c.col = self.ramp('neck', v, c)
        d = np.minimum(self.vein(S, 33, 501, 0.85, (1, 1, 0.42)), self.vein(S, 23, 533, 0.5, (1, 1, 0.55)) * 1.15)
        g = self.line(d)
        c.col = mix(c.col, np.array((0.13, 0.30, 0.42)), 0.62 * smooth(0.35, 0.9, g))
        self.put(c.eC, self.glow(g))
        return c

    def horn_t(self, c):
        """0 at the root .. 1 at the tip, across a chain of cubes."""
        s, n = c.meta.get('seg', 0), c.meta.get('segs', 1)
        loc = {'up': np.ones_like(c.v), 'down': np.zeros_like(c.v)}.get(c.f, 1 - c.v)
        return (s + loc) / n

    def m_horn(self, c, ramp='horn'):
        t = self.horn_t(c)
        y = t * c.meta.get('segs', 1) * c.H
        n = self.noise(c.P, 7, 61, 3)
        side = c.u
        ring = 0.5 + 0.5 * np.sin(y / 1.55 + (n - 0.5) * 3.2)
        v = 0.14 + 0.62 * t ** 1.7 + (n - 0.5) * 0.22 + 0.16 * (0.5 - np.abs(side - 0.36)) - 0.13 * (ring > 0.74) * (1 - 0.6 * t)
        v += 0.10 * (np.sin(side * c.W * 1.9 + n * 5) > 0.6) * (1 - t) + 0.12 * (c.n[1] * 0.5 + 0.2)
        v -= (1 - c.ao) * 0.42
        v += 0.14 * ((c.eL < 1.1 * c.px) | (c.eR < 1.1 * c.px))
        c.col = self.ramp(ramp, v, c)
        return c

    def m_spire(self, c):
        """Obsidian lightning rod: black glass base, frosted fulgurite tip, conductor line down each face."""
        t = self.horn_t(c) if 'seg' in c.meta else np.full_like(c.u, 0.3); n = self.noise(c.P, 8, 71, 3)
        fac = ((c.u * c.W * 0.8 + c.v * c.H * 0.35 + (n - 0.5) * 8) % 9) / 9
        v = 0.13 + 0.66 * t ** 1.8 + 0.16 * fac + (n - 0.5) * 0.18 + 0.12 * (c.n[1] * 0.5 + 0.2)
        v += 0.22 * ((c.eL < 1.2 * c.px) | (c.eR < 1.2 * c.px)) - (1 - c.ao) * 0.40
        c.col = self.ramp('spire', v, c)
        if c.f not in ('up', 'down') and c.W > 2.2:
            wob = (self.noise(c.P, 5, 72, 2) - 0.5) * c.W * 0.55
            d = np.abs((c.u - 0.5) * c.W + wob) / max(0.55, 0.62 * c.px)
            g = self.line(d) * smooth(0.02, 0.2, t)
            c.col = mix(c.col, np.array((0.30, 0.62, 0.74)), 0.45 * (g > 0.6))
            self.put(c.eC, self.glow(g))
        g = smooth(0.80, 1.0, t) * 0.75
        self.put(c.eC, self.glow(g))
        if 'Spire' in c.b.bone.name: self.put(c.eN, self.glow(smooth(0.72, 1.0, t) * 0.6))
        return c

    def m_claw(self, c):
        t = self.horn_t(c) if 'seg' in c.meta else np.full_like(c.u, 0.4)
        n = self.noise(c.P, 6, 81, 3)
        v = 0.16 + 0.30 * t + (n - 0.5) * 0.2 + 0.42 * np.exp(-((c.u - 0.32) / 0.13) ** 2) * (c.f not in ('up', 'down')) + 0.12 * (c.n[1] * 0.5 + 0.2)
        v += 0.12 * (c.eL < 1.0 * c.px) - (1 - c.ao) * 0.35
        c.col = self.ramp('claw', v, c)
        return c

    def m_tooth(self, c):
        if 'seg' in c.meta: t = self.horn_t(c)
        else: t = c.v if 'down' in c.b.faces else 1 - c.v
        if c.f in ('up', 'down') and 'seg' not in c.meta: t = np.ones_like(c.v)
        n = self.noise(c.P, 3.2, 95, 2)
        v = 0.16 + 0.74 * t ** 0.62 + (n - 0.5) * 0.26 + 0.14 * (c.u < 0.42) - 0.10 * (c.u > 0.8)
        c.col = self.ramp('tooth', v, c)
        return c

    def m_mouth(self, c):
        z = c.pb[..., 2]
        t = np.clip((z - z.min()) / max(1e-6, z.max() - z.min()), 0, 1)       # 0 snout .. 1 throat
        rid = 0.5 + 0.5 * np.sin(z / 1.7 + np.abs(c.u - 0.5) * 7)
        v = 0.46 + 0.20 * rid - 0.30 * t + (self.noise(c.P, 6, 96, 3) - 0.5) * 0.3 - 0.35 * np.exp(-c.edge / 1.6)
        c.col = self.ramp('mouth', v, c)
        g = np.clip(0.25 + 0.85 * t ** 1.3 + 0.12 * rid, 0, 1) * (1 - np.exp(-c.edge / 1.8))
        self.put(c.eC, self.glow(g))
        self.put(c.eN, self.glow(np.clip(0.34 * smooth(0.55, 1.0, t), 0, 1)))
        return c

    def m_tongue(self, c):
        n = self.noise(c.P, 5, 97, 3)
        v = 0.52 + (n - 0.5) * 0.4 - 0.30 * np.exp(-((c.u - 0.5) * c.W / 1.0) ** 2) * (c.f == 'up') + 0.15 * (c.n[1]) - 0.2 * np.exp(-c.edge / 1.2)
        c.col = self.ramp('tongue', v, c)
        self.put(c.eC, self.glow(np.full_like(c.u, 0.22)))
        return c

    def m_eye(self, c):
        name = EYES[c.meta['eye']]; a, b, w = (np.array(x) for x in GLOW[name])
        if c.f == 'east': x, y = (c.u - 0.5) * 2, (c.v - 0.52) * 2
        elif c.f == 'north': x, y = (c.u - 1.0) * 1.2 - 0.2, (c.v - 0.52) * 2
        else: x, y = (c.u - 0.5) * 2, np.full_like(c.u, -0.75)
        r = np.sqrt((x * 0.92) ** 2 + (y * 0.8) ** 2)
        pup = (np.abs(x) < 0.17 * np.sqrt(np.clip(1 - (y * 1.02) ** 2, 0, 1))) & (c.f == 'east')
        g = np.clip(1.12 - 0.62 * r, 0.25, 1)
        col = mix(np.broadcast_to(a, g.shape + (3,)), np.broadcast_to(b, g.shape + (3,)), smooth(0.3, 0.65, g)); col = mix(col, np.broadcast_to(w, g.shape + (3,)), smooth(0.72, 1.0, g))
        col[pup] = np.array((0.02, 0.02, 0.06))
        c.col = col
        e = np.concatenate([col, np.where(pup, 0.0, 1.0)[..., None]], -1)
        self.put(c.eN, e); self.put(c.eC, e)
        return c

    def m_crystal(self, c):
        d1 = c.u * c.W + c.v * c.H; n = self.noise(c.P, 6, 98, 3)
        fac = np.where(d1 < (c.W + c.H) * 0.46, 0.18, 0.0) + np.where((c.W - c.u * c.W) + c.v * c.H < (c.W + c.H) * 0.34, 0.14, 0)
        v = 0.36 + fac + (n - 0.5) * 0.4 + 0.30 * (c.edge < 1.1 * c.px) + 0.10 * c.n[1]
        c.col = self.ramp('crystal', v, c)
        self.put(c.eC, self.glow(np.clip(0.55 + v * 0.55, 0, 1)))
        core = np.clip(1.0 - c.edge / 14.0, 0.55, 1)                             # resting state: only the facet edges smoulder
        self.put(c.eN, self.glow(core * 0.85))
        return c

    def m_geode(self, c):
        n, r = self.noise(c.P, 8, 99, 4), self.noise(c.P, 2.4, 100, 2)
        v = 0.22 + (n - 0.5) * 0.7 + 0.42 * (r > 0.70) - (1 - c.ao) * 0.2
        c.col = self.ramp('geode', v, c)
        g = self.line(self.vein(c.P, 13, 610, 0.7)); self.put(c.eC, self.glow(np.clip(g + 0.25 * (r > 0.7), 0, 1)))
        return c

    def m_crest(self, c):
        t = self.horn_t(c); n = self.noise(c.P, 8, 111, 3)
        v = 0.30 + 0.30 * t + (n - 0.5) * 0.3 + 0.18 * (c.n[1] * 0.5 + 0.2) - 0.12 * (np.sin(t * c.meta.get('segs', 1) * c.H / 1.8) > 0.8) - (1 - c.ao) * 0.35 + 0.16 * ((c.eL < 1.1 * c.px) | (c.eR < 1.1 * c.px))
        c.col = self.ramp('crest', v, c)
        if c.f in ('east', 'west'):                                         # resonator slits
            s = ((c.v * c.H) % 7.2) / 7.2
            slit = (np.abs(s - 0.5) < 0.17) & (np.abs(c.u - 0.5) < 0.30) & (c.H > 6)
            c.col[slit] = np.array((0.03, 0.09, 0.13))
            g = np.where(slit, 0.95, 0.0) + 0.30 * np.exp(-((np.abs(s - 0.5)) / 0.32) ** 2) * (np.abs(c.u - 0.5) < 0.40)
            e = self.glow(np.clip(g, 0, 1), 'aqua'); self.put(c.eC, e)
            e = e.copy(); e[..., 3] *= 0.42 * slit; self.put(c.eN, e)
        return c

    def m_bone(self, c):
        """Wing fingers: dark tendon with a storm vein along the top."""
        x = c.P[..., 0]; n = self.noise(c.P, 9, 121, 3)
        v = 0.52 + (n - 0.5) * 0.30 + 0.16 * c.n[1] - 0.12 * (np.sin(x / 3.1 + n * 4) > 0.86) - (1 - c.ao) * 0.2 + 0.16 * (c.eT < 1.2 * c.px) - 0.16 * (c.eB < 1.2 * c.px)
        c.col = self.ramp('bone', v, c)
        if c.f in ('up', 'down') and c.W > c.H * 0:
            wob = (self.noise(c.P, 12, 122, 3) - 0.5) * c.H * 0.8
            g = self.line(np.abs((c.v - 0.5) * c.H + wob) / max(0.6, 0.62 * c.px))
            c.col = mix(c.col, np.array((0.16, 0.36, 0.50)), 0.5 * (g > 0.6)); self.put(c.eW, self.glow(g))
        return c

    # ------------------------------------------------------------------ alpha sheets
    def m_mane(self, c):
        """A sheaf of storm-grey quills, dark root to frosted tip."""
        rng = np.random.default_rng(int(c.b.uvkey[-1]) * 31 + 5)
        x, y = (c.u - 0.5) * c.W, (1 - c.v) * c.H                            # y up from the root
        al = np.zeros_like(x); col = np.zeros(x.shape + (3,))
        for layer, (n, hh, wk, dv) in enumerate(((8, 0.70, 2.0, -0.20), (6, 0.90, 1.7, -0.10), (5, 1.0, 1.35, -0.02))):
            for j in rng.permutation(n):
                x0 = (j + 0.5) / n * c.W * 0.92 - c.W * 0.46 + rng.uniform(-1.8, 1.8)
                h = c.H * hh * rng.uniform(0.72, 0.99) * (1 - 0.34 * (abs(x0) / (c.W / 2)) ** 2)
                lean = x0 * 0.34 + rng.uniform(-4, 4); w0 = c.W / n * wk * rng.uniform(0.85, 1.1) / 1.6
                t = np.clip(y / h, 0, 1)
                cx = x0 * 0.78 + lean * t ** 1.6 + math.sin(j * 1.7) * 1.8 * t
                w = w0 * (1 - t ** 1.7) + 0.40
                d = np.abs(x - cx); ins = (d < w) & (y < h)
                v = 0.06 + 0.62 * t ** 1.25 + dv + 0.20 * np.exp(-(d / 0.8) ** 2) - 0.26 * (d > w - 1.05) + rng.uniform(-0.07, 0.07)
                q = self.ramp('mane', v, c); col[ins] = q[ins]; al[ins] = 1
        c.col, c.alpha = col, al
        t = (1 - c.v) * al
        g = np.clip(smooth(0.62, 1.0, t) * 0.7, 0, 1); e = self.glow(g); e[..., 3] *= al; self.put(c.eC, e)
        return c

    def m_fin(self, c):
        """Ear sails and the neck sail of the curious head."""
        n = self.noise(c.P, 11, 131, 4)
        if 'sail' in c.b.name:
            t = 1 - c.v; al = (t < 0.80 + 0.16 * np.sin(c.u * math.pi) ** 0.6 * 1.2 - 0.05 + (n - 0.5) * 0.14)
            ray = np.abs(((c.u * 3.0 + 0.08 * np.sin(t * 5)) % 1) - 0.5)
        else:
            t = c.u; half = np.abs(c.v - 0.5) * 2
            lim = t * 1.0 + 0.03
            al = (half < lim) & (t < 0.985 - 0.17 * (1 - half ** 2) + (n - 0.5) * 0.06)
            ray = np.abs(((half / np.maximum(t, 0.05) * 1.5) % 1) - 0.5)
        v = 0.20 + 0.60 * t + (n - 0.5) * 0.36 - 0.24 * (ray > 0.42) + 0.10 * (ray < 0.08)
        c.col = self.ramp('fin', v, c); c.alpha = al.astype(float)
        g = np.clip((ray > 0.43) * 0.75 + smooth(0.75, 1.0, t) * 0.35, 0, 1) * al
        e = self.glow(g, 'aqua'); self.put(c.eC, e)
        return c

    def wing_setup(self):
        """Veins, tears and outline in wing-plane coordinates - one picture for the whole wing."""
        m = self.m; N = m.wing_nodes; rng = np.random.default_rng(20)
        self.wing_lines = []; main, fine, energy = [], [], []
        for W, J, T in N['fingers']: self.wing_lines += [(*W, *J, 1.0), (*J, *T, 1.0)]
        self.wing_lines += [(*N['S'], *N['E'], 1.0), (*N['E'], *N['fingers'][0][0], 1.0)]
        o = m.wing_outline
        f = N['fingers']
        for s in range(3):
            (W, J, T), (W2, J2, T2) = f[s], f[s + 1]
            for a, fa in ((0.34, 1.0), (0.66, 1.0)):
                st = W + (J - W) * 0.30 * (1 - a) + (J2 - W2) * 0.30 * a
                en = (T * (1 - a) + T2 * a) * 0.90 + st * 0.10
                energy += bolt(st, en, rng, 0.055, 5, 1.0, 0.5, 0.75, 0.30)
            for q in np.linspace(0.12, 0.95, 9):
                p0 = W + (J - W) * q if q < 0.5 else J + (T - J) * (q - 0.5) * 2
                p1 = W2 + (J2 - W2) * q if q < 0.5 else J2 + (T2 - J2) * (q - 0.5) * 2
                fine += bolt(p0, p0 + (p1 - p0) * 0.48, rng, 0.06, 4, 0.8, 0.3, 0.8, 0.4); fine += bolt(p1, p1 + (p0 - p1) * 0.48, rng, 0.06, 4, 0.8, 0.3, 0.8, 0.4)
        W4, J4, T4 = f[3]
        for a, b in (((W4 * 0.55 + N['E'] * 0.45), (T4 * 0.62 + N['E2'] * 0.38)), ((N['E'] * 0.9 + W4 * 0.1), (N['E2'] * 0.92 + T4 * 0.08)),
                     ((N['S'] * 0.55 + N['E'] * 0.45), (N['B2'] * 0.45 + N['E2'] * 0.55)), ((N['S'] * 0.9 + N['E'] * 0.1), (N['B2'] * 0.86 + N['E2'] * 0.14))):
            a, b = np.array(a), np.array(b); energy += bolt(a + (b - a) * 0.06, a + (b - a) * 0.92, rng, 0.06, 5, 1.0, 0.5, 0.75, 0.28)
        for t in np.linspace(0.1, 0.95, 9):
            p0 = W4 + (T4 - W4) * t; p1 = N['E'] + (N['E2'] - N['E']) * t; fine += bolt(p0, p1, rng, 0.05, 5, 0.8, 0.5, 0.8, 0.3)
            p2 = N['S'] + (N['B2'] - N['S']) * t; fine += bolt(p1, p2, rng, 0.05, 5, 0.8, 0.5, 0.8, 0.3)
        self.w_energy, self.w_fine, self.w_bones = np.array(energy), np.array(fine), np.array(self.wing_lines)
        holes = []
        for _ in range(26):                                                 # small tears close to the trailing edge
            k = rng.integers(8, len(o) - 3); p = o[k] + (N['H'] - o[k]) * rng.uniform(0.06, 0.24)
            holes.append((*p, rng.uniform(2.2, 5.2), rng.uniform(1.3, 2.6), rng.uniform(0, math.pi)))
        self.w_holes = holes

    def m_membrane(self, c):
        o, yaw = c.meta['frame']; a = math.radians(yaw); cs, sn = math.cos(a), math.sin(a)
        lx, lz = c.pb[..., 0], c.pb[..., 2]
        X, Z = o[0] + lx * cs + lz * sn, o[1] - lx * sn + lz * cs
        xr, zr = X.ravel(), Z.ravel(); sh = X.shape
        Q = np.stack([X, np.zeros_like(X), Z], -1)
        panel = poly_sd(xr, zr, np.asarray(c.meta['poly'])).reshape(sh)
        out = poly_sd(xr, zr, self.m.wing_outline).reshape(sh)              # < 0 inside the wing
        lead = seg_dist(xr, zr, self.w_bones).reshape(sh)                    # distance to the wing skeleton
        rag = self.noise(Q, 15, 141, 4); rag2 = self.noise(Q, 5, 142, 2)
        trail = smooth(10, 34, lead)
        al = (panel < 0.8) & (out < -(1.0 + 9.0 * smooth(0.48, 0.78, rag) * trail + 2.4 * rag2 * trail))
        for hx, hz, rx, rz, an in self.w_holes:
            dx, dz = X - hx, Z - hz; q = ((dx * math.cos(an) + dz * math.sin(an)) / rx) ** 2 + ((-dx * math.sin(an) + dz * math.cos(an)) / rz) ** 2
            al &= q > 1 + (rag2 - 0.5)
        n1 = self.noise(Q, 52, 143, 4); n2 = self.noise(Q, 9, 144, 3)
        fold = 0.5 + 0.5 * np.sin(lead / 5.6 + (n1 - 0.5) * 9)
        rim = np.exp(-np.maximum(-out - 1.5, 0) / 7.0) * trail
        v = 0.30 + 0.20 * smooth(4, 52, lead) + (n1 - 0.5) * 0.46 + (n2 - 0.5) * 0.16 + 0.07 * fold + 0.16 * rim - 0.26 * np.exp(-(lead / 6.0) ** 2)
        d = seg_dist(xr, zr, self.w_fine).reshape(sh); fine = np.exp(-(d * 1.25) ** 2)
        v -= 0.17 * fine
        dist = np.hypot(X - self.m.wing_nodes['H'][0], Z - self.m.wing_nodes['H'][1])
        cold = np.clip(smooth(150, 330, dist + (n1 - 0.5) * 130) * 0.85 + rim * 0.55, 0, 1) * smooth(0.30, 0.62, n1 + 0.10)
        col = mix(self.ramp('membrane', v, c), self.ramp('membrane2', v + 0.05, c), cold)
        star = self.noise(Q, 1.35, 145, 1)                                   # charged dust, like a night sky
        s = (star > 0.94) & (lead > 7)
        col[s] = mix(col[s], np.array((0.74, 0.80, 1.0)), 0.62)
        e = seg_dist(xr, zr, self.w_energy).reshape(sh)
        g = self.line(e * 0.92)
        col = mix(col, np.array((0.20, 0.42, 0.62)), 0.42 * smooth(0.4, 0.95, g))
        c.col = col; c.alpha = al.astype(float)
        eW = self.glow(np.clip(g + 0.28 * fine * smooth(0.45, 0.65, n1), 0, 1)); eW[..., 3] *= al; self.put(c.eW, eW)
        e2 = np.zeros(sh + (4,)); e2[s & al] = (0.62, 0.86, 1.0, 0.55); self.put(c.eW, e2)
        return c

    # ------------------------------------------------------------------ storm veins on the armour
    def body_veins(self, c):
        n = c.b.bone.name; mat = c.b.mat
        if mat not in ('scale', 'plate', 'belly', 'headscale'): return
        if n in ('Chest', 'Storm_Core') or n.startswith('Storm_Core'):
            core = np.array((0, 268, -190.)); d0 = np.linalg.norm(c.Pw - core, axis=-1)
            amt = 1 - smooth(60, 150, d0)
            if amt.max() < 0.02: return
            d = np.minimum(self.vein(c.Pw, 62, 700, 0.85), self.vein(c.Pw, 40, 731, 0.5) * 1.15)
            g = self.line(d / np.clip(amt, 0.3, 1)) * smooth(0.0, 0.35, amt)
        elif 'Tail' in n and mat == 'scale':
            k = 0
            try: k = int(n[-2:]) + (0 if 'Root' in n else 3)
            except ValueError: pass
            S = c.P + np.array((0, 0, k * TAIL_L)); g = self.line(self.vein(S, 34, 760, 0.7, (1, 1, 0.42))) * 0.8
        elif 'Wing_Upper' in n or 'Wing_Forearm' in n or 'Wing_Root' in n or 'Wing_Hand' in n:
            if mat != 'scale': return
            g = self.line(self.vein(c.P, 44, 790, 0.7, (0.42, 1, 1)))
            c.col = mix(c.col, np.array((0.16, 0.34, 0.48)), 0.40 * smooth(0.5, 0.95, g)); self.put(c.eW, self.glow(g)); return
        else: return
        c.col = mix(c.col, np.array((0.15, 0.33, 0.46)), 0.42 * smooth(0.5, 0.95, g))
        self.put(c.eC, self.glow(g))

    # ------------------------------------------------------------------ run
    def one(self, k):
        i = self.isl[k]; c = self.ctx(k, i)
        getattr(self, 'm_' + i.box.mat)(c)
        self.body_veins(c)
        return k, np.concatenate([np.clip(c.col, 0, 1), c.alpha[..., None], c.eN, c.eC, c.eW], -1).astype(np.float32)

    def run(self, procs=4):
        self.bake_ao()
        global _P; _P = self
        order = sorted(range(len(self.isl)), key=lambda k: -self.isl[k].w * self.isl[k].h)
        if procs > 1:
            with mp.get_context('fork').Pool(procs) as pool:
                done = pool.map(_paint_one, order, chunksize=12)
        else: done = [self.one(k) for k in order]
        for k, a in done: self.store(self.isl[k], a)
        return self

    def store(self, i, a):
        al = a[..., 3]
        y, x, h, w, p = i.y, i.x, i.h, i.w, i.pad
        for n, dst in enumerate((self.base, self.eN, self.eC, self.eW)):
            src = a[..., n * 4:n * 4 + 4].copy()
            if n: src[..., 3] *= (al > 0)
            dst[y:y + h, x:x + w] = src
            if p:                                                          # one texel gutter around alpha/bright parts
                dst[y - 1, x:x + w] = src[0]; dst[y + h, x:x + w] = src[-1]
                dst[y - 1:y + h + 1, x - 1] = dst[y - 1:y + h + 1, x]; dst[y - 1:y + h + 1, x + w] = dst[y - 1:y + h + 1, x + w - 1]

    def images(self):
        out = {}
        for name, a in (('', self.base), ('_emissive', self.eN), ('_charge_emissive', self.eC), ('_wing_emissive', self.eW)):
            a = a.copy()
            if name == '': a[..., 3] = (a[..., 3] > 0.5)
            else: a[..., 3] = np.where(a[..., 3] < 0.05, 0, a[..., 3])
            q = np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
            q[q[..., 3] == 0] = 0
            out[name] = Image.fromarray(q, 'RGBA') if False else Image.fromarray(q)
        return out


_P = None


def _paint_one(k):
    return _P.one(k)


def png_bytes(im):
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True)
    return b.getvalue()
