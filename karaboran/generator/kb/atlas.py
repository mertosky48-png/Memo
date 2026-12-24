"""UV islands: sharing (mirrors, repeated parts) and packing into the 1024x1024 atlas."""
import numpy as np

SWAP = {'east': 'west', 'west': 'east'}
PAD_MATS = {'membrane', 'mane', 'fin', 'tooth', 'eye', 'crystal'}


class Island:
    __slots__ = ('key', 'box', 'face', 'users', 'w', 'h', 'x', 'y', 'pad', 'k')

    def __init__(self, key, box, face):
        self.key, self.box, self.face = key, box, face
        self.users = []
        self.w = self.h = self.x = self.y = 0
        self.pad = 1 if box.mat in PAD_MATS else 0
        self.k = 1.0


def resolve(b, f):
    """Follow mirror links to the original cube. Returns (box, face, flipped)."""
    flip = False
    while b.src is not None:
        b, f, flip = b.src, SWAP.get(f, f), not flip
    if f == 'west' and 'east' in b.faces and b.mat not in PAD_MATS and abs(b.frm[0] + b.to[0]) < 1e-6 and abs(b.rot[1]) + abs(b.rot[2]) < 1e-6:
        f, flip = 'east', not flip                        # symmetric cube: both flanks share one island
    return b, f, flip


def visibility(model, grid=6):
    """Fraction of every face that is not buried in cubes of the same bone or its neighbours."""
    from .core import NORMALS
    W = model.fk()
    solid = [b for b in model.boxes if b.size.min() > 0.01]
    data = {}
    for b in solid:
        data[id(b)] = W[b.bone.index] @ _place(b)
    inv = [(np.linalg.inv(data[id(b)]), b) for b in solid]
    cen = np.array([(data[id(b)] @ np.r_[(b.frm + b.to) / 2, 1])[:3] for b in solid])
    rad = np.array([np.linalg.norm(b.size) / 2 for b in solid])
    g = (np.arange(grid) + 0.5) / grid
    U, V = (a.ravel() for a in np.meshgrid(g, g))
    vis = {}
    for b in model.boxes:
        M = data.get(id(b)) if id(b) in data else W[b.bone.index] @ _place(b)
        c = (M @ np.r_[(b.frm + b.to) / 2, 1])[:3]
        near = np.nonzero(np.linalg.norm(cen - c, axis=1) < rad + np.linalg.norm(b.size) / 2 + 1)[0]
        for f in b.faces:
            P = b.face_point(f, U, V) + np.asarray(NORMALS[f]) * 0.3
            P = P @ M[:3, :3].T + M[:3, 3]
            ins = np.zeros(len(P), bool)
            for k in near:
                iM, o = inv[k]
                if o is b: continue
                Q = P @ iM[:3, :3].T + iM[:3, 3]
                ins |= np.all((Q > o.frm) & (Q < o.to), axis=1)
            vis[(id(b), f)] = 1 - ins.mean()
    return vis


def _place(b):
    """cube space (bone local) -> un-rotated model space"""
    M = b.matrix().copy()
    M[:3, 3] += b.bone.pivot
    return M


def collect(model):
    isl = {}
    for b in model.boxes:
        for f in b.faces:
            o, of, flip = resolve(b, f)
            key = ('k', o.uvkey, of) if o.uvkey else ('b', id(o), of)
            if key not in isl:
                isl[key] = Island(key, o, of)
            isl[key].users.append((b, f, flip))
    return list(isl.values())


def skyline(rects, W, H):
    """rects: list of (w, h). Bottom-left skyline. Returns positions or None."""
    sky = [[0, 0, W]]                                     # x, y, width
    out = []
    for w, h in rects:
        best = None
        for i in range(len(sky)):
            x = sky[i][0]
            if x + w > W: break
            y, left, j = 0, w, i
            while left > 0:
                y = max(y, sky[j][1]); left -= sky[j][2]; j += 1
            if y + h > H: continue
            if best is None or (y + h, x) < best[:2]: best = (y + h, x, i, y)
        if best is None: return None
        top, x, i, y = best
        out.append((x, y))
        sky.insert(i, [x, top, w])
        j = i + 1
        while j < len(sky):
            prev_end = sky[j - 1][0] + sky[j - 1][2]
            if sky[j][0] >= prev_end: break
            cut = prev_end - sky[j][0]
            sky[j][0] += cut; sky[j][2] -= cut
            if sky[j][2] <= 0: sky.pop(j)
            else: break
        k = 0
        while k < len(sky) - 1:
            if sky[k][1] == sky[k + 1][1]:
                sky[k][2] += sky[k + 1][2]; sky.pop(k + 1)
            else: k += 1
    return out


def layout(isl, size, scale):
    for i in isl:
        a, b = i.box.face_dims(i.face)
        k = scale * i.box.dens * i.k
        i.w, i.h = max(1, round(a * k)), max(1, round(b * k))
    order = sorted(isl, key=lambda i: (-(i.h + 2 * i.pad), -(i.w + 2 * i.pad)))
    pos = skyline([(i.w + 2 * i.pad, i.h + 2 * i.pad) for i in order], size, size)
    if pos is None: return False
    for i, (x, y) in zip(order, pos):
        i.x, i.y = x + i.pad, y + i.pad
    return True


def pack(model, size=1024, lo=0.4, hi=1.6, steps=11):
    isl = collect(model)
    vis = visibility(model)
    for i in isl:
        v = max(vis[(id(b), f)] for b, f, _ in i.users)
        i.k = 1.0 if v > 0.5 else (0.75 if v > 0.25 else 0.5)
    best = None
    for _ in range(steps):
        mid = (lo + hi) / 2
        if layout(isl, size, mid): best, lo = mid, mid
        else: hi = mid
    assert best, 'atlas does not fit'
    layout(isl, size, best)
    for i in isl:
        r = [i.x, i.y, i.x + i.w, i.y + i.h]
        for b, f, flip in i.users:
            b.uv[f] = [r[2], r[1], r[0], r[3]] if flip else list(r)
    used = sum(i.w * i.h for i in isl) / size ** 2
    return isl, best, used
