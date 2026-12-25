"""Karaboran generator - core data model.

Coordinate system used everywhere in the generator is Blockbench's internal one:
    +X = the creature's right, +Y = up, -Z = forward (north). 16 units = 1 block.
The Bedrock/GeckoLib files mirror X, that flip happens only inside the exporters.
Bone/cube rotations are Euler degrees applied as R = Rz * Ry * Rx (Blockbench 'ZYX').
"""
import math
import re
import uuid
import numpy as np

FACES = ('north', 'east', 'south', 'west', 'up', 'down')
NORMALS = {
    'north': (0, 0, -1), 'south': (0, 0, 1), 'east': (1, 0, 0),
    'west': (-1, 0, 0), 'up': (0, 1, 0), 'down': (0, -1, 0),
}
SHORT = {'n': 'north', 'e': 'east', 's': 'south', 'w': 'west', 'u': 'up', 'd': 'down'}
NS = uuid.UUID('6f0d1c1e-6b61-4b72-8a6f-6b6172610001')


def uid(*parts):
    return str(uuid.uuid5(NS, '/'.join(str(p) for p in parts)))


# --------------------------------------------------------------------------- math
def rot_x(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def euler(r):
    """R = Rz Ry Rx for r = (x, y, z) in degrees."""
    x, y, z = (math.radians(v) for v in r)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx]], float)


def to_euler(R):
    sy = -R[2, 0]
    sy = max(-1.0, min(1.0, sy))
    y = math.asin(sy)
    if abs(sy) < 0.999999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1]); z = 0.0
    return np.degrees([x, y, z])


def dir_euler_y(d, roll=0.0):
    """Euler that maps local +Y onto direction d, plus a roll around that axis."""
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    rx = math.degrees(math.asin(max(-1, min(1, d[2]))))
    rz = math.degrees(math.atan2(-d[0], d[1]))
    R = euler((rx, 0, rz))
    if roll:
        R = R @ rot_y(roll)
    return to_euler(R)


# --------------------------------------------------------------------------- model
class Box:
    __slots__ = ('name', 'frm', 'to', 'rot', 'piv', 'mat', 'faces', 'uvkey', 'flip', 'dens',
                 'bone', 'uv', 'meta', 'src', 'id')

    def __init__(self, bone, name, frm, to, mat, rot=(0, 0, 0), piv=None, faces='neswud',
                 uvkey=None, dens=1.0, meta=None):
        self.bone = bone
        self.name = name
        a, b = np.asarray(frm, float), np.asarray(to, float)
        self.frm, self.to = np.minimum(a, b), np.maximum(a, b)
        self.rot = np.asarray(rot, float)
        self.piv = (self.frm + self.to) / 2 if piv is None else np.asarray(piv, float)
        self.mat = mat
        self.faces = [SHORT[c] for c in faces]
        self.uvkey = uvkey
        self.flip = False
        self.dens = dens
        self.uv = {}
        self.meta = dict(meta or {})
        self.src = None
        self.id = None

    @property
    def size(self):
        return self.to - self.frm

    def matrix(self):
        """4x4 box->bone-local transform."""
        M = np.eye(4)
        R = euler(self.rot)
        M[:3, :3] = R
        M[:3, 3] = self.piv - R @ self.piv
        return M

    def face_point(self, face, u, v):
        """Position (bone-local before cube rotation) of face coordinate u,v in [0,1]."""
        (x0, y0, z0), (x1, y1, z1) = self.frm, self.to
        u, v = np.asarray(u, float), np.asarray(v, float)
        one = np.ones_like(u)
        if face == 'north': return np.stack([x1 - u * (x1 - x0), y1 - v * (y1 - y0), z0 * one], -1)
        if face == 'south': return np.stack([x0 + u * (x1 - x0), y1 - v * (y1 - y0), z1 * one], -1)
        if face == 'east': return np.stack([x1 * one, y1 - v * (y1 - y0), z1 - u * (z1 - z0)], -1)
        if face == 'west': return np.stack([x0 * one, y1 - v * (y1 - y0), z0 + u * (z1 - z0)], -1)
        if face == 'up': return np.stack([x0 + u * (x1 - x0), y1 * one, z0 + v * (z1 - z0)], -1)
        if face == 'down': return np.stack([x0 + u * (x1 - x0), y0 * one, z1 - v * (z1 - z0)], -1)
        raise KeyError(face)

    def face_dims(self, face):
        w, h, d = self.size
        if face in ('north', 'south'): return w, h
        if face in ('east', 'west'): return d, h
        return w, d


class Bone:
    def __init__(self, model, name, parent, pivot, rot):
        self.model = model
        self.name = name
        self.parent = parent
        self.pivot = np.asarray(pivot, float)      # absolute, in un-rotated model space
        self.rot = np.asarray(rot, float)
        self.boxes = []
        self.children = []
        self.index = None

    # ---- geometry helpers (all coordinates are local to the bone pivot)
    def box(self, name, frm, to, mat, sym=False, **kw):
        b = Box(self, name, frm, to, mat, **kw)
        self.boxes.append(b)
        if sym:
            new = re.sub(r'_r(?=(_\d+)?$)', '_l', name)
            m = mirror_box(b, self, new if new != name else name + '_l')
            self.boxes.append(m)
        return b

    def cbox(self, name, center, size, mat, **kw):
        c, s = np.asarray(center, float), np.asarray(size, float)
        return self.box(name, c - s / 2, c + s / 2, mat, **kw)

    def seg(self, name, p, q, w, d, mat, over=0.0, over0=None, roll=0.0, **kw):
        """Box of cross-section w x d running from p to q (its long axis is local Y)."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        L = np.linalg.norm(q - p)
        dirn = (q - p) / L
        o0 = over if over0 is None else over0
        a, b = p - dirn * o0, q + dirn * over
        c = (a + b) / 2
        H = L + o0 + over
        return self.cbox(name, c, (w, H, d), mat, rot=dir_euler_y(dirn, roll), **kw)

    def curve(self, name, pts, widths, mat, depths=None, over=1.0, roll=0.0, uvkey=None, **kw):
        """Chain of boxes along a poly-line: horns, spires, claws, spikes."""
        out = []
        pts = [np.asarray(p, float) for p in pts]
        n = len(pts) - 1
        for i in range(n):
            w = (widths[i] + widths[i + 1]) / 2 if len(widths) == n + 1 else widths[i]
            dd = w if depths is None else ((depths[i] + depths[i + 1]) / 2 if len(depths) == n + 1 else depths[i])
            k = f'{uvkey}_{i}' if uvkey else None
            meta = dict(kw.pop('meta', {}) or {})
            meta.update(seg=i, segs=n)
            out.append(self.seg(f'{name}_{i + 1}' if n > 1 else name, pts[i], pts[i + 1], w, dd, mat,
                                over=over if i < n - 1 else 0, over0=over if i else 0, roll=roll,
                                uvkey=k, meta=meta, **kw))
            kw['meta'] = {k2: v2 for k2, v2 in meta.items() if k2 not in ('seg', 'segs')}
        return out


def mirror_box(b, bone, name=None):
    m = Box(bone, name or b.name, (-b.to[0], b.frm[1], b.frm[2]), (-b.frm[0], b.to[1], b.to[2]), b.mat,
            rot=(b.rot[0], -b.rot[1], -b.rot[2]), piv=(-b.piv[0], b.piv[1], b.piv[2]),
            uvkey=b.uvkey, dens=b.dens, meta=b.meta)
    swap = {'east': 'west', 'west': 'east'}
    m.faces = [swap.get(f, f) for f in b.faces]
    m.flip = not b.flip
    m.src = b
    return m


class Model:
    def __init__(self, name):
        self.name = name
        self.bones = []
        self.by_name = {}
        self.tex = 1024

    def bone(self, name, parent=None, offset=(0, 0, 0), rot=(0, 0, 0)):
        """offset is relative to the parent's pivot, in the parent's local axes."""
        assert name.lower() not in {b.name.lower() for b in self.bones}, f'duplicate bone {name}'
        p = self.by_name[parent] if isinstance(parent, str) else parent
        piv = (p.pivot if p else 0) + np.asarray(offset, float)
        b = Bone(self, name, p, piv, rot)
        b.index = len(self.bones)
        self.bones.append(b)
        self.by_name[name] = b
        if p: p.children.append(b)
        return b

    def __getitem__(self, k):
        return self.by_name[k]

    def mirror_tree(self, root, a, b, new_parent=None):
        """Copy a bone subtree to the other side (x -> -x), sharing UVs with the original."""
        src = self.by_name[root] if isinstance(root, str) else root
        made = {}

        def go(o, parent):
            off = o.pivot - (o.parent.pivot if o.parent else 0)
            nb = self.bone(o.name.replace(a, b).replace(a.lower(), b.lower()), parent, (-off[0], off[1], off[2]),
                           (o.rot[0], -o.rot[1], -o.rot[2]))
            made[o.name] = nb
            for bx in o.boxes:
                nb.boxes.append(mirror_box(bx, nb))
            for c in list(o.children):
                go(c, nb)
        go(src, new_parent or src.parent)
        return made

    @property
    def boxes(self):
        for b in self.bones:
            for x in b.boxes:
                yield x

    # ---- kinematics
    def rest(self):
        return np.array([b.rot for b in self.bones])

    def fk(self, rot=None, pos=None, scl=None):
        """World 4x4 per bone. rot: absolute Euler (n,3) degrees; pos: internal offset; scl: scale."""
        n = len(self.bones)
        W = np.zeros((n, 4, 4))
        for b in self.bones:
            i = b.index
            r = b.rot if rot is None else rot[i]
            M = np.eye(4)
            R = euler(r)
            if scl is not None:
                R = R * np.asarray(scl[i])[None, :]
            M[:3, :3] = R
            M[:3, 3] = b.pivot - R @ b.pivot
            if pos is not None:
                M[:3, 3] += pos[i]
            W[i] = M if b.parent is None else W[b.parent.index] @ M
        return W

    def pivots_world(self, W):
        out = np.zeros((len(self.bones), 3))
        for b in self.bones:
            out[b.index] = W[b.index][:3, :3] @ b.pivot + W[b.index][:3, 3]
        return out

    def box_corners(self, W, pred=None):
        """World corners (m,8,3) and bone index (m,)."""
        C, I, B = [], [], []
        for x in self.boxes:
            if pred and not pred(x): continue
            M = x.matrix()
            pts = np.array([[(x.frm, x.to)[(k >> a) & 1][a] for a in range(3)] for k in range(8)])
            pts = pts @ M[:3, :3].T + M[:3, 3] + x.bone.pivot
            w = W[x.bone.index]
            C.append(pts @ w[:3, :3].T + w[:3, 3]); I.append(x.bone.index); B.append(x)
        return np.array(C), np.array(I), B


# --------------------------------------------------------------------------- hidden faces
def cull_hidden(model, grid=5, eps=0.15):
    """Drop faces that are completely buried in other cubes of the same bone."""
    removed = 0
    g = (np.arange(grid) + 0.5) / grid
    g = np.concatenate([[0.01], g, [0.99]])
    U, V = np.meshgrid(g, g)
    U, V = U.ravel(), V.ravel()
    for bone in model.bones:
        bxs = [b for b in bone.boxes]
        solid = [b for b in bxs if b.size.min() > 0.01 and b.mat not in ('membrane', 'mane', 'fin', 'quill')]
        inv = [(np.linalg.inv(b.matrix()), b.frm, b.to, b) for b in solid]
        for b in bxs:
            M = b.matrix()
            keep = []
            for f in b.faces:
                P = b.face_point(f, U, V) + np.asarray(NORMALS[f]) * eps
                P = P @ M[:3, :3].T + M[:3, 3]
                inside = np.zeros(len(P), bool)
                for iM, lo, hi, o in inv:
                    if o is b: continue
                    Q = P @ iM[:3, :3].T + iM[:3, 3]
                    inside |= np.all((Q >= lo - 1e-6) & (Q <= hi + 1e-6), axis=1)
                    if inside.all(): break
                if inside.all():
                    removed += 1
                else:
                    keep.append(f)
            b.faces = keep
    return removed
