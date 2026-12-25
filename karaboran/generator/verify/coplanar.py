"""Finds visible faces that lie in the same plane and overlap (they flicker in game). Rest pose, whole model."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kb import shape
from kb.core import cull_hidden, NORMALS
from kb.atlas import _place
m = shape.build(); cull_hidden(m); W = m.fk(); F = []; g = (np.arange(7) + .5) / 7; U, V = (a.ravel() for a in np.meshgrid(g, g)); boxes = [b for b in m.boxes if b.mat != 'membrane']   # wing sheets overlap only in a thin strip that shows the same picture
inv = []; cen = []; rad = []
for b in boxes:
    M = W[b.bone.index] @ _place(b); inv.append(np.linalg.inv(M)); cen.append((M @ np.r_[(b.frm + b.to) / 2, 1])[:3]); rad.append(np.linalg.norm(b.size) / 2)
    for f in b.faces:
        n = M[:3, :3] @ np.array(NORMALS[f], float); P = b.face_point(f, U, V) @ M[:3, :3].T + M[:3, 3]; a, c = b.face_dims(f); F.append((b, f, n, P, a * c))
cen, rad = np.array(cen), np.array(rad); idx = {id(b): i for i, b in enumerate(boxes)}; faces = {}
for b, f, n, P, A in F: faces.setdefault(id(b), []).append((f, n))
hits = {}
for b, f, n, P, A in F:
    i = idx[id(b)]; near = np.nonzero(np.linalg.norm(cen - cen[i], axis=1) < rad + rad[i])[0]
    for j in near:
        o = boxes[j]
        if j == i: continue
        for f2, n2 in faces.get(id(o), []):
            if abs(n @ n2) < 0.99995: continue
            Q = P @ inv[j][:3, :3].T + inv[j][:3, 3]; ax = {'e': 0, 'w': 0, 'u': 1, 'd': 1, 'n': 2, 's': 2}[f2[0]]; plane = (o.to if f2 in ('east', 'up', 'south') else o.frm)[ax]; k = [x for x in range(3) if x != ax]
            ok = (np.abs(Q[:, ax] - plane) < 0.12) & np.all((Q[:, k] > o.frm[k] + .05) & (Q[:, k] < o.to[k] - .05), axis=1)
            area = ok.mean() * A
            if area > 6 and n @ n2 > 0: key = tuple(sorted((f'{b.bone.name}/{b.name}.{f}', f'{o.bone.name}/{o.name}.{f2}'))); hits[key] = max(hits.get(key, 0), area)
print(len(hits), 'coplanar overlapping pairs')
seen = set()
for (a, b), v in sorted(hits.items(), key=lambda x: -x[1]):
    k = (a.replace('Left', 'Right'), b.replace('Left', 'Right'))
    if k in seen: continue
    seen.add(k); print(f'  {v:6.0f} u2  {a}  ~  {b}')
    if len(seen) > 40: break
