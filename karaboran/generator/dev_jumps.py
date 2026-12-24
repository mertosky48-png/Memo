"""Largest per-frame rotation step of every bone (Euler flips show up as huge steps)."""
import sys, numpy as np
from kb import shape, rig, bake, anims
from kb.core import cull_hidden
m = shape.build(); rg = rig.Rig(m); lim = float(sys.argv[1]) if len(sys.argv) > 1 else 14; tot = 0
for a in anims.REG:
    N = int(round(a['length'] * bake.FPS)); t = np.linspace(0, a['length'], N + 1); r, p, s = rg.solve(a['fn'](t), t, a['loop'] == 'loop', ground=a['ground'])
    d = np.abs(np.diff(np.unwrap(r * np.pi / 180, axis=0), axis=0)).max(2) * 180 / np.pi; k = d.max(0); q = [(k[b.index], b.name, t[d[:, b.index].argmax()]) for b in m.bones if k[b.index] > lim]
    if q: q.sort(reverse=True); tot += len(q); print(a['name'], '; '.join(f'{n} {v:.0f}deg@{x:.2f}' for v, n, x in q[:6]), f'(+{len(q)-6})' if len(q) > 6 else '')
print('bones over limit', tot)
