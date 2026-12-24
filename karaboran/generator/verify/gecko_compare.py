"""Compares the vertices GeckoLib would draw with the ones the generator designed. usage: gecko_compare.py jobs|check MODEL_DIR JOBS BIN"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
mode, mdir, jobs, binf = sys.argv[1:5]
A = json.load(open(f'{mdir}/karaboran.animation.json'))['animations']
if mode == 'jobs':
    J = [dict(anim=None, t=0)] + [dict(anim=n, t=round(a['animation_length'] * f, 4)) for n, a in A.items() for f in (0.0, 0.21, 0.5, 0.83, 0.999)]
    json.dump(J, open(jobs, 'w')); print(len(J), 'poses'); sys.exit()
from kb import shape, rig, anims, bake
from kb.core import cull_hidden
from kb.atlas import _place
J = json.load(open(jobs)); m = shape.build(); cull_hidden(m); rg = rig.Rig(m)
G = json.load(open(f'{mdir}/karaboran.geo.json'))['minecraft:geometry'][0]['bones']; UV = {(b['name'], i): c['uv'] for b in G for i, c in enumerate(b.get('cubes', []))}
order = m.bones                                                           # same order as the bones in the geo file
Q = dict(west=((0,1,1),(0,1,0),(0,0,0),(0,0,1)), east=((1,1,0),(1,1,1),(1,0,1),(1,0,0)), north=((0,1,0),(1,1,0),(1,0,0),(0,0,0)), south=((1,1,1),(0,1,1),(0,0,1),(1,0,1)), up=((0,1,1),(1,1,1),(1,1,0),(0,1,0)), down=((0,0,0),(1,0,0),(1,0,1),(0,0,1)))
P, I, T = [], [], []
for b in order:
    for i, x in enumerate(b.boxes):
        M = _place(x)
        for f in ('west', 'east', 'north', 'south', 'up', 'down'):
            if f not in x.faces: continue
            v = np.array([[(x.frm, x.to)[c][k] for k, c in enumerate(q)] for q in Q[f]]); P.append(v @ M[:3, :3].T + M[:3, 3]); I += [b.index] * 4
            u = UV[(b.name, i)][f]; u0, v0, us, vs = *u['uv'], *u['uv_size']; T.append(np.array([(u0 + us, v0), (u0, v0), (u0, v0 + vs), (u0 + us, v0 + vs)]) / 1024)
P = np.concatenate(P); I = np.array(I); T = np.concatenate(T)
D = np.fromfile(binf, '>f4').reshape(len(J), len(P), 5); REG = {a['name']: a for a in anims.REG}; cache = {}
uverr = np.abs(D[0, :, 3:] - T).max(); worst = []
for j, d in zip(J, D):
    if j['anim'] is None: W = m.fk()[None]
    else:
        n = j['anim'].split('.')[-1]; a = REG[n]
        if n not in cache:
            N = int(round(a['length'] * bake.FPS)); t = np.linspace(0, a['length'], N + 1); r = rg.solve(a['fn'](t), t, a['loop'] == 'loop', ground=a['ground'])
            if a['only']:
                for b in m.bones:
                    if not a['only'](b.name): r[0][:, b.index] = rg.rest[b.index]; r[1][:, b.index] = 0; r[2][:, b.index] = 1
            cache = {n: (t, r)}
        t, r = cache[n]; k = min(len(t) - 2, int(j['t'] * bake.FPS)); w = j['t'] * bake.FPS - k
        W = rig.fk_batch(m, *[x[k:k + 1] * (1 - w) + x[k + 1:k + 2] * w for x in r])
    p = np.einsum('nij,nj->ni', W[0][I][:, :3, :3], P) + W[0][I][:, :3, 3]; e = np.linalg.norm(p - d[:, :3], axis=1); worst.append((e.max(), np.percentile(e, 99), e.mean(), j['anim'], j['t']))
print(f'rest pose: max vertex error {worst[0][0]:.4f} units, UV error {uverr * 1024:.5f} px'); w = sorted(worst[1:], key=lambda x: -x[0])
print(f'{len(w)} animated poses: mean error {np.mean([x[2] for x in w]):.2f} units, 99th percentile {np.max([x[1] for x in w]):.2f}, worst vertex {w[0][0]:.2f} units ({w[0][0] / 16:.2f} blocks) in {w[0][3]} @{w[0][4]}s')
by = {}
for x in w: by.setdefault(x[3].split('.')[-1], []).append(x[0])
print('largest per clip:', ', '.join(f'{k} {max(v):.1f}' for k, v in sorted(by.items(), key=lambda q: -max(q[1]))[:12]))
