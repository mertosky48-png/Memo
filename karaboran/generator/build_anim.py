"""Bake animations in parallel. usage: build_anim.py OUT [name-filter ...]"""
import sys, time, multiprocessing as mp
import numpy as np
from kb import shape, export, atlas, rig, bake, anims
from kb.core import cull_hidden
M = RG = None
def job(k):
    a = anims.REG[k]; r = bake.bake(RG, a['name'], a['fn'], a['length'], a['loop'], a['timeline'], a['only'], a['ground'], a['detail'])
    r['k'] = k; return r
def bake_all(model, filt=(), procs=4, dense=False):
    global M, RG
    M = model; RG = rig.Rig(model); RG.reach = bake.reach(model, RG.W0)
    ks = [k for k, a in enumerate(anims.REG) if not filt or any(f in a['name'] for f in filt)]
    order = sorted(ks, key=lambda k: -anims.REG[k]['length'])
    if len(ks) > 1 and procs > 1:
        job(order[-1])                                  # warm the numba cache before forking
        with mp.get_context('fork').Pool(procs) as p: out = p.map(job, order, chunksize=1)
    else: out = [job(k) for k in order]
    out.sort(key=lambda r: r['k'])
    if not dense:
        for r in out: r.pop('dense'); r.pop('floor')
    return out
if __name__ == '__main__':
    out = sys.argv[1]; t = time.time(); m = shape.build(); cull_hidden(m)
    res = bake_all(m, sys.argv[2:])
    export.dump_anim(export.anim_json(res), out + '/karaboran.animation.json')
    nk = lambda r: sum(len(c) for b in r['bones'].values() for c in b.values())
    for r in res: print(f"{r['name']:28s} {r['length']:5.2f}s {r['loop']:5s} bones {len(r['bones']):3d} keys {nk(r):5d} loop-gap {r['gap']:.3f}")
    print('total', len(res), 'keys', sum(nk(r) for r in res), f'{time.time()-t:.1f}s')
