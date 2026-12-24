"""usage: run_qa.py [min-depth] [filter...]"""
import sys, time
from kb import shape, qa, anims, rig, bake
from kb.core import cull_hidden
from build_anim import bake_all
t = time.time(); lim = float(sys.argv[1]) if len(sys.argv) > 1 else 6
m = shape.build(); cull_hidden(m); q = qa.Checker(m); rg = rig.Rig(m); bad = 0
G = {a['name']: a['ground'] for a in anims.REG}
for r in bake_all(m, sys.argv[2:], dense=True):
    res, low, C, R = q.run(bake.play(rg, r, r['dense'][0]), r['floor'])
    L = [f"   {k:13s} {v[0]:5.1f}u @{v[1]:.2f}s ({v[4]*100:.0f}% of clip)  {v[2]}  x  {v[3]}" for k, v in res.items() if v[0] > lim]
    if low[0] < -2.5: L.append(f'   ground        {low[0]:5.1f}u @{low[1]:.2f}s  {low[2]}')
    if L: bad += len(L); print(r['name']); print('\n'.join(L))
print('issues', bad, f'{time.time()-t:.1f}s')
