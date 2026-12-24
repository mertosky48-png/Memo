"""Geometry + texture preview. usage: dev_paint.py OUT [views]"""
import sys, json, time, subprocess
import numpy as np
from kb import shape, export, atlas, paint
from kb.core import cull_hidden
def build(out):
    t = time.time(); m = shape.build(); cull_hidden(m); isl, s, u = atlas.pack(m); t1 = time.time()
    p = paint.Painter(m, isl, s).run(); t2 = time.time()
    for k, im in p.images().items(): im.save(f'{out}/karaboran{k}.png')
    export.dump_geo(export.geo_json(m), out + '/karaboran.geo.json')
    print(f'cubes {sum(1 for _ in m.boxes)} islands {len(isl)} px/unit {s:.2f} fill {u:.2f}  model {t1-t:.1f}s paint {t2-t1:.1f}s')
    return m
def job(out, sheets, anim=None):
    j = dict(geo=out + '/karaboran.geo.json', base=out + '/karaboran.png', emissive=out + '/karaboran_emissive.png', charge=out + '/karaboran_charge_emissive.png', wing=out + '/karaboran_wing_emissive.png', sheets=sheets)
    if anim: j['anim'] = anim
    json.dump(j, open(out + '/job.json', 'w')); subprocess.run(['node', 'preview/render.cjs', out + '/job.json'], check=True)
if __name__ == '__main__':
    out = sys.argv[1]; build(out)
    G = dict(bg='#8f9bb0', grid=False)
    A = [dict(yaw=24, pitch=8, dist=1500, target=[0, 330, -80], label='bust'), dict(yaw=-38, pitch=6, dist=1700, target=[0, 280, 0], label='left 3/4'),
         dict(yaw=26, pitch=8, dist=520, target=[0, 505, -340], label='TAC'), dict(yaw=38, pitch=6, dist=520, target=[125, 385, -350], label='CEKIC')]
    B = [dict(yaw=-42, pitch=6, dist=560, target=[-120, 440, -340], label='FISILTI'), dict(yaw=0, pitch=2, dist=800, target=[0, 290, -150], label='chest'),
         dict(yaw=150, pitch=24, dist=1500, target=[0, 300, 60], label='back'), dict(yaw=8, pitch=75, dist=2300, target=[60, 270, 60], label='top')]
    C = [dict(yaw=24, pitch=8, dist=1500, target=[0, 330, -80], glow=[1, 1, 1], bg='#141826', label='charged'), dict(yaw=8, pitch=70, dist=2200, target=[60, 270, 60], glow=[1, 0, 1], bg='#141826', label='wing glow')]
    for v in A + B: v.update(G)
    for v in C: v.update(grid=False)
    job(out, [dict(out=out + '/a.jpg', jpg=True, w=960, h=760, cols=2, cells=A), dict(out=out + '/b.jpg', jpg=True, w=960, h=760, cols=2, cells=B), dict(out=out + '/c.jpg', jpg=True, w=960, h=760, cols=2, cells=C)])
