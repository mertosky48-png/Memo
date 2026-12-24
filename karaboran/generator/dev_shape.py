"""Quick look at the geometry with flat colours (no atlas)."""
import sys, json, time, subprocess, os
import numpy as np
from PIL import Image
from kb import shape, export
from kb.core import cull_hidden
PAL = dict(scale='#2b3350', plate='#4a5674', belly='#8c93a8', neck='#252b45', headscale='#2d3654', headplate='#566486', horn='#2a2c38', spire='#3d4152',
           tooth='#d9d0b8', claw='#17181f', mouth='#4a1f5e', tongue='#6b2f7a', eye='#7ff4ff', crystal='#66e8ff', geode='#1b1638', mane='#6f7d96', fin='#4c3a9a',
           membrane='#3b2a78', bone='#333a56', crest='#46507a')
def main(out, sheets):
    t = time.time(); m = shape.build(); n = cull_hidden(m)
    im = Image.new('RGBA', (1024, 1024)); cell = {}
    for i, (k, c) in enumerate(PAL.items()):
        x, y = (i % 8) * 16, (i // 8) * 16; cell[k] = (x + 4, y + 4, x + 12, y + 12); im.paste(c, (x, y, x + 16, y + 16))
    for b in m.boxes:
        for f in b.faces: b.uv[f] = cell[b.mat]
    im.save(out + '/pal.png'); export.dump_geo(export.geo_json(m), out + '/s.geo.json')
    W = m.fk(); C, I, B = m.box_corners(W); P = C.reshape(-1, 3)
    nb = sum(1 for _ in m.boxes); nf = sum(len(b.faces) for b in m.boxes)
    print(f'bones {len(m.bones)} cubes {nb} faces {nf} culled {n}  build {time.time()-t:.1f}s'); print('min', P.min(0).round(1), 'max', P.max(0).round(1), 'size in blocks', ((P.max(0) - P.min(0)) / 16).round(1))
    job = dict(geo=out + '/s.geo.json', base=out + '/pal.png', sheets=sheets); json.dump(job, open(out + '/job.json', 'w'))
    subprocess.run(['node', 'preview/render.cjs', out + '/job.json'], check=True)
if __name__ == '__main__':
    out = sys.argv[1]
    V = [dict(yaw=0, pitch=6, label='front'), dict(yaw=90, pitch=4, label='right side'), dict(yaw=35, pitch=14, label='3/4'), dict(yaw=180, pitch=15, label='back'), dict(yaw=0, pitch=89, label='top'), dict(yaw=-40, pitch=-6, label='3/4 low')]
    for v in V: v.update(dist=3100, target=[0, 270, 60])
    main(out, [dict(out=out + '/shape.jpg', jpg=True, w=760, h=560, cols=3, cells=V)])
