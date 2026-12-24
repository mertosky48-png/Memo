"""usage: dev_sheet.py OUT file.jpg cols WxH yaw,pitch,dist[,ty,tz] anim:t0,t1,... [anim:...]"""
import sys
from dev_paint import job
out, f, cols, wh, cam = sys.argv[1:6]; w, h = map(int, wh.split('x')); c = [float(x) for x in cam.split(',')] + [260, 40]
cells = []
for a in sys.argv[6:]:
    n, ts = a.split(':'); v = c
    if '@' in n: n, vv = n.split('@'); v = [float(x) for x in vv.split(',')] + c[3:]
    for t in ts.split(','):
        cells.append(dict(anim='animation.karaboran.' + n if n != 'rest' else None, t=float(t), yaw=v[0], pitch=v[1], dist=v[2], target=[0, v[3], v[4]], bg='#9aa6ba', label=f'{n} {t}', grid=True, gridSize=1600))
job(out, [dict(out=f'{out}/{f}', jpg=True, w=w, h=h, cols=int(cols), cells=cells, ss=2)], anim=out + '/karaboran.animation.json')
