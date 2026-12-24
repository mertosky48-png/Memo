"""Preview film of the delivered files (no added effects). usage: dev_video.py MODEL_DIR TMP OUT.mp4 [seconds-scale]"""
import sys, json, os, subprocess, math, shutil
mdir, tmp, out = sys.argv[1:4]; FPS = 24; A = 'animation.karaboran.'; SKY = ['#0c1020', '#1d2740', '#3a4a68', '#5b6c88']
L = {k: v['animation_length'] for k, v in json.load(open(f'{mdir}/karaboran.animation.json'))['animations'].items()}
# clip, start, seconds, speed, camera from (yaw, pitch, dist, x, y, z) -> to, caption, glow function
G0 = lambda t: (1, 0, 0); ramp = lambda t, a, b: max(0, min(1, (t - a) / (b - a)))
ULT = lambda t: (1, ramp(t, 3, 6) * (1 - ramp(t, 13.2, 14.8)), ramp(t, 5, 7.5) * (1 - ramp(t, 13.2, 14.8)))
SH = [('idle', 0, 5.0, 1, (-50, 4, 2300, 0, 280, 40), (50, 10, 2050, 0, 280, 20), 'KARABORAN - idle', G0), ('idle', 1.0, 2.2, 1, (18, 6, 640, 0, 480, -330), (34, 6, 600, 0, 480, -330), 'TAC - lider', G0), ('idle', 2.7, 2.2, 1, (50, 4, 640, 135, 370, -330), (34, 6, 600, 135, 370, -330), 'CEKIC - saldirgan', G0), ('idle', 0.9, 2.4, 1, (-52, 6, 660, -130, 425, -320), (-36, 6, 620, -130, 425, -320), 'FISILTI - merakli', G0),
      ('walk', 0, 4.5, 1, (75, 5, 2000, 0, 250, 20), (40, 5, 1900, 0, 250, 0), 'walk', G0), ('triple_bite', 0, 3.5, 1, (42, 6, 1750, 0, 260, -120), (28, 6, 1750, 0, 260, -120), 'triple_bite', G0), ('alpha_roar', 0, 6.4, 1, (12, 2, 2500, 0, 310, 0), (36, -1, 2700, 0, 350, 0), 'alpha_roar', lambda t: (1, .8 * ramp(t, .6, 2) * (1 - ramp(t, 5.2, 6.4)), 0)),
      ('takeoff', 0, 4.2, 1, (52, 4, 2700, 0, 300, 0), (62, 6, 2900, 0, 300, 0), 'takeoff', G0), ('flight', 0, 5.0, 1, (120, 26, 2800, 0, 230, 40), (62, 14, 2700, 0, 230, 0), 'flight', G0), ('aerial_destruction', 1.4, 4.4, 1, (70, 6, 2700, 0, 260, 0), (52, 6, 2500, 0, 230, 0), 'aerial_destruction', lambda t: (1, ramp(t, 1.9, 2.7) * (1 - ramp(t, 4, 5.4)), ramp(t, 1.9, 2.7) * (1 - ramp(t, 4, 5.4)))),
      ('twin_tail_strike', 0, 3.4, 1, (158, 18, 2300, 0, 190, 150), (146, 18, 2300, 0, 190, 150), 'twin_tail_strike', G0), ('triple_storm_beam', 0, 6.4, 1, (34, 4, 2300, 0, 270, -60), (18, 3, 2300, 0, 270, -60), 'triple_storm_beam (isin efekti modda eklenecek)', lambda t: (1, ramp(t, .2, 2) * (1 - ramp(t, 5.4, 6.4)), 0)), ('ultimate_heart_of_the_storm', 0, 15.0, 1, (34, 3, 2450, 0, 270, 0), (-24, 0, 2850, 0, 340, 0), 'ultimate_heart_of_the_storm', ULT)]
F = []
for n, t0, sec, sp, a, b, cap, g in SH:
    N = int(sec * FPS)
    for i in range(N):
        t = t0 + i / FPS * sp; ln = L[A + n]; t = t % ln if n in ('idle', 'walk', 'flight') else min(t, ln); q = i / max(1, N - 1); q = q * q * (3 - 2 * q); c = [x + (y - x) * q for x, y in zip(a, b)]
        F.append(dict(anim=A + n, t=round(t, 4), yaw=c[0], pitch=c[1], dist=c[2], target=c[3:6], bg=SKY, glow=list(g(t)), beauty=0.55, light=[.45, 1, -.75], fog=['#3a4a68', 2600, 5600], gridSize=3200, grid=n not in ('flight',), label=cap))
fr = tmp + '/frames'; shutil.rmtree(fr, ignore_errors=True); os.makedirs(fr)
J = dict(geo=mdir + '/karaboran.geo.json', anim=mdir + '/karaboran.animation.json', base=mdir + '/karaboran.png', emissive=mdir + '/karaboran_emissive.png', charge=mdir + '/karaboran_charge_emissive.png', wing=mdir + '/karaboran_wing_emissive.png', out=fr, w=1280, h=720, ss=1.5, font=20, frames=F)
json.dump(J, open(tmp + '/video.json', 'w')); P = [subprocess.Popen(['node', 'preview/video.cjs', tmp + '/video.json', str(k), '4']) for k in range(4)]
assert all(p.wait() == 0 for p in P)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', fr + '/f%05d.jpg', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'veryfast', '-movflags', '+faststart', out], check=True); print(len(F), 'frames', len(F) / FPS, 's', os.path.getsize(out) // 1024, 'KB')
