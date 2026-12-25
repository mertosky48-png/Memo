"""Numbers behind the review findings, from the exported keyframes."""
import numpy as np
from kb import shape, rig, bake, anims, qa
from kb.core import cull_hidden
from build_anim import bake_all
m = shape.build(); cull_hidden(m); rg = rig.Rig(m); R = {r['name']: r for r in bake_all(m, ['death', 'twin_tail', 'wake_up', 'landing', 'flight', 'triple_storm', 'ultimate', 'beam_center_fire', 'sleep'], dense=True)}
def W(n, t): return rig.fk_batch(m, *bake.play(rg, R[n], np.atleast_1d(np.asarray(t, float)))[1:])
def P(w, b, off): b = m[b]; return (w[:, b.index, :3, :3] @ (b.pivot + np.array(off, float)) + w[:, b.index, :3, 3])
w = W('death', 9.0); print('death wing tips (blocks up): R %.1f L %.1f' % (P(w, 'Right_Wing_Finger_1C', (60, 0, 15))[0, 1] / 16, P(w, 'Left_Wing_Finger_1C', (-60, 0, 15))[0, 1] / 16))
w = W('twin_tail_strike', [1.52, 1.98]); print('tail tips at tail_hit: R %.1f  L %.1f blocks up' % (min(P(w, 'Right_Tail_Tip', q)[0, 1] for q in ((0, 36, 40), (0, 84, 36), (0, 98, 22), (0, 0, 10))) / 16, P(w, 'Left_Tail_Tip', (0, 0, 60))[1, 1] / 16))
for n in ('wake_up', 'death', 'sleep'):
    t, r, p, s = bake.play(rg, R[n], R[n]['dense'][0]); w = rig.fk_batch(m, r, p, s)[:, :, :3, :3]; out = []
    for side in rig.NECKS:
        ch = [m['Chest']] + [m[f'{side}_Neck_{k:02d}'] for k in range(1, 13)] + [m[f'{side}_Head']]
        for a, b in zip(ch[1:-1], ch[2:]):
            z = -w[:, a.index, :, 2]; z2 = -w[:, b.index, :, 2]; ang = np.degrees(np.arccos(np.clip((z * z2).sum(1), -1, 1))); out.append((ang.max(), b.name, t[ang.argmax()]))
    out.sort(reverse=True); print(n, 'sharpest neck joints', [(round(a), b, round(c, 2)) for a, b, c in out[:4]])
a, b = W('flight', 0.0), W('landing', 0.0); print('flight -> landing start: worst joint gap %.1f blocks' % (np.abs(np.linalg.norm(np.array([P(a, x.name, (0, 0, 0))[0] - P(b, x.name, (0, 0, 0))[0] for x in m.bones]), axis=1)).max() / 16))
for n, t in (('triple_storm_beam', 3.5), ('ultimate_heart_of_the_storm', 11.0), ('storm_beam_center_fire', 0.5)):
    w = W(n, t); o = []
    for s in ('center', 'left', 'right'):
        f = m[f'{s}_mouth_fx'].index; hd = m[f'{s.capitalize()}_Head'].index; d = -w[0, hd, :3, 2]; h = P(w, f'{s}_mouth_fx', (0, 0, 0))[0, 1] / 16; o.append(f'{s} {np.degrees(np.arcsin(d[1])):.0f}deg from {h:.0f} blocks')
    print(n, '; '.join(o))
