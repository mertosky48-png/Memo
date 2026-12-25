"""Largest separation between neighbouring wing sheets along their shared edges, from the exported keyframes, wings open only."""
import sys, numpy as np
from kb import shape, rig, bake, anims
from kb.core import cull_hidden
from build_anim import bake_all
m = shape.build(); cull_hidden(m); rg = rig.Rig(m); N = m.wing_nodes; f = N['fingers']
FU = shape.Frame((20, 0), -22); FF = FU.child((118, 0), 50); FH = FF.child((148, 0), -25)
fr = {'Upper': FU, 'Forearm': FF}
for i, (off, yaw, la, lb) in enumerate(shape.FINGERS): fr[f'Finger_{i+1}A'] = FH.child((off[0], off[2]), yaw); fr[f'Finger_{i+1}B'] = fr[f'Finger_{i+1}A'].child((la, 0), shape.BEND_B[i])
edge = {}                                                                  # bones whose frame equals a parent's frame
for s in range(3): edge[f'Membrane_{s+1}A'] = f'Finger_{s+1}A'; edge[f'Membrane_{s+1}F'] = f'Finger_{s+1}B'; edge[f'Membrane_{s+1}R'] = f'Finger_{s+2}B'
edge['Membrane_Arm'] = 'Forearm'; edge['Membrane_Body'] = 'Upper'
def pt(bone, q, W):
    b = m['Right_Wing_' + bone]; F = fr.get(bone) or fr.get(edge.get(bone, '')) or m.edge_frames[bone]; l = F.loc(q); p = b.pivot + np.array((l[0], 0, l[1])); w = W[:, b.index]; return np.einsum('tij,j->ti', w[:, :3, :3], p) + w[:, :3, 3]
mid = lambda s: shape.scallop(f[s][2], f[s+1][2], N['H'], (34, 32, 28)[s])[4]
P = [('elbow mid', 'Membrane_Body', 'Membrane_Arm', N['E1']), ('elbow tip', 'Membrane_Body_Edge', 'Membrane_Arm_Edge', N['E2']), ('finger4 mid', 'Membrane_Arm', 'Finger_4A', f[3][0] + (f[3][1] - f[3][0]) * .9), ('finger4 tip', 'Membrane_Arm_Edge', 'Finger_4B', f[3][2])]
P += [(f'sector{s+1} mid', f'Membrane_{s+1}F', f'Membrane_{s+1}R', (f[s][1] + f[s+1][1]) / 2) for s in range(3)] + [(f'sector{s+1} edge', f'Membrane_{s+1}F', f'Membrane_{s+1}R', mid(s)) for s in range(3)]
if __name__ == '__main__':
    tot = {}
    for r in bake_all(m, sys.argv[1:], dense=True):
        t = r['dense'][0]; W = rig.fk_batch(m, *bake.play(rg, r, t)[1:]); o = np.abs(np.degrees(np.unwrap(np.radians(bake.play(rg, r, t)[1][:, m['Right_Wing_Forearm'].index, 1]))) - 50) < 40
        if not o.any() or len(r['bones']) < 30: continue
        q = {n: np.linalg.norm(pt(a, x, W) - pt(b, x, W), axis=1)[o].max() for n, a, b, x in P}
        for k, v in q.items(): tot[k] = max(tot.get(k, (0, ''))[0:2], (v, r['name']))
        if max(q.values()) > 14: print(f"{r['name']:28s}", ' '.join(f'{k} {v:.0f}' for k, v in q.items() if v > 14))
    print('worst:', {k: (round(v[0]), v[1]) for k, v in tot.items()})
