"""Karaboran - geometry and bone hierarchy (original creature design).

A storm titan: hunched biped with obsidian armour over a storm-core chest, a broken ring of
lightning-conductor spires on its back, a thundercloud mane, three different skulls and a tail
that forks into a scythe and a conductor fork.
"""
import math
import numpy as np
from .core import Model, euler, to_euler

NECK_N = 12
NECK_L = 21.0
TAIL_N = 16
TAIL_L = 21.0
SIDES = ('Right', 'Left')

# World-space pitch (deg above horizon) and yaw (+ = creature's left) of every neck bone at rest.
NECK_REST = {
    'Center': dict(base=(0, 20, -98),
                   pitch=[30, 42, 54, 63, 67, 65, 57, 45, 31, 17, 6, 0],
                   yaw=[0] * 12, head=(-9, 0, 0)),
    'Right': dict(base=(41, 2, -90),
                  pitch=[6, 18, 33, 46, 53, 50, 39, 25, 10, -3, -11, -15],
                  yaw=[-66, -64, -60, -54, -45, -35, -25, -16, -9, -4, -1, 0], head=(-12, 0, 0)),
    'Left': dict(base=(-41, 2, -90),
                 pitch=[10, 24, 41, 57, 66, 65, 55, 40, 24, 10, 1, -4],
                 yaw=[68, 66, 62, 56, 48, 39, 30, 21, 14, 8, 4, 2], head=(-8, 5, 9)),
}
# Pitch below the horizon for the shared tail root and for both forked tails at rest.
TAIL_ROOT_REST = [13, 22, 29]
TAIL_REST = [33, 34, 33, 30, 26, 21, 16, 11, 6, 1, -4, -8, -12, -16, -21, -26]


def lerp(a, b, t):
    return a + (b - a) * t


def build():
    m = Model('karaboran')
    root = m.bone('Root')
    body = m.bone('Body', root, (0, 205, 20))
    hips = m.bone('Hips', body)
    spine = m.bone('Spine', body, (0, 8, -26), (24, 0, 0))
    chest = m.bone('Chest', spine, (0, 0, -72), (14, 0, 0))
    torso(m, hips, spine, chest)
    core(m, chest)
    spires(m, hips, spine, chest)
    mane(m, chest)
    for n in ('Center', 'Left', 'Right'):
        neck(m, chest, n)
    leg(m, hips)
    m.mirror_tree('Right_Thigh', 'Right', 'Left', hips)
    wing(m, chest)
    m.mirror_tree('Right_Wing_Root', 'Right', 'Left', chest)
    tails(m, hips)
    hip_sails(m, hips)
    m.bone('ground_impact_fx', root, (0, 0, -10))
    return m


# ------------------------------------------------------------------------------- torso
def torso(m, hips, spine, chest):
    h = hips
    h.box('pelvis_core', (-40, -38, -36), (40, 30, 54), 'scale')
    h.box('pelvis_top', (-29, 22, -36), (29, 40, 58), 'scale', rot=(6, 0, 0))
    h.box('hip_muscle_r', (24, -32, -38), (55, 25, 36), 'scale', sym=True, rot=(0, 0, 9))
    h.box('rump_r', (6, -32, 28), (40, 20, 74), 'scale', sym=True, rot=(12, -12, 5))
    h.box('hip_plate_1_r', (45, 6, -30), (57, 36, 6), 'plate', sym=True, rot=(8, 8, 24), uvkey='hipplA')
    h.box('hip_plate_2_r', (43, 2, 0), (54, 32, 36), 'plate', sym=True, rot=(14, -6, 22), uvkey='hipplB')
    h.box('pelvis_belly', (-25, -49, -36), (25, -30, 38), 'belly', rot=(-6, 0, 0))
    for i, z in enumerate((-22, 6, 34)):
        w = (24, 21, 18)[i]
        h.box(f'back_scute_{i + 5}', (-w, 35, z - 14), (w, 46, z + 18), 'plate', rot=(10, 0, 0), uvkey=f'bscute{i}')

    s = spine
    s.box('abdomen_core', (-37, -40, -76), (37, 36, 16), 'scale')
    s.box('abdomen_top', (-28, 28, -74), (28, 46, 12), 'scale', rot=(-4, 0, 0))
    s.box('abdomen_side_r', (26, -29, -72), (47, 26, 10), 'scale', sym=True, rot=(0, -4, 8))
    for i, z in enumerate((-8, -32, -56)):
        s.box(f'belly_band_{i + 1}', (-26 - i * 2, -48, z - 13), (26 + i * 2, -35, z + 13), 'belly', rot=(6, 0, 0), uvkey=f'belly{i}')
        s.box(f'flank_plate_{i + 1}_r', (42, -20, z - 14), (52, 24, z + 11), 'plate', sym=True, rot=(3, 9, 13), uvkey=f'flank{i}')
    for i, z in enumerate((-8, -44)):
        s.box(f'back_scute_{i + 3}', (-27, 40, z - 17), (27, 52, z + 20), 'plate', rot=(11, 0, 0), uvkey=f'bscuteB{i}')

    c = chest
    c.box('ribcage_core', (-46, -47, -92), (46, 44, 16), 'scale')
    c.box('hump', (-37, 36, -88), (37, 60, 16), 'scale', rot=(-3, 0, 0))
    c.box('hump_top', (-27, 54, -72), (27, 72, 6), 'scale', rot=(-7, 0, 0))
    c.box('ribcage_side_r', (35, -40, -84), (62, 36, 6), 'scale', sym=True, rot=(0, -7, 8))
    c.box('pectoral_r', (7, -56, -104), (54, -4, -40), 'scale', sym=True, rot=(-8, -10, 10))
    # breastplate: overlapping scutes laid out on the tilted front face of the pectorals
    pr, pp = euler((-8, -10, 10)), np.array((30.5, -30, -72.0))
    for col, (x, turn, w0) in enumerate(((31, -5, 24), (50, -30, 22))):
        for row in range(3):
            q = np.array((x - row * 1.5, -13 - row * 17.5, -106.5 + col * 4.5 + row * 0.8))
            c.cbox(f'breast_scute_{col * 3 + row + 1}_r', pp + pr @ (q - pp), (w0 - row * 1.5, 22, 7), 'plate', sym=True,
                   rot=to_euler(pr @ euler((11, turn, 0))), uvkey=f'breast{col}{row}')
    c.box('pectoral_under_r', (15, -61, -98), (50, -46, -60), 'plate', sym=True, rot=(-6, -12, 12))
    c.box('sternum', (-18, -63, -66), (18, -45, 10), 'belly', rot=(3, 0, 0))
    for i, z in enumerate((-4, -31, -58)):
        c.box(f'rib_plate_{i + 1}_r', (56, -30 + i * 3, z - 15), (68, 22 + i * 3, z + 12), 'plate', sym=True, rot=(4, 9, 14), uvkey=f'rib{i}')
    for i, z in enumerate((-2, -42)):
        c.box(f'back_scute_{i + 1}', (-29, 66 - i * 3, z - 20), (29, 79 - i * 3, z + 22), 'plate', rot=(9 - i * 16, 0, 0), uvkey=f'bscuteC{i}')
    # collar: the armoured yoke the three necks grow out of
    c.box('collar_center', (-28, 6, -110), (28, 47, -80), 'scale', rot=(-14, 0, 0))
    c.box('collar_r', (18, -24, -106), (62, 28, -68), 'scale', sym=True, rot=(-6, -28, 4))
    c.box('collar_plate_r', (24, 24, -102), (56, 40, -58), 'plate', sym=True, rot=(-10, -22, -26))


def core(m, chest):
    """Storm core: a cracked geode between the pectorals, framed by shutters that can open."""
    k = m.bone('Storm_Core', chest, (0, -37, -101), (-30, 0, 0))
    k.box('geode_bed', (-17, -20, -4), (17, 20, 12), 'geode')
    pts = [((0, 2, -8), (15, 23, 15), (0, 0, 45)), ((-9, 11, -5), (9, 13, 11), (12, 0, 20)),
           ((9, 12, -5), (9, 13, 11), (12, 0, -24)), ((-9, -10, -5), (10, 12, 11), (-14, 0, -28)),
           ((9, -11, -5), (10, 12, 11), (-14, 0, 30))]
    for i, (p, s, r) in enumerate(pts):
        k.cbox(f'core_crystal_{i + 1}', p, s, 'crystal', rot=r)
    k.box('core_brow', (-20, 17, -14), (20, 27, 8), 'plate', rot=(18, 0, 0))
    k.box('core_chin', (-15, -28, -12), (15, -18, 8), 'plate', rot=(-18, 0, 0))
    for s, sx in (('Right', 1), ('Left', -1)):
        b = m.bone(f'Storm_Core_Shutter_{s}', k, (20 * sx, 0, 2), (0, 0, 0))
        for i, y in enumerate((12, 0, -12)):
            w = (15, 18, 14)[i]
            lo, hi = sorted((0, -w * sx))
            x = b.box(f'shutter_{i + 1}', (lo, y - 5, -13), (hi, y + 5, -3), 'plate', rot=(0, 16 * sx, -14 * sx * (1 - i)),
                      piv=(0, y, 0), uvkey=f'shutter{i}')
            if sx < 0: x.flip = True
        x = b.box('shutter_frame', *((-4, -22, -10), (8, 22, 10)) if sx > 0 else ((-8, -22, -10), (4, 22, 10)), 'plate',
                  rot=(0, 14 * sx, 0), uvkey='shutterframe')
        if sx < 0: x.flip = True
    m.bone('chest_fx', k, (0, 0, -20))


def spires(m, hips, spine, chest):
    """Broken storm ring: pairs of curved conductor spires arching over the back."""
    specs = [('Spire_1', chest, (24, 60, -40), 0.92, 6), ('Spire_2', chest, (25, 60, -4), 1.0, 17),
             ('Spire_3', spine, (24, 42, -26), 0.86, 29), ('Spire_4', hips, (22, 38, -14), 0.62, 41),
             ('Spire_5', hips, (18, 36, 28), 0.42, 52)]
    ppitch = {'Chest': 38, 'Spine': 24, 'Hips': 0}        # parent pitch is removed, spires stand radially
    for name, par, off, k, lean in specs:
        b = m.bone(f'Right_{name}', par, off, (lean - ppitch[par.name], 0, 0))
        P = np.array([(-4, -10, 0), (12, 24, 0), (23, 64, 3), (26, 110, 9), (17, 154, 17), (-3, 186, 24)], float) * k
        W = np.array([21, 18, 14.5, 11, 7.6, 2.6]) * (0.55 + 0.45 * k)
        b.curve('spire', P, W, 'spire', depths=W * 1.4, over=1.8, uvkey=f'{name}', roll=0)
        b.box('spire_socket', (-13 * k - 4, -10, -15 * k - 3), (15 * k + 2, 9, 15 * k + 3), 'plate', rot=(0, 0, -24))
        q = P[2]                                          # side prong, like a frayed lightning rod
        b.curve('prong', [q + (-1, 0, 5 * k), q + np.array((2, 18, 24)) * k, q + np.array((-3, 44, 36)) * k],
                np.array([8.6, 5.8, 2]) * (0.5 + 0.5 * k), 'spire', uvkey=f'{name}_p')
    for name, *_ in specs:
        m.mirror_tree(f'Right_{name}', 'Right', 'Left')
    m.bone('storm_origin_fx', chest, (0, 150, 10))


def mane(m, chest):
    """Thundercloud mane: alpha-cut quill sheets on three bones so it can bristle."""
    def tuft(b, i, a, tilt, w, h, rad, z, at):
        s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
        p = np.array((rad[0] * s, 4 + rad[1] * c, z)) - at
        b.box(f'mane_{i + 1}', (p[0] - w / 2, p[1], p[2]), (p[0] + w / 2, p[1] + h, p[2]), 'mane', rot=(tilt * 0.42, 0, -a), piv=p, faces='n',
              uvkey=f'mane{i % 3}', dens=0.9)
    at = np.array((0, 40, -70.0)); top = m.bone('Mane_Top', chest, at)
    rows = [(0, 58, 60, 84, -52), (26, 60, 58, 82, -52), (-26, 60, 58, 82, -52), (13, 40, 54, 66, -72), (-13, 40, 54, 66, -72), (38, 42, 50, 62, -72), (-38, 42, 50, 62, -72)]
    for i, (a, tl, w, h, z) in enumerate(rows): tuft(top, i, a, tl, w, h, (50, 44), z, at)
    at = np.array((52, 4, -66.0)); sd = m.bone('Right_Mane', chest, at)
    rows = [(52, 60, 58, 82, -50), (78, 60, 58, 78, -50), (104, 58, 54, 72, -52), (130, 56, 48, 62, -56), (64, 40, 50, 60, -70), (91, 40, 50, 58, -72), (118, 38, 46, 52, -74), (146, 38, 40, 46, -76)]
    for i, (a, tl, w, h, z) in enumerate(rows): tuft(sd, i, a, tl, w, h, (58, 50), z, at)
    m.mirror_tree('Right_Mane', 'Right', 'Left')


# ------------------------------------------------------------------------------- necks
def neck(m, chest, side):
    R = NECK_REST[side]
    thick = {'Center': 1.0, 'Right': 1.06, 'Left': 0.9}[side]
    W = euler((38, 0, 0))                                 # chest world orientation at rest
    parent, off = chest, R['base']
    for k in range(NECK_N):
        wr = euler((R['pitch'][k], R['yaw'][k], 0)) if False else euler((0, R['yaw'][k], 0)) @ euler((R['pitch'][k], 0, 0))
        b = m.bone(f'{side}_Neck_{k + 1:02d}', parent, off, np.round(to_euler(W.T @ wr), 3))
        W = wr
        t = k / (NECK_N - 1)
        w, h = lerp(47, 30, t ** 0.8) * thick, lerp(48, 31, t ** 0.8) * thick
        L = NECK_L
        b.box('neck_core', (-w / 2, -h / 2, -L - 6), (w / 2, h / 2 - 3, 7), 'neck', faces='newud', uvkey=f'ncore{k}', dens=1.0, meta={'k': k})
        b.box('neck_dorsal', (-w * 0.33, h / 2 - 6, -L + 1), (w * 0.33, h / 2 + 4, 6), 'plate', rot=(8, 0, 0), uvkey=f'ndors{k // 2}')
        b.box('neck_side_r', (w / 2 - 4, -h * 0.13, -L + 2), (w / 2 + 3.4, h * 0.36, 4), 'plate', sym=True, rot=(0, 7, 13), uvkey=f'nside{k // 2}')
        b.box('neck_belly', (-w * 0.35, -h / 2 - 4, -L + 2), (w * 0.35, -h / 2 + 5, 3), 'belly', rot=(-7, 0, 0), uvkey=f'nbelly{k // 2}')
        top = h / 2 + 2
        if side == 'Center':                                # tall leaning blades
            s = lerp(1.25, 0.62, t) * (1.15 if k % 2 else 1.0)
            b.curve('neck_blade', [(0, top - 3, -10), (0, top + 15 * s, -4), (0, top + 25 * s, 8)], [5.2 * s, 3.6 * s, 1.4], 'spire',
                    depths=[15 * s, 10 * s, 2.6], over=1, uvkey=f'nblade{k // 3}')
        elif side == 'Right':                               # twin stub thorns
            s = lerp(1.1, 0.7, t)
            for sx in (1, -1):
                r = b.curve('neck_thorn_' + ('r' if sx > 0 else 'l'), [(6.5 * sx, top - 4, -11), (10.5 * sx, top + 9 * s, -5), (12 * sx, top + 17 * s, 4)],
                            [8 * s, 5.4 * s, 1.8], 'spire', over=0.8, uvkey=f'nthorn{k // 4}')
        else:                                               # flexible sail between thin spines
            s = lerp(0.95, 1.12, math.sin(t * math.pi)) if k < 11 else 0.6
            b.curve('neck_spine', [(0, top - 3, -8), (0, top + 15 * s, 1), (0, top + 25 * s, 11)], [3.8, 2.8, 1.4], 'spire', over=0.6, uvkey=f'nspine{k // 4}')
            b.box('neck_sail', (0, top - 2, -21), (0, top + 20 * s, 9), 'fin', rot=(-10, 0, 0), faces='e', uvkey=f'nsail{k % 3}')
        if k == 5: m.bone(f'{side.lower()}_neck_fx', b, (0, 0, -L / 2))
        parent, off = b, (0, 0, -L)
    hp, hy, hr = R['head']
    wr = euler((0, hy, 0)) @ euler((hp, 0, 0)) @ euler((0, 0, hr))
    hd = m.bone(f'{side}_Head', parent, off, np.round(to_euler(W.T @ wr), 3))
    {'Center': head_center, 'Right': head_right, 'Left': head_left}[side](m, hd)


def teeth(b, name, x, y, zs, length, w, down=True, sym=True, key='tooth', lean=6):
    """Row of 3D teeth; each is a wedge-like cube turned on its edge."""
    for i, z in enumerate(zs):
        L = length[i % len(length)] if isinstance(length, (list, tuple)) else length
        x0 = x[i] if isinstance(x, (list, tuple)) else x
        s = -1 if down else 1
        b.box(f'{name}_{i + 1}_r', (x0 - w / 2, min(y, y + s * L), z - w / 2), (x0 + w / 2, max(y, y + s * L), z + w / 2), 'tooth', sym=sym,
              rot=(lean * s, 45, 0), piv=(x0, y, z), uvkey=f'{key}{int(L > 7)}', faces='neswd' if down else 'neswu')


def head_center(m, b):
    """TAC - the leader: broad skull, lyre-shaped conductor crown and a tall centre blade."""
    D = 1.45
    b.box('cranium', (-22, -9, -42), (22, 23, 5), 'headscale', dens=D)
    b.box('cranium_top', (-16, 19, -46), (16, 28, 8), 'headplate', rot=(4, 0, 0), dens=D)
    b.box('cheek_r', (14, -15, -38), (28, 12, -3), 'headscale', sym=True, rot=(0, -9, 0), dens=D)
    b.box('cheek_plate_r', (25, -9, -30), (31, 12, 4), 'headplate', sym=True, rot=(6, -14, 6), dens=D)
    b.box('brow_r', (7, 14, -60), (23, 23, -22), 'headplate', sym=True, rot=(-9, -13, -12), dens=D)
    b.box('eye_r', (17.6, 5.0, -51), (25.0, 13.5, -36), 'eye', sym=True, rot=(-8, -11, 0), faces='neu', uvkey='eyeC', dens=1.8, meta={'eye': 'C'})
    b.box('snout_1', (-18, -5, -72), (18, 14, -40), 'headscale', dens=D)
    b.box('snout_2', (-14.5, -5.5, -94), (14.5, 10, -70), 'headscale', dens=D)
    b.box('snout_tip', (-11.5, -6, -106), (11.5, 7, -92), 'headplate', dens=D)
    b.box('snout_ridge', (-7, 8, -99), (7, 17, -48), 'headplate', rot=(-10, 0, 0), dens=D)
    b.box('nostril_r', (5, 5, -104), (11, 10, -94), 'headplate', sym=True, rot=(-12, -10, 0), dens=D)
    b.box('lip_r', (12, -11, -96), (18, -2, -40), 'headplate', sym=True, rot=(0, -5, 0), dens=D)
    b.box('palate', (-12, -8, -98), (12, -5, -36), 'mouth', faces='d', dens=D)
    teeth(b, 'fang', [12.2], -8, [-92], 15, 6, key='fang')
    teeth(b, 'tooth_up', [13.6, 14.2, 14.8, 15.4, 16], -10, [-82, -73, -64, -55, -46], [7, 9, 6.5, 8, 6], 4.4)
    teeth(b, 'tooth_front', [3.6], -5.5, [-104.5], 7, 4, key='tooth')
    # crown: three pairs of horns shaped like a lyre plus the centre blade
    b.curve('crown_horn_r', [(12, 22, -16), (27, 38, -2), (35, 58, 8), (31, 78, 10), (22, 92, 2), (20, 102, -10)], [13, 11, 9, 7, 4.6, 1.6],
            'horn', over=1.6, uvkey='hornA', sym=True, dens=1.2)
    b.curve('side_horn_r', [(20, 14, -10), (36, 20, 6), (50, 24, 24), (58, 34, 40)], [10.5, 8, 5.4, 1.6], 'horn', over=1.4, uvkey='hornB', sym=True, dens=1.2)
    b.curve('jaw_horn_r', [(24, -6, -8), (36, -9, 6), (45, -8, 22)], [8, 5.4, 1.5], 'horn', over=1, uvkey='hornC', sym=True, dens=1.2)
    b.curve('crest_blade', [(0, 20, -40), (0, 40, -22), (0, 60, 2), (0, 72, 26)], [6, 5, 3.6, 1.4], 'spire', depths=[30, 26, 16, 4], over=2, uvkey='crestC', dens=1.2)
    for i, (y, z, r) in enumerate(((16, 4, 34), (2, 4, 8), (-10, 0, -18))):
        b.box(f'frill_{i + 1}_r', (18, y - 7, z - 2), (44 - i * 4, y + 7, z + 3), 'headplate', sym=True, rot=(0, -34, r), piv=(18, y, z), uvkey=f'frill{i}', dens=1.2)
    j = m.bone('Center_Jaw', b, (0, -8, -14))
    j.box('jaw_ramus_r', (11, -10, -36), (21, 6, 4), 'headscale', sym=True, rot=(6, -4, 0), dens=D)
    j.box('jaw_body', (-14, -11, -82), (14, -2.4, -22), 'headscale', dens=D)
    j.box('jaw_under', (-10, -15, -78), (10, -9, -12), 'belly', rot=(-2, 0, 0), dens=D)
    j.box('jaw_tip', (-10.5, -12, -90), (10.5, -1, -78), 'headplate', rot=(-6, 0, 0), dens=D)
    j.box('jaw_plate_r', (12, -9, -78), (17, 0, -26), 'headplate', sym=True, rot=(0, -4, 0), dens=D)
    j.box('gum', (-11.5, -2.6, -84), (11.5, -1.4, -20), 'mouth', faces='u', dens=D)
    j.box('tongue_1', (-6, -2, -46), (6, 1, -14), 'tongue', dens=D)
    j.box('tongue_2', (-4.6, -2, -70), (4.6, 0.6, -44), 'tongue', rot=(4, 0, 0), dens=D)
    j.curve('chin_spike', [(0, -11, -80), (0, -22, -78), (0, -31, -70)], [8, 5, 1.6], 'horn', over=1, uvkey='chin', dens=1.2)
    teeth(j, 'fang_low', [9.5], -3, [-83], 12, 5.4, down=False, key='fang')
    teeth(j, 'tooth_low', [12, 12.5, 13, 13.6, 14], -2, [-74, -65, -56, -47, -38], [7, 8.5, 6.5, 8, 6], 4.2, down=False)
    m.bone('center_mouth_fx', b, (0, -8, -104))


def head_right(m, b):
    """CEKIC - the brute: short hammer skull, curled horns, under-bite and tusks."""
    D = 1.45
    b.box('cranium', (-25, -10, -40), (25, 26, 6), 'headscale', dens=D)
    b.box('brow_slab', (-27, 18, -56), (27, 31, -8), 'headplate', rot=(-11, 0, 0), dens=D)
    b.box('brow_edge_r', (10, 14, -60), (28, 23, -38), 'headplate', sym=True, rot=(-6, -16, -14), dens=D)
    b.box('eye_r', (20.5, 5.0, -50), (29.0, 13.0, -35), 'eye', sym=True, rot=(-10, -12, 0), faces='neu', uvkey='eyeR', dens=1.8, meta={'eye': 'R'})
    b.box('cheek_r', (17, -14, -36), (32, 14, 0), 'headscale', sym=True, rot=(0, -8, 0), dens=D)
    b.box('snout_1', (-22, -7, -68), (22, 15, -36), 'headscale', dens=D)
    b.box('snout_2', (-18, -7, -84), (18, 11, -64), 'headplate', dens=D)
    b.box('snout_top', (-13, 8, -80), (13, 20, -44), 'headplate', rot=(-8, 0, 0), dens=D)
    b.box('nostril_r', (6, 4, -88), (14, 11, -80), 'headplate', sym=True, rot=(-10, -10, 0), dens=D)
    b.box('palate', (-16, -10.5, -80), (16, -7, -32), 'mouth', faces='d', dens=D)
    b.box('lip_r', (16, -13, -84), (23, -3, -34), 'headplate', sym=True, rot=(0, -4, 0), dens=D)
    teeth(b, 'tooth_up', [16.5, 17.5, 18.5, 19.5, 20], -11, [-80, -71, -62, -53, -44], [8, 6.5, 9, 7, 6], 5)
    b.curve('nose_horn', [(0, 12, -72), (0, 30, -80), (0, 48, -80), (0, 60, -72)], [15, 11, 7, 1.8], 'horn', depths=[18, 13, 8, 2], over=1.6, uvkey='hornN', dens=1.2)
    b.curve('nose_horn_small', [(0, 16, -52), (0, 30, -52), (0, 39, -46)], [10, 7, 1.8], 'horn', over=1, uvkey='hornN2', dens=1.2)
    b.curve('ram_horn_r', [(18, 20, -10), (36, 32, 4), (52, 28, 20), (60, 10, 28), (60, -10, 22), (56, -24, 6), (52, -26, -14), (54, -18, -32)],
            [19, 18, 16.5, 14.5, 12, 9, 6, 1.8], 'horn', over=2.2, uvkey='hornR', sym=True, dens=1.2)
    b.curve('cheek_thorn_r', [(28, -4, -20), (39, -8, -14), (47, -8, -4)], [8, 5, 1.6], 'horn', over=1, uvkey='hornC', sym=True, dens=1.2)
    b.box('nape_plate_r', (4, 12, -4), (24, 24, 20), 'headplate', sym=True, rot=(16, 10, -14), dens=1.2)
    j = m.bone('Right_Jaw', b, (0, -9, -12))
    j.box('jaw_ramus_r', (14, -14, -34), (27, 7, 6), 'headscale', sym=True, rot=(6, -4, 0), dens=D)
    j.box('jaw_body', (-22, -18, -78), (22, -3, -20), 'headscale', dens=D)
    j.box('jaw_shovel', (-20, -22, -93), (20, -3, -74), 'headplate', rot=(-10, 0, 0), dens=D)
    j.box('jaw_under', (-15, -23, -74), (15, -16, -10), 'belly', dens=D)
    j.box('jaw_plate_r', (19, -16, -74), (26, 0, -22), 'headplate', sym=True, rot=(0, -4, 0), dens=D)
    j.box('gum', (-18, -3.4, -84), (18, -2.2, -18), 'mouth', faces='u', dens=D)
    j.box('tongue_1', (-8, -3, -60), (8, 1, -14), 'tongue', dens=D)
    j.curve('tusk_r', [(17, -8, -84), (25, 5, -92), (29, 20, -92), (27, 34, -84)], [10, 8.6, 6, 1.8], 'tooth', over=1.4, uvkey='tusk', sym=True, dens=1.2)
    teeth(j, 'tooth_low', [18, 19, 20, 20.6], -3, [-70, -60, -50, -40], [9, 7, 8.5, 6.5], 5, down=False)
    teeth(j, 'tooth_low_front', [6], -4, [-90], 8, 5, down=False)
    m.bone('right_mouth_fx', b, (0, -9, -88))


def head_left(m, b):
    """FISILTI - the curious one: long narrow snout, sail ears and a hollow resonator crest."""
    D = 1.45
    b.box('cranium', (-17, -8, -36), (17, 19, 5), 'headscale', dens=D)
    b.box('cranium_top', (-11, 15, -42), (11, 24, 6), 'headplate', rot=(3, 0, 0), dens=D)
    b.box('eye_r', (13.4, 3, -35), (18.8, 13, -21), 'eye', sym=True, rot=(-6, -9, 0), faces='neu', uvkey='eyeL', dens=1.8, meta={'eye': 'L'})
    b.box('eye_ridge_r', (9, 12, -40), (19.5, 18, -16), 'headplate', sym=True, rot=(-4, -8, -10), dens=D)
    b.box('cheek_r', (12, -11, -28), (20, 5, 0), 'headscale', sym=True, rot=(0, -6, 0), dens=D)
    b.box('snout_1', (-12.5, -6, -64), (12.5, 12, -34), 'headscale', rot=(0, 0, 0), dens=D)
    b.box('snout_2', (-9.5, -6, -96), (9.5, 7, -62), 'headscale', dens=D)
    b.box('snout_3', (-7.5, -7, -118), (7.5, 5, -94), 'headplate', dens=D)
    b.box('snout_hook', (-5.5, -13, -124), (5.5, 4, -115), 'headplate', rot=(8, 0, 0), dens=D)
    b.box('snout_ridge', (-4, 6, -112), (4, 13, -42), 'headplate', rot=(-6, 0, 0), dens=D)
    b.box('palate', (-7, -7.4, -116), (7, -6, -30), 'mouth', faces='d', dens=D)
    teeth(b, 'tooth_up', [6.8, 7.4, 8, 8.6, 9.2, 9.8, 10.4], -6, [-110, -100, -90, -80, -70, -60, -50], [8, 6, 7.5, 6, 7, 5.5, 5], 3.4, key='needle')
    # resonator crest (hollow tube with glowing slits)
    b.curve('crest', [(0, 16, -26), (0, 34, -8), (0, 46, 18), (0, 50, 46), (0, 46, 70)], [13.6, 12.8, 11.8, 9.8, 5.6], 'crest', depths=[17, 16, 15, 12, 6], over=2.4, uvkey='crestL', dens=1.3)
    b.curve('temple_horn_r', [(9, 17, -14), (17, 29, 2), (22, 38, 22), (21, 43, 44), (16, 45, 62)], [8, 6.8, 5.2, 3.6, 1.4], 'horn', over=1.2, uvkey='hornL', sym=True, dens=1.2)
    for s, sx in (('Right', 1), ('Left', -1)):
        e = m.bone(f'Left_Head_Ear_{s}', b, (15 * sx, 9, -4), (0, 0, 0))
        tips = [(30, 40, 26), (44, 22, 38), (46, 0, 42), (36, -18, 36)]
        for i, t in enumerate(tips):
            t = np.array(t, float) * (sx, 1, 1)
            r = e.curve(f'ear_spine_{i + 1}', [(0, 2 - i * 2, 0), t * 0.55 + (3 * sx, 0, -3), t], [4.6, 3.4, 1.4], 'horn', over=0.6, uvkey='earspine', dens=1.0)
        for i in range(3):
            a, c = np.array(tips[i], float), np.array(tips[i + 1], float)
            earfin(e, f'ear_fin_{i + 1}', a, c, sx, i)
    for sx in (1, -1):
        b.curve('feeler_' + ('r' if sx > 0 else 'l'), [(6 * sx, -2, -112), (15 * sx, -10, -112), (22 * sx, -26, -104), (25 * sx, -44, -92)], [2.6, 2.2, 1.8, 1.2], 'horn', over=0.4, uvkey='feeler')
    j = m.bone('Left_Jaw', b, (0, -7, -12))
    j.box('jaw_ramus_r', (8, -7, -28), (15, 4, 3), 'headscale', sym=True, rot=(5, -3, 0), dens=D)
    j.box('jaw_body', (-9.5, -8, -66), (9.5, -1, -18), 'headscale', dens=D)
    j.box('jaw_front', (-7, -7, -101), (7, -1, -64), 'headplate', dens=D)
    j.box('jaw_under', (-6, -11, -72), (6, -6, -12), 'belly', dens=D)
    j.box('gum', (-6.4, -1.2, -98), (6.4, -0.2, -18), 'mouth', faces='u', dens=D)
    j.box('tongue_1', (-3.4, -0.8, -72), (3.4, 1.2, -14), 'tongue', dens=D)
    teeth(j, 'tooth_low', [6, 6.6, 7.4, 8, 8.8, 9.4], -1, [-93, -83, -73, -63, -53, -43], [7.5, 6, 7, 5.5, 6.5, 5], 3.2, down=False, key='needle')
    m.bone('left_mouth_fx', b, (0, -9, -131))


def earfin(e, name, a, c, sx, i):
    """Membrane sheet between two ear spines: a plane through the origin, a and c."""
    a, c = a * (sx, 1, 1), c * (sx, 1, 1)
    ax = (a + c) / 2
    L = np.linalg.norm(ax) * 1.02
    ux = ax / np.linalg.norm(ax)
    side = a - c
    uz = side - ux * side.dot(ux)
    W = np.linalg.norm(uz); uz /= W
    uy = np.cross(uz, ux)
    R = np.stack([ux, uy, uz], 1)
    r = to_euler(R)
    x = e.box(name, (0, 0, -W * 0.56), (L, 0, W * 0.56), 'fin', rot=r, piv=(0, 0, 0), faces='u', uvkey=f'earfin{i}', dens=1.0)
    if sx < 0: x.flip = False


# ------------------------------------------------------------------------------- legs
def leg(m, hips):
    t = m.bone('Right_Thigh', hips, (51, -8, -6), (42, 0, 7))
    t.box('thigh_upper', (-28, -50, -34), (27, 27, 38), 'scale')
    t.box('thigh_mid', (-22, -86, -27), (23, -34, 25), 'scale', rot=(4, 0, 0))
    t.box('thigh_lower', (-18, -108, -20), (18, -66, 19), 'scale')
    t.box('hamstring', (-20, -72, 8), (20, -8, 46), 'scale', rot=(-11, 0, 0))
    t.box('quad', (-20, -78, -44), (20, -6, -24), 'scale', rot=(-7, 0, 0))
    t.box('thigh_plate_1', (24, -14, -28), (35, 28, 30), 'plate', rot=(0, 5, 9))
    t.box('thigh_plate_2', (22, -47, -27), (32, -6, 25), 'plate', rot=(0, 5, 5))
    t.box('thigh_plate_3', (18, -77, -23), (28, -38, 19), 'plate', rot=(0, 5, 2))
    for i, (w, y1, y0, z) in enumerate(((17.5, -1, -29, -50.5), (15, -23, -52, -48.5), (12, -46, -74, -45.5))):
        t.box(f'quad_scute_{i + 1}', (-w, y0, z), (w, y1, z + 9), 'plate', rot=(-3, 0, 0), uvkey=f'quadsc{i}')
    s = m.bone('Right_Shin', t, (0, -98, 0), (-94, 0, 0))
    s.box('knee', (-19, -17, -22), (19, 17, 20), 'scale')
    s.box('knee_plate', (-17, -20, -30), (17, 16, -18), 'plate', rot=(8, 0, 0))
    s.curve('knee_spike', [(0, 4, -27), (0, 14, -40), (0, 28, -47)], [13, 8, 2], 'horn', over=1.2, uvkey='kneespike')
    s.box('calf', (-17, -64, -13), (17, -4, 27), 'scale', rot=(4, 0, 0))
    s.box('shin_lower', (-12.5, -102, -10), (12.5, -52, 10.5), 'scale')
    s.box('shin_plate', (-13, -84, -19), (13, -14, -9), 'plate', rot=(-4, 0, 0))
    a = m.bone('Right_Ankle', s, (0, -98, 0), (98.5, 0, 0))
    a.box('ankle_joint', (-14.5, -16, -15), (14.5, 16, 15), 'scale')
    a.box('metatarsus', (-13, -70, -13), (13, -6, 13), 'scale')
    a.box('metatarsus_plate', (-11, -62, -18), (11, -8, -10), 'plate')
    a.curve('heel_spur', [(0, -6, 10), (0, 2, 24), (0, 14, 34)], [10, 7, 2], 'horn', over=1, uvkey='spur')
    f = m.bone('Right_Foot', a, (0, -68, 0), (-46.5, 0, -7))
    f.box('foot_pad', (-21, -14.5, -28), (21, 9, 22), 'scale')
    f.box('foot_plate', (-15, 5, -27), (15, 13, 10), 'plate', rot=(-9, 0, 0))
    for i, (x, z, ya, L) in enumerate(((15, -24, -21, 0.92), (0, -27, 0, 1.06), (-15, -24, 21, 0.92))):
        q = m.bone(f'Right_Toe_{i + 1}', f, (x, -4 + (0.35 if i == 1 else 0), z), (0, ya, 0))
        toe(q, L, f'toe{0 if i == 1 else 1}')
    q = m.bone('Right_Toe_4', f, (0, -5, 19), (0, 180, 0))
    toe(q, 0.58, 'toe4')
    m.bone('right_foot_fx', f, (0, -14.5, -30))


def toe(b, L, key):
    b.box('toe_base', (-8.5, -10.1, -30 * L), (8.5, 7, 5), 'scale', uvkey=key + 'a')
    b.box('toe_end', (-7.5, -9.6, -54 * L), (7.5, 4, -26 * L), 'scale', uvkey=key + 'b')
    b.box('toe_plate', (-6, 3, -48 * L), (6, 8.5, -4), 'plate', rot=(-7, 0, 0), uvkey=key + 'p')
    b.curve('claw', [(0, 0, -50 * L), (0, 3, -66 * L), (0, -2, -80 * L), (0, -10, -90 * L)], [11 * L + 1, 8.6 * L + 1, 5.6 * L + .8, 1.8], 'claw',
            depths=[12 * L + 1, 9.5 * L + 1, 6 * L + .8, 2], over=1.2, uvkey=key + 'c')


# ------------------------------------------------------------------------------- wings
class Frame:
    """2D frame in the wing plane (x outwards, z backwards) following only yaw rotations."""
    def __init__(self, o=(0, 0), yaw=0.0):
        self.o, self.yaw = np.array(o, float), yaw

    def child(self, off, yaw):
        return Frame(self.out(off), self.yaw + yaw)

    def _r(self):
        a = math.radians(self.yaw); c, s = math.cos(a), math.sin(a)
        return np.array([[c, s], [-s, c]])

    def out(self, p):
        return self.o + np.asarray(p, float) @ self._r().T

    def loc(self, q):
        return (np.asarray(q, float) - self.o) @ self._r()


FINGERS = [  # attach (x, y, z) on the hand, yaw, length of A, length of B
    ((20, 3.0, -5), -6, 152, 146), ((17, 1.0, 3), -33, 140, 140), ((10, -1.0, 8), -59, 130, 126), ((2, -3.0, 9), -86, 120, 112)]
BEND_B = (-7, -5, -4, -5)


def scallop(p, q, toward, depth, n=9):
    """Concave trailing edge between two finger tips."""
    p, q, w = (np.asarray(v, float) for v in (p, q, toward))
    mid = (p + q) / 2
    d = w - mid; L = np.linalg.norm(d)
    c = mid + d / L * min(depth * 2, L)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p + 2 * t * (1 - t) * c + t ** 2 * q


def wing(m, chest):
    r = m.bone('Right_Wing_Root', chest, (59, 31, -36), (-38, 0, 0))
    r.box('shoulder_mass', (-20, -28, -32), (32, 25, 32), 'scale', rot=(0, 0, 8))
    r.box('scapula', (-32, 10, -24), (18, 32, 42), 'scale', rot=(8, -8, -12))
    r.box('pauldron_1', (-8, 20, -33.4), (38, 34, 30.6), 'plate', rot=(0, 0, -16))
    r.box('pauldron_2', (18, 6, -34), (45, 22, 31), 'plate', rot=(0, 0, -36))
    r.curve('pauldron_spike', [(16, 28, -12), (25, 46, -17), (30, 68, -8)], [15, 9.4, 2.2], 'horn', over=1.2, uvkey='pspike')
    u = m.bone('Right_Wing_Upper', r, (20, 0, 0), (0, -22, 14))
    u.box('humerus_1', (-4, -19, -19), (68, 18, 21), 'scale')
    u.box('humerus_2', (54, -14, -14), (126, 14, 14), 'scale')
    u.box('biceps', (16, -14.7, -28), (84, 11, -9), 'scale', rot=(0, 3, 0))
    u.box('humerus_plate_1', (14, 13, -17), (62, 23, 16), 'plate', rot=(0, 0, -5))
    u.box('humerus_plate_2', (56, 10, -13), (106, 19, 12), 'plate', rot=(0, 0, -4))
    f = m.bone('Right_Wing_Forearm', u, (118, 0, 0), (0, 50, -9))
    f.box('elbow', (-16, -15, -15), (18, 15, 17), 'scale')
    f.curve('elbow_spike', [(-6, 4, 8), (-22, 12, 20), (-38, 24, 26)], [13, 8.6, 2], 'horn', over=1.2, uvkey='espike')
    f.box('radius', (6, -9, -14), (146, 10, 1), 'scale')
    f.box('ulna', (4, -8, 1), (120, 8, 14), 'scale', rot=(0, 3, 0))
    f.box('forearm_plate_1', (14, 5, -18.7), (74, 14, 1.7), 'plate', rot=(0, 0, -2))
    f.box('forearm_plate_2', (70, 4, -17.6), (138, 12, 2.3), 'plate', rot=(0, 0, -2))
    for i, x in enumerate((34, 68, 102)):
        f.curve(f'edge_spike_{i + 1}', [(x, 2, -13), (x + 7, 5, -26), (x + 19, 9, -35)], [10, 6.6, 1.8], 'horn', over=0.8, uvkey='edgespike')
    h = m.bone('Right_Wing_Hand', f, (148, 0, 0), (0, -25, -5))
    h.box('wrist', (-14, -12, -14), (15, 12, 15), 'scale')
    h.box('palm', (4, -9, -12), (29, 10.6, 16.4), 'plate')
    t = m.bone('Right_Wing_Thumb', h, (6, 4, -10), (0, 0, 0))
    t.curve('thumb', [(0, 0, 2), (4, 6, -14), (10, 8, -30)], [11, 9, 8], 'scale', over=1, uvkey='thumb')
    t.curve('thumb_claw', [(10, 8, -28), (15, 6, -44), (17, -2, -58), (15, -13, -67)], [10, 7.6, 5, 1.8], 'claw', over=1, uvkey='thumbclaw')
    FU = Frame((20, 0), -22); FF = FU.child((118, 0), 50); FH = FF.child((148, 0), -25)
    fb = []
    for i, (off, yaw, la, lb) in enumerate(FINGERS):
        k = 1 - i * 0.08
        A = m.bone(f'Right_Wing_Finger_{i + 1}A', h, off, (0, yaw, 0))
        A.box('finger_a1', (-4, -6.4 * k, -6.4 * k), (la * 0.56, 6.4 * k, 6.4 * k), 'bone', uvkey=f'fa1{i}')
        A.box('finger_a2', (la * 0.52, -5.2 * k, -5.2 * k), (la + 3, 5.2 * k, 5.2 * k), 'bone', uvkey=f'fa2{i}')
        B = m.bone(f'Right_Wing_Finger_{i + 1}B', A, (la, 0, 0), (0, BEND_B[i], 0))
        B.box('knuckle', (-7.4 * k, -7.4 * k, -7.4 * k), (7.4 * k, 7.4 * k, 7.4 * k), 'plate', uvkey='knuckle')
        B.box('finger_b1', (0, -4.6 * k, -4.6 * k), (lb * 0.55, 4.6 * k, 4.6 * k), 'bone', uvkey=f'fb1{i}')
        B.box('finger_b2', (lb * 0.5, -3.4 * k, -3.4 * k), (lb + 2, 3.4 * k, 3.4 * k), 'bone', uvkey=f'fb2{i}')
        if i == 0:
            C = m.bone('Right_Wing_Finger_1C', B, (lb, 0, 0), (0, -9, 0))
            C.curve('finger_tip', [(-2, 0, 0), (26, 0, 2), (47, 0, 8), (62, 0, 18)], [7.2, 5.6, 3.8, 1.6], 'claw', over=0.8, uvkey='ftip')
        else:
            B.curve('finger_claw', [(lb - 1, 0, 0), (lb + 14, 0, 2), (lb + 27, 0, 8)], [5.8, 4, 1.4], 'claw', over=0.6, uvkey='fclaw')
        fA = FH.child((off[0], off[2]), yaw); fB = fA.child((la, 0), BEND_B[i])
        fb.append(dict(A=A, B=B, fA=fA, fB=fB, W=fA.o, J=fB.o, T=fB.out((lb - 1, 0)), y=off[1]))
    membranes(m, u, f, FU, FF, FH, fb)
    m.bone('right_wing_fx', h, (60, 0, 60))


def membranes(m, u, f, FU, FF, FH, fb):
    """Zero-thickness sheets with one face each, cut from one continuous wing plan.

    meta.poly  : region of the sheet in wing-plane coordinates
    meta.frame : local -> wing-plane transform, so the painter can draw one seamless wing.
    """
    H = FH.o; m.edge_frames = {}
    E, E1, E2 = FU.out((118, 0)), FU.out((118, 104)), FU.out((118, 206))
    B0, B1, B2 = np.array((-4., 14.)), np.array((-10., 104.)), np.array((-4., 196.))
    J4 = fb[3]['fA'].out((112, 0)); T4 = fb[3]['T']
    LE = FU.out((118, -52))
    outline = [np.array((14., -26.)), LE, FF.out((64, -34)), FH.out((-8, -8)), fb[0]['W'], fb[0]['J'], fb[0]['T']]
    edges = []
    for s in range(3):
        c = scallop(fb[s]['T'], fb[s + 1]['T'], H, (34, 32, 28)[s]); edges.append(c); outline += list(c)
    c4 = scallop(T4, E2, FF.out((60, 40)), 26); c5 = scallop(E2, B2, FU.out((60, 40)), 22)
    outline += list(c4) + list(c5) + [B1, B0]
    m.wing_outline = np.array(outline)
    m.wing_nodes = dict(H=H, E=E, S=FU.o, fingers=[(q['W'], q['J'], q['T']) for q in fb], E1=E1, E2=E2, B1=B1, B2=B2)

    def panel(bone, fr, name, poly, key, y=0.0, grow=3.0):
        poly = np.array(poly, float)
        cen = poly.mean(0)
        d = poly - cen
        big = cen + d * (1 + grow / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1))
        loc = fr.loc(big)
        lo, hi = loc.min(0), loc.max(0)
        bone.box(name, (lo[0], y, lo[1]), (hi[0], y, hi[1]), 'membrane', faces='u', uvkey=key,
                 meta={'poly': big, 'frame': (fr.o.copy(), fr.yaw)})

    for s in range(3):                                    # sectors between neighbouring fingers
        a, b = fb[s], fb[s + 1]
        M0 = (a['J'] + b['J']) / 2; mid = edges[s][len(edges[s]) // 2]
        A = m.bone(f'Right_Wing_Membrane_{s + 1}A', a['A'])
        panel(A, a['fA'], 'membrane_inner', [a['W'], a['J'], b['J'], b['W']], f'mA{s}')
        F = m.bone(f'Right_Wing_Membrane_{s + 1}F', a['B'])
        panel(F, a['fB'], 'membrane_front', [a['J'], a['T'], *edges[s][1:5], M0], f'mF{s}', y=0.4)
        R = m.bone(f'Right_Wing_Membrane_{s + 1}R', b['B'])
        panel(R, b['fB'], 'membrane_rear', [b['J'], M0, *edges[s][4:-1], b['T']], f'mR{s}', y=0.4)

    def pair(bone, fr, tag, y, near, c, d, far, k1, k2):
        """Arm membranes: a sheet hinged on the arm plus a trailing sheet hinged on its far edge."""
        q = m.bone(f'Right_Wing_Membrane_{tag}', bone, (0, y, 0))
        panel(q, fr, 'membrane_near', near, k1)
        v = d - c; f2 = Frame(c, math.degrees(math.atan2(-v[1], v[0]))); lp = fr.loc(c)
        m.edge_frames[f'Membrane_{tag}_Edge'] = f2
        e = m.bone(f'Right_Wing_Membrane_{tag}_Edge', q, (lp[0], 0, lp[1]), (0, f2.yaw - fr.yaw, 0))
        panel(e, f2, 'membrane_edge', far, k2, y=-0.4)
    pair(f, FF, 'Arm', -2, [E, fb[3]['W'], J4, E1], E1, J4, [E1, J4, *c4], 'mArm', 'mArmE')
    pair(u, FU, 'Body', -4, [B0, FU.out((6, 0)), E, E1, B1], B1, E1, [B1, E1, *c5], 'mBody', 'mBodyE')
    # gusset: fills the wedge that opens behind the elbow when the forearm swings forward on the upstroke
    fr = Frame(E, FU.yaw); q = m.bone('Right_Wing_Membrane_Elbow', u, (118, -3.2, 0), (0, 0, -9)); m.edge_frames['Membrane_Elbow'] = fr
    panel(q, fr, 'membrane_gusset', [E, fr.out((0, 232)), *(fr.out((232 * math.sin(a), 232 * math.cos(a))) for a in (0.24, 0.48, 0.73))], 'mGus', grow=2.0)
    L = LE
    panel(u, FU, 'membrane_lead_1', [np.array((14., -26.)), L, E, FU.out((6, 0))], 'mPro1', y=2)
    panel(f, FF, 'membrane_lead_2', [L, FF.out((64, -34)), FH.out((-8, -8)), E], 'mPro2', y=2)


# ------------------------------------------------------------------------------- hip sails
HIP_SAIL = ((-34, 138), (-58, 126), (-82, 104))           # rest yaw and length of the three spines


def hip_sails(m, hips):
    """A second, small pair of sails on the hips: stabilisers in the air, folded along the tail on the ground."""
    for i, (yaw, L) in enumerate(HIP_SAIL):
        b = m.bone(f'Right_Hip_Sail_{i + 1}', hips, (47, 25 - i * 2.2, 26 + i * 7), (0, yaw, 7))
        b.curve('sail_spine', [(-6, 0, 0), (L * 0.52, 3, -1), (L, 0, 6)], [9.5 - i, 6.6 - i * .5, 1.8], 'bone', over=1, uvkey=f'sailsp{i}')
        if i < 2:
            half = (yaw - HIP_SAIL[i + 1][0]) / 2; W = L * math.sin(math.radians(half)) * 2.15; r = L * 0.97
            b.box(f'hip_fin_{i + 1}', (0, -1, -W / 2), (r, -1, W / 2), 'fin', rot=(0, -half, 0), piv=(0, -1, 0), faces='u', uvkey=f'hipfin{i}')
    for i in range(3): m.mirror_tree(f'Right_Hip_Sail_{i + 1}', 'Right', 'Left')


# ------------------------------------------------------------------------------- tails
def tail_dims(k, n=TAIL_N):
    t = k / (n - 1)
    return lerp(41, 12, t ** 0.9), lerp(40, 12, t ** 0.9)


def tails(m, hips):
    par, off = hips, (0, -4, 62)
    for k in range(3):
        b = m.bone(f'Tail_Root_{k + 1:02d}', par, off, (TAIL_ROOT_REST[k] - (TAIL_ROOT_REST[k - 1] if k else 0), 0, 0))
        w, h, L = (70, 64, 66)[k], (62, 55, 47)[k], 30
        b.box('tail_core', (-w / 2, -h / 2, -8), (w / 2, h / 2, L + 8), 'scale')
        b.box('tail_dorsal', (-w * 0.3, h / 2 - 5, -4), (w * 0.3, h / 2 + 7, L + 2), 'plate', rot=(7, 0, 0), uvkey=f'trd{k}')
        b.box('tail_side_r', (w / 2 - 6, -h * 0.2, -2), (w / 2 + 4, h * 0.34, L), 'plate', sym=True, rot=(0, -5, 12), uvkey=f'trs{k}')
        b.box('tail_belly', (-w * 0.34, -h / 2 - 4, -4), (w * 0.34, -h / 2 + 5, L + 2), 'belly', uvkey=f'trb{k}')
        b.curve('tail_spike', [(0, h / 2 + 2, 6), (0, h / 2 + 20, 14), (0, h / 2 + 32, 26)], [6.5, 4.8, 1.6], 'spire', depths=[18, 12, 3], over=1, uvkey='trspike')
        par, off = b, (0, 0, L)
    for side, sx in (('Right', 1), ('Left', -1)):
        p, o = par, (17 * sx, 0, 26)
        for k in range(TAIL_N):
            rot = (TAIL_REST[k] - (TAIL_REST[k - 1] if k else TAIL_ROOT_REST[-1]), (17 if k == 0 else -0.8) * sx, 0)
            b = m.bone(f'{side}_Tail_{k + 1:02d}', p, o, rot)
            w, h = tail_dims(k)
            L = TAIL_L
            b.box('tail_core', (-w / 2, -h / 2, -6), (w / 2, h / 2, L + 5), 'scale', faces='seweud'.replace('ee', 'e'), uvkey=f'tcore{k}')
            b.box('tail_dorsal', (-w * 0.32, h / 2 - 4, -3), (w * 0.32, h / 2 + 4, L), 'plate', rot=(7, 0, 0), uvkey=f'tdors{k // 2}')
            if k < 12:
                b.box('tail_belly', (-w * 0.34, -h / 2 - 2.5, -3), (w * 0.34, -h / 2 + 4, L), 'belly', uvkey=f'tbelly{k // 2}')
            s = lerp(1.0, 0.55, k / 15)
            b.curve('tail_spike', [(0, h / 2, 6), (0, h / 2 + 14 * s, 13), (0, h / 2 + 22 * s, 23)], [5 * s, 3.6 * s, 1.3], 'spire', depths=[13 * s, 9 * s, 2.4], over=0.8, uvkey=f'tspike{k // 4}')
            if k % 2 == 1:
                b.curve('tail_thorn_r', [(w / 2 - 3, 2, 8), (w / 2 + 9 * s, 5, 14), (w / 2 + 16 * s, 5, 25)], [7.5 * s, 5 * s, 1.4], 'horn', over=0.8, uvkey=f'tthorn{k // 6}', sym=True)
            p, o = b, (0, 0, L)
        tip = m.bone(f'{side}_Tail_Tip', p, o)
        if side == 'Right': tail_scythe(tip)
        else: tail_fork(tip)
        m.bone(f'{side.lower()}_tail_fx', tip, (0, 0, 40))


def tail_scythe(b):
    """Right tail: a hooked obsidian scythe."""
    b.box('scythe_socket', (-9, -9, -6), (9, 9, 16), 'plate')
    b.curve('scythe', [(0, 0, 8), (0, 14, 26), (0, 36, 40), (0, 62, 44), (0, 84, 36), (0, 98, 22)], [8, 7, 6, 4.6, 3.2, 1.4], 'claw',
            depths=[18, 22, 22, 18, 11, 3], over=2.6, uvkey='scythe', dens=1.2)
    b.curve('scythe_back', [(0, -2, 14), (0, -14, 28), (0, -20, 44)], [7, 5, 1.4], 'claw', depths=[12, 8, 2], over=1.2, uvkey='scytheb', dens=1.2)


def tail_fork(b):
    """Left tail: a two-pronged conductor fork."""
    b.box('fork_socket', (-9, -9, -6), (9, 9, 14), 'plate')
    b.box('fork_yoke', (-17, -6, 8), (17, 6, 20), 'plate', dens=1.2)
    for sx in (1, -1):
        x = b.curve('fork_prong_' + ('r' if sx > 0 else 'l'), [(13 * sx, 0, 14), (19 * sx, 0, 34), (18 * sx, 0, 56), (11 * sx, 0, 78)], [8.4, 7.4, 5.6, 1.6], 'spire',
                    over=1.4, uvkey='fork', dens=1.2)
    b.curve('fork_core', [(0, 0, 16), (0, 0, 40)], [6, 2], 'crystal', uvkey='forkcore')
