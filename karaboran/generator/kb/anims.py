"""All Karaboran animations, written as functions of time over the rig controls.

Sign conventions: pitch + = nose up, yaw + = creature's left, roll + = right side up,
tail pitch + = down, tail yaw + = to the right, foot_z + = backwards.
Side suffixes: _C _R _L. np0..np3 / ny0..ny3 are neck pitch / yaw offsets from root to head.
"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from .rig import Pose

TAU = 2 * math.pi
REG = []
ALL = ('C', 'R', 'L')
FULL = {'C': 'center', 'R': 'right', 'L': 'left'}


# --------------------------------------------------------------------------- curve helpers
def K(t, *kv):
    """Pose-to-pose curve through (time, value) pairs; flat at extremes, never overshoots."""
    x, y = np.array([a for a, _ in kv], float), np.array([b for _, b in kv], float)
    if len(kv) == 1: return np.full_like(t, y[0])
    if len(kv) == 2:
        q = np.clip((t - x[0]) / (x[1] - x[0]), 0, 1); return y[0] + (y[1] - y[0]) * q * q * (3 - 2 * q)
    x = np.concatenate([[x[0] - 1], x, [x[-1] + 1]]); y = np.concatenate([[y[0]], y, [y[-1]]])
    return PchipInterpolator(x, y)(np.clip(t, x[1], x[-2]))


def KL(t, T, *kv):
    """Periodic version of K."""
    x, y = np.array([a for a, _ in kv], float), np.array([b for _, b in kv], float)
    X = np.concatenate([x - T, x, x + T]); Y = np.concatenate([y, y, y])
    return PchipInterpolator(X, Y)(t)


def S(t, T, a=1.0, n=1, ph=0.0):
    return a * np.sin(TAU * n * t / T + ph)


def C(t, T, a=1.0, n=1, ph=0.0):
    return a * np.cos(TAU * n * t / T + ph)


def ramp(t, a, b):
    q = np.clip((t - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)


def hump(t, a, b, c, d):
    """0 -> 1 between a and b, back to 0 between c and d"""
    return ramp(t, a, b) * (1 - ramp(t, c, d))


def hit(t, t0, amp, freq=2.2, damp=4.0):
    """Damped rebound starting at t0 (weight settling after an impact)."""
    q = np.maximum(t - t0, 0); return amp * np.exp(-damp * q) * np.sin(TAU * freq * q)


def blend(a, b, w):
    o = Pose()
    for k in set(a) | set(b):
        d = 0.35 if k in ('neck_follow', 'tail_follow', 'neck_roll') else 0.0
        o[k] = a.get(k, d) + (b.get(k, d) - a.get(k, d)) * w
    return o


def setv(p, name, side, vals, w=1.0):
    for i, v in enumerate(vals): p[f'{name}{i}_{side}' if side else f'{name}{i}'] = p[f'{name}{i}_{side}' if side else f'{name}{i}'] + np.asarray(v) * w


def anim(name, length, loop='once', timeline=(), only=None, ground=True, detail=1.0):
    def deco(fn):
        REG.append(dict(name=name, length=length, loop=loop, timeline=timeline, only=only, ground=ground, detail=detail, fn=fn))
        return fn
    return deco


# event strings for the "timeline" track, read by one custom-instruction handler in the mod
def shake(i, d): return f'camera_shake({i},{d});'
def shock(r, at='ground_impact_fx'): return f"shockwave('{at}',{r});"
def knock(r, f): return f"knockback('ground_impact_fx',{r},{f});"
def ev(n, at, *a): return f"{n}('{at}'" + ''.join(f',{x}' for x in a) + ');'
def glow(ch, v, d): return f"glow('{ch}',{v},{d});"


MOUTH = {k: f'{FULL[k]}_mouth_fx' for k in ALL}


# --------------------------------------------------------------------------- base poses
def stand():
    return Pose(fold=1.0)


def fly(pitch=-24.0):
    p = Pose(air=1.0, fold=0.0, body_pitch=pitch, thigh=-24.0, shin=-44.0, ankle=26.0, footp=-60.0, toe=24.0, splay=7.0, nclose=0.34)
    setv(p, 'np', '', (-14, -30, -22, 6)); setv(p, 'tp', '', (-25, -19, -4, 13)); p['tr_pitch'] = -8.0
    return p


def hov():
    p = Pose(air=1.0, fold=0.0, body_pitch=-4.0, thigh=14.0, shin=-56.0, ankle=52.0, footp=-26.0, toe=16.0, nclose=0.12)
    setv(p, 'np', '', (-2, -6, -6, 0)); setv(p, 'tp', '', (6, 2, 4, 8))
    return p


def flaps(p, t, T, n=1, up=48.0, down=-34.0, ph=0.0, env=1.0, lag=1.0, tuck=1.0, sweep=8.0, twist=9.0, bil=9.0, bob=12.0, power=0.28):
    """Heavy wing beat. Phase 0 = wings at the top; shoulder leads, the tips follow."""
    w = TAU * n * t / T + ph
    w = w + power * np.sin(w)
    mid, amp = (up + down) / 2, (up - down) / 2
    us = np.clip(-np.sin(w), 0, None) ** 1.5
    p.add(flap=env * (mid + amp * np.cos(w)), flap2=env * 0.32 * amp * np.cos(w - 0.75 * lag), flap3=env * 0.40 * amp * np.cos(w - 1.15 * lag),
          flap4=env * 0.17 * amp * np.cos(w - 1.55 * lag), flap5=env * 0.23 * amp * np.cos(w - 1.95 * lag), elbow=env * tuck * 26 * us, wrist=-env * tuck * 34 * us,
          fingers=-env * tuck * 5 * us, sweep=env * sweep * np.sin(w), twist=-env * twist * np.sin(w), billow=env * bil * np.sin(w - 0.25), body_y=-env * bob * np.sin(w + 0.15),
          root_roll=env * 5 * np.cos(w - 0.1))
    return w


def breathe(p, t, T, n, a=1.0):
    p.add(breath=S(t, T, a, n), body_y=S(t, T, 1.8 * a, n, -0.5), chest_pitch=S(t, T, 0.9 * a, n), spine_pitch=S(t, T, -0.4 * a, n), flap=S(t, T, 1.4 * a, n, -0.6), root_roll=S(t, T, 1.2 * a, n, -0.4), ring=S(t, T, 0.05 * a, n))


def drift(p, t, T, amp=1.0, n=1):
    """Slow independent snake-like life in every neck and both tails."""
    for i, (k, a, b) in enumerate((('C', 2.2, 2.6), ('R', 2.8, 3.2), ('L', 3.2, 3.8))):
        p[f'nwave_{k}'] = p[f'nwave_{k}'] + a * amp; p[f'nphase_{k}'] = TAU * (n + (i == 2)) * t / T + i * 2.1
        p[f'nsway_{k}'] = p[f'nsway_{k}'] + b * amp; p[f'nswayph_{k}'] = TAU * n * t / T + i * 1.4 + 0.6
    p['tsway'] = p['tsway'] + 8 * amp; p['tswayph_R'] = TAU * n * t / T; p['tswayph_L'] = TAU * n * t / T + 2.3
    p['twave'] = p['twave'] + 3 * amp; p['tphase_R'] = TAU * n * t / T + 1; p['tphase_L'] = TAU * n * t / T + 3.6


# --------------------------------------------------------------------------- 5. basic
@anim('idle', 8.0, 'loop', detail=0.7)
def idle(t):
    T = 8.0; p = stand(); breathe(p, t, T, 2); drift(p, t, T)
    p.add(body_x=S(t, T, 3.4), body_roll=S(t, T, 0.7, 1, 0.2), hips_yaw=S(t, T, 0.8, 1, 0.8), fold=-0.012 + S(t, T, 0.012, 2, -0.6))
    y = KL(t, T, (0, 0), (1.5, 8), (3.1, 9), (4.7, -9), (6.4, -8))
    p.add(head_yaw_C=y, ny3_C=y * 0.45, head_pitch_C=S(t, T, 1.8, 2, 0.7))
    sn = KL(t, T, (0, 0), (2.8, 0), (3.2, 1), (4.1, 1), (4.7, 0), (7.4, 0))                      # the brute snarls at nothing
    p.add(jaw_R=15 * sn, head_pitch_R=-5 * sn, head_yaw_R=KL(t, T, (0, -3), (2.5, -4), (3.1, -18), (4.3, -16), (5.6, 4), (7, 1)), shake_R=0.8 * sn, ny3_R=-6 * sn, head_roll_R=4 * sn)
    p.add(head_roll_L=KL(t, T, (0, 0), (0.9, 0), (1.35, 16), (3.0, 15), (3.5, -15), (5.2, -13), (5.9, 0)), head_yaw_L=KL(t, T, (0, 2), (1.0, 16), (3.0, 18), (3.6, -10), (5.2, -12), (6.4, 6)),
          head_pitch_L=KL(t, T, (0, 0), (1.3, 8), (3.0, 6), (3.6, -7), (5.2, -5), (6.5, 0)), ears_L=KL(t, T, (0, 0), (1.1, 0.9), (1.8, 0.4), (3.4, 1.0), (4.4, 0.2), (6.2, 0.7), (7, 0)))
    p.add(tip_pitch_R=S(t, T, 7, 2), tip_yaw_L=S(t, T, 9, 2, 1.0))
    return p


def gait(p, t, T, A, duty, lift, off=36.0, top=52.0, toe=-12.0, fold=26.0, track=16.0):
    for k, ph in (('R', 0.0), ('L', 0.5)):
        u = (t / T + ph) % 1.0
        u = np.where(np.isclose(u, 1.0), 0.0, u)
        q = np.clip((u - duty) / (1 - duty), 0, 1); st = u < duty
        m = 2 * A / duty * (1 - duty)
        h = (2 * q ** 3 - 3 * q ** 2 + 1) * A + (q ** 3 - 2 * q ** 2 + q) * m + (-2 * q ** 3 + 3 * q ** 2) * -A + (q ** 3 - q ** 2) * m
        p[f'foot_z_{k}'] = np.where(st, -A + 2 * A * u / duty, h)
        p[f'foot_y_{k}'] = np.where(st, 0, lift * np.sin(np.pi * q ** 0.85) ** 1.25)
        p[f'heel_{k}'] = np.where(st, off * ramp(u, duty * 0.70, duty) , PchipInterpolator([0, 0.22, 0.62, 0.86, 1.0], [off, top, 10, toe, 0])(q))
        p[f'toe_{k}'] = np.where(st, 0, 16 * np.sin(np.pi * q) ** 2)
        p[f'meta_{k}'] = np.where(st, 0, (0.62 * np.maximum(p[f'heel_{k}'], 0) + fold) * np.sin(np.pi * np.clip(q, 0, 1)) ** 1.0)   # the metatarsus lies back while the foot swings
        p[f'foot_x_{k}'] = -track + np.where(st, 0, 0.35 * track * np.sin(np.pi * q))


@anim('walk', 3.0, 'loop', [(0.0, ev('footstep', 'right_foot_fx') + shake(0.35, 0.35)), (1.5, ev('footstep', 'left_foot_fx') + shake(0.35, 0.35))], detail=0.7)
def walk(t):
    T = 3.0; p = stand(); gait(p, t, T, 62, 0.64, 40); u = t / T; c = lambda n, ph: np.cos(TAU * n * (u - ph))
    p.add(body_x=20 * c(1, 0.32), body_roll=3.4 * c(1, 0.32), body_y=-9 - 7.5 * c(2, 0.055), body_pitch=-1.5 + 1.4 * c(2, 0.02), hips_yaw=5.5 * c(1, 0), hips_roll=2.6 * c(1, 0.32),
          spine_yaw=-3 * c(1, 0.02), chest_yaw=-5 * c(1, 0.05), chest_roll=-2 * c(1, 0.36), chest_pitch=1.3 * c(2, 0.12), breath=S(t, T, 0.7))
    p.add(flap=2.6 * c(2, 0.17), root_roll=2.2 * c(2, 0.12), sweep=2 * c(1, 0.1), fold=-0.02)
    setv(p, 'np', '', (-5, -8, -6, 0)); p['nclose'] = 0.10
    for i, k in enumerate(ALL):
        d = (0.16, 0.22, 0.27)[i]
        p[f'np1_{k}'] = 3.0 * c(2, d); p[f'np2_{k}'] = 3.4 * c(2, d + 0.05); p[f'head_pitch_{k}'] = -2.2 * c(2, d + 0.09)
        p[f'nsway_{k}'] = 4.5; p[f'nswayph_{k}'] = TAU * u + 2.2 + i * 0.5
    p.add(head_yaw_L=6 * c(1, 0.6), head_roll_L=5 * c(1, 0.3), jaw_R=5 + 3 * c(2, 0.3), ears_L=0.25 + 0.2 * c(2, 0.2))
    p.add(tr_yaw=-6 * c(1, 0.10), tsway=11, tswayph=TAU * u - 1.2, twave=3.4, tphase=TAU * 2 * u + 0.4); setv(p, 'tp', '', (-3, -4, -2, 2))
    return p


@anim('run', 1.75, 'loop', [(0.0, ev('footstep', 'right_foot_fx') + shake(0.7, 0.35)), (0.875, ev('footstep', 'left_foot_fx') + shake(0.7, 0.35))], detail=0.7)
def run(t):
    T = 1.75; p = stand(); gait(p, t, T, 92, 0.50, 56, 44, 66, -16, 44); u = t / T; c = lambda n, ph: np.cos(TAU * n * (u - ph))
    p.add(body_x=9 * c(1, 0.25), body_roll=3.6 * c(1, 0.25), body_y=-20 - 13 * c(2, 0.09), body_pitch=-9 + 2.6 * c(2, 0.03), body_z=-10, hips_yaw=8 * c(1, 0), hips_roll=2 * c(1, 0.25),
          spine_yaw=-5 * c(1, 0.03), chest_yaw=-7 * c(1, 0.06), chest_roll=-3 * c(1, 0.3), chest_pitch=2 * c(2, 0.14), breath=S(t, T, 0.8))
    p.add(fold=-0.30, flap=-22 + 6 * c(2, 0.18), flap2=3 * c(2, 0.24), flap3=4 * c(2, 0.30), root_roll=3 * c(2, 0.14), flutter=2.5, flutter_phase=TAU * 3 * u)
    setv(p, 'np', '', (-14, -26, -20, 2)); p['nclose'] = 0.30
    for i, k in enumerate(ALL):
        d = (0.18, 0.25, 0.30)[i]
        p[f'np1_{k}'] = 4.5 * c(2, d); p[f'np2_{k}'] = 5.0 * c(2, d + 0.06); p[f'head_pitch_{k}'] = 4 - 3.4 * c(2, d + 0.10); p[f'nsway_{k}'] = 5; p[f'nswayph_{k}'] = TAU * u + 2.4 + i * 0.4
    p.add(jaw_R=16 + 5 * c(2, 0.3), jaw_C=6 + 3 * c(2, 0.25), jaw_L=5 + 3 * c(2, 0.4), ears_L=-0.5)
    p.add(tr_yaw=-8 * c(1, 0.12), tr_pitch=-10, tsway=13, tswayph=TAU * u - 1.4, twave=5, tphase=TAU * 2 * u + 0.3); setv(p, 'tp', '', (-14, -12, -4, 6))
    return p


def lie():
    """Lying on the ground: leader straight ahead, the side necks curled outwards, wings as a blanket."""
    p = Pose(fold=1.0, body_y=-126.0, body_z=6.0, body_pitch=-9.0, foot_z=-30.0, foot_x=20.0, meta=28.0, knee_out=36.0, flap=13.0, sweep=-2.0, ears_L=-0.7)
    setv(p, 'np', 'C', (-44, -96, -104, -30)); setv(p, 'ny', 'C', (4, 14, 4, -22)); p.add(head_yaw_C=-26.0, head_pitch_C=-4.0)
    setv(p, 'np', 'R', (-40, -112, -118, -40)); setv(p, 'ny', 'R', (-4, -18, -50, -100)); p.add(head_yaw_R=-124.0, head_pitch_R=-1.0)
    setv(p, 'np', 'L', (-30, -98, -108, -28)); setv(p, 'ny', 'L', (2, 12, 34, 74)); p.add(head_yaw_L=92.0, head_pitch_L=-3.0, head_roll_L=-6.0)
    p['tr_pitch'] = 2.0; setv(p, 'tp', '', (8, 6, 12, 30)); setv(p, 'ty', '', (10, 34, 62, 88))
    p['tclose'] = 0.1
    return p


@anim('sleep', 8.0, 'loop', [(0.0, glow('normal', 0.12, 1.5))])
def sleep(t):
    T = 8.0; p = lie(); b = S(t, T, 1, 2)
    p.add(breath=2.0 * b, chest_pitch=0.9 * b, body_y=1.3 * b, flap=2.0 * S(t, T, 1, 2, -0.5), core=0.4 * b, ears_L=KL(t, T, (0, 0), (5.0, 0), (5.25, 0.8), (5.6, 0), (7, 0)))
    for i, k in enumerate(ALL): p.add(**{f'np0_{k}': 1.0 * S(t, T, 1, 2, -0.4 - i * 0.3), f'head_pitch_{k}': 0.5 * S(t, T, 1, 2, -0.9 - i * 0.3), f'jaw_{k}': 1.6 + 1.4 * S(t, T, 1, 2, -1.2 - i)})
    p.add(tip_yaw_L=KL(t, T, (0, 0), (2.4, 0), (2.8, 14), (3.4, -6), (4.2, 0)))
    return p


@anim('wake_up', 6.5, 'once', [(0.4, glow('normal', 1.0, 0.8)), (3.4, shake(0.5, 0.5) + ev('footstep', 'right_foot_fx')), (5.0, ev('wind', 'chest_fx', 6))], detail=0.75)
def wake_up(t):
    a, b = lie(), stand()
    p = blend(a, b, ramp(t, 2.3, 4.6))
    # the curious head stirs first, then the leader, the brute last and grumpy
    for k, (t0, t1) in dict(L=(0.5, 2.6), C=(1.3, 3.4), R=(2.0, 4.4)).items():
        w = ramp(t, t0, t1)
        for n in ('np0', 'np1', 'np2', 'np3', 'ny0', 'ny1', 'ny2', 'ny3', 'head_yaw', 'head_pitch', 'head_roll'):
            p[f'{n}_{k}'] = a[f'{n}_{k}'] * (1 - w)
    p.add(ears_L=K(t, (0, 0), (0.4, 0.9), (0.9, 0.2), (1.6, 1.3), (3, 0.6), (6.5, 0)), head_roll_L=K(t, (0.9, 0), (1.5, 18), (2.1, -14), (2.9, 0)), head_yaw_C=K(t, (3.0, 0), (3.6, -12), (4.4, 10), (5.4, 0)))
    p.add(jaw_L=K(t, (1.6, 0), (2.2, 26), (3.0, 0)), jaw_C=K(t, (2.6, 0), (3.2, 34), (4.1, 0)), jaw_R=K(t, (3.6, 0), (4.3, 44), (5.3, 0)), head_pitch_R=K(t, (3.4, 0), (4.3, 16), (5.4, 0)))
    p.add(body_y=hit(t, 4.3, -7, 1.3, 3), body_pitch=K(t, (2.3, 0), (3.2, 8), (4.6, -3), (5.6, 0)), fold=-0.42 * hump(t, 4.3, 4.9, 5.1, 6.2), flap=K(t, (4.2, 0), (4.8, 6), (5.2, -6), (6.2, 0)), mane=hump(t, 4.5, 4.9, 5.2, 6.0))
    p.add(nsway=5 * hump(t, 4.5, 5.0, 5.4, 6.3), nswayph=t * 11, tsway=9 * hump(t, 3, 4.5, 5.2, 6.4), tswayph=t * 4)
    return p


@anim('look_around', 8.0, 'once', detail=0.7)
def look_around(t):
    T = 8.0; p = stand(); breathe(p, t, T, 2); env = hump(t, 0, 0.8, 7.0, 8.0); drift(p, t, T, 1.0)
    for k in ('nwave_C', 'nwave_R', 'nwave_L', 'nsway_C', 'nsway_R', 'nsway_L', 'tsway', 'twave'): p[k] = p[k] * env
    def look(k, *kv):                                                     # (time, yaw, pitch, roll)
        kv = [(0, 0, 0, 0), *kv, (T, 0, 0, 0)]
        y, h, r = (K(t, *[(a[0], a[i]) for a in kv]) for i in (1, 2, 3))
        p.add(**{f'head_yaw_{k}': y, f'ny3_{k}': y * 0.62, f'ny2_{k}': y * 0.34, f'ny1_{k}': y * 0.08, f'head_pitch_{k}': h, f'np3_{k}': h * 0.5, f'np2_{k}': h * 0.25, f'head_roll_{k}': r})
    look('C', (0.7, 0, 0, 0), (1.7, 30, 6, 0), (3.2, 34, 4, 0), (4.4, -28, -4, 0), (5.8, -32, 8, 0), (7.0, 0, 0, 0))
    look('R', (0.4, 0, 0, 0), (0.8, -34, -12, 4), (2.3, -30, -16, 0), (2.7, 12, 4, 0), (4.0, 10, 6, -6), (4.4, -40, 10, 6), (6.2, -34, 6, 0), (7.2, 0, 0, 0))
    look('L', (0.9, 0, 0, 0), (1.5, 26, 24, 18), (2.4, 34, 18, -16), (3.4, 12, -26, 20), (4.9, 4, -30, -18), (5.7, 40, 10, 12), (6.9, 10, 4, 0))
    p.add(ears_L=K(t, (0, 0), (1.3, 1.2), (2.2, 0.3), (3.2, 1.2), (4.6, 0.6), (5.6, 1.3), (8, 0)), jaw_R=K(t, (0.7, 0), (1.0, 18), (2.1, 14), (2.6, 0), (4.3, 0), (4.7, 24), (6.0, 6), (7, 0)))
    p.add(chest_yaw=K(t, (0, 0), (2.0, 4), (3.2, 4), (4.8, -4), (6.0, -4), (8, 0)), body_x=K(t, (0, 0), (2.0, -5), (4.8, 5), (8, 0)))
    return p


@anim('triple_roar', 4.5, 'once', [(0.0, glow('charge', 0.4, 0.9)), (1.0, ev('roar', MOUTH['C'], 1.0) + ev('roar', MOUTH['R'], 0.9) + ev('roar', MOUTH['L'], 1.15) + shake(1.2, 2.2) + ev('wind', 'chest_fx', 14)), (3.4, glow('charge', 0.0, 0.8))], detail=0.8)
def triple_roar(t):
    p = stand(); inh = hump(t, 0.1, 0.85, 0.92, 1.12); r = hump(t, 0.92, 1.18, 3.1, 3.9)
    p.add(body_pitch=5 * inh - 5 * r, body_y=-8 * inh - 16 * r, body_z=6 * inh - 8 * r, chest_pitch=5 * inh - 4 * r, breath=2.6 * inh - 1.0 * r, mane=1.0 * r + 0.4 * inh, ring=0.7 * r + 0.2 * inh, core_open=0.8 * r, core=r)
    p.add(fold=-0.30 * r - 0.06 * inh, flap=4 * inh - 10 * r, root_roll=6 * r, flutter=2.5 * r, flutter_phase=t * 9)
    for k, d, ya in (('C', 0.0, 0), ('R', 0.10, -16), ('L', 0.05, 16)):
        i2, r2 = hump(t, 0.1 + d, 0.85 + d, 0.92 + d, 1.12 + d), hump(t, 0.92 + d, 1.18 + d, 3.1 + d, 3.9 + d)
        setv(p, 'np', k, (10, 20, 8, -14), i2); setv(p, 'np', k, (-14, -18, 2, 12), r2)
        p.add(**{f'jaw_{k}': 8 * i2 + 50 * r2, f'head_pitch_{k}': -12 * i2 + 16 * r2, f'head_yaw_{k}': ya * r2, f'ny3_{k}': ya * 0.5 * r2, f'shake_{k}': 1.5 * r2, f'nsway_{k}': 2.6 * r2, f'nswayph_{k}': t * (5.3 + d * 9)})
    p.add(ears_L=1.5 * r - 0.4 * inh, tr_pitch=-10 * r, tsway=8 * r, tswayph=t * 5); setv(p, 'tp', '', (-8, -14, -10, -14), r)
    return p


@anim('alpha_roar', 7.0, 'once', [(0.4, glow('charge', 0.8, 1.6)), (1.7, ev('wind', 'chest_fx', 18) + shake(0.6, 0.6)), (2.1, ev('roar', MOUTH['C'], 1.0) + shake(1.6, 1.0)), (2.55, ev('roar', MOUTH['R'], 0.9) + ev('roar', MOUTH['L'], 1.15) + shake(1.8, 2.4) + ev('lightning', 'storm_origin_fx', 3)), (5.2, glow('charge', 0.0, 1.0))], detail=0.8)
def alpha_roar(t):
    p = stand(); a = hump(t, 0.1, 1.0, 1.2, 1.9); w = hump(t, 1.0, 2.1, 5.2, 6.7); r = hump(t, 1.9, 2.3, 4.9, 5.7)
    p.add(body_y=-34 * a + 10 * w, body_pitch=-7 * a + 15 * w, body_z=8 * w, chest_pitch=-4 * a + 8 * w, breath=2.4 * a + S(t, 1.4, 0.8) * r, heel=0, core_open=w, core=w, ring=1.1 * w - 0.2 * a, mane=1.2 * w)
    p['fold'] = 1 - w; p.add(flap=12 * a + 26 * w + S(t, 2.3, 3.0) * r, flap2=7 * w, flap3=9 * w + S(t, 2.3, 3, 1, -0.8) * r, sweep=12 * w, twist=7 * w, flap5=5 * w, spread=w, flutter=3.2 * r, flutter_phase=t * 8)
    for k, d, ya, ny in (('C', 0.0, 0, 0), ('R', 0.42, -26, -11), ('L', 0.34, 26, 13)):
        i2 = hump(t, 0.1, 1.0, 1.25 + d, 1.95 + d); r2 = hump(t, 1.35 + d, 2.2 + d, 4.9 + d * 0.5, 6.2)
        o = hump(t, 1.85 + d, 2.15 + d, 4.7 + d * 0.5, 5.5)
        setv(p, 'np', k, (-14, -34, -30, -8), i2); setv(p, 'np', k, ((12, 22, 32, 56) if k == 'C' else (16, 26, 36, 60)), r2)
        p.add(**{f'head_pitch_{k}': -14 * i2 + (62 if k == 'C' else 56) * r2, f'head_yaw_{k}': ya * r2, f'ny1_{k}': ny * r2, f'ny2_{k}': ny * 1.3 * r2, f'ny3_{k}': ny * r2, f'jaw_{k}': 52 * o, f'shake_{k}': 1.7 * o, f'nsway_{k}': 2.2 * o, f'nswayph_{k}': t * (4.6 + d)})
    p.add(ears_L=1.5 * r - 0.5 * a, tr_pitch=6 * a - 8 * w, tsway=9 * w, tswayph=t * 3.6); setv(p, 'tp', '', (4, -8, -18, -26), w); setv(p, 'tx', '', (0, 6, 12, 14), w)
    return p


@anim('threat_display', 6.0, 'once', [(0.9, ev('wind', 'chest_fx', 10)), (1.4, ev('hiss', MOUTH['L']) + ev('hiss', MOUTH['R'])), (2.0, glow('wing', 0.7, 0.5)), (4.6, glow('wing', 0.0, 0.8))], detail=0.8)
def threat_display(t):
    p = stand(); w = hump(t, 0.3, 1.3, 4.7, 5.9)
    p.add(body_y=-36 * w, body_pitch=-9 * w, body_z=-6 * w, chest_pitch=5 * w, foot_x=10 * w, core_open=0.6 * w, ring=(0.9 + S(t, 0.75, 0.10)) * w, mane=(1.1 + S(t, 1.0, 0.12)) * w, body_x=S(t, 3.0, 7) * w, body_roll=S(t, 3.0, 1.6, 1, 0.4) * w)
    p['fold'] = 1 - 0.93 * w; p.add(flap=(34 + S(t, 1.5, 4)) * w, flap2=-10 * w, flap3=-14 * w + S(t, 1.5, 4, 1, -1) * w, sweep=9 * w, twist=12 * w, flap4=-6 * w, flap5=-9 * w, elbow=10 * w, flutter=3 * w, flutter_phase=t * 9)
    for i, (k, ya) in enumerate((('C', 0), ('R', -8), ('L', 8))):
        setv(p, 'np', k, ((8, 10, -8, -24) if k == 'C' else (6, 4, -16, -20)), w)
        weave = np.sin(TAU * t / 2.0 + i * 2.1) * w
        lunge = hump(t, 2.1 + i * 0.75, 2.3 + i * 0.75, 2.36 + i * 0.75, 2.75 + i * 0.75)
        setv(p, 'np', k, (-12, -26, -10, 14), lunge); setv(p, 'ny', k, (0, 5, 9, 4), weave)
        p.add(**{f'head_yaw_{k}': ya * w + 5 * weave, f'head_pitch_{k}': 5 * w + 6 * lunge, f'jaw_{k}': (20 + 6 * np.sin(TAU * t / 1.5 + i)) * w + 24 * lunge, f'shake_{k}': 0.6 * w})
    p.add(ears_L=(1.4 + S(t, 0.6, 0.15)) * w, tr_pitch=-16 * w, tip_yaw=S(t, 0.4, 10) * w, tsway=12 * w, tswayph=t * 4.2); setv(p, 'tp', '', (-26, -42, -40, -34), w); setv(p, 'tx', '', (2, 10, 14, 6), w)
    return p


@anim('hurt', 1.0, 'once', [(0.06, ev('hurt', 'chest_fx'))], detail=0.35)
def hurt(t):
    p = stand(); h = K(t, (0, 0), (0.10, 1), (0.24, 0.72), (0.45, 0.32), (1.0, 0))
    p.add(body_pitch=7 * h, body_z=13 * h, body_y=-10 * h, body_roll=-3.4 * h, chest_yaw=6 * h, chest_pitch=4 * h, fold=-0.22 * h, flap=8 * h, mane=h, ring=0.4 * h)
    for k, y, j in (('C', 12, 30), ('R', -20, 38), ('L', 24, 34)):
        setv(p, 'np', k, (9, 16, 10, -14), h); p.add(**{f'head_yaw_{k}': y * h, f'ny2_{k}': y * 0.6 * h, f'head_pitch_{k}': 13 * h, f'head_roll_{k}': y * 0.6 * h, f'jaw_{k}': j * h, f'shake_{k}': 1.2 * h})
    p.add(ears_L=-1.0 * h, tr_yaw=7 * h); setv(p, 'tp', '', (-6, -10, -6, 0), h); setv(p, 'ty', '', (4, 9, 13, 16), h)
    return p


@anim('stagger', 3.25, 'once', [(0.05, shake(0.6, 0.4)), (0.82, ev('footstep', 'right_foot_fx') + shake(0.9, 0.5)), (1.5, ev('footstep', 'left_foot_fx') + shake(0.7, 0.4)), (2.7, ev('footstep', 'right_foot_fx') + shake(0.3, 0.3))], detail=0.6)
def stagger(t):
    p = stand(); a = K(t, (0, 0), (0.22, 1), (0.8, 0.85), (1.5, 0.35), (2.4, 0.1), (3.25, 0))
    p.add(body_pitch=K(t, (0, 0), (0.25, 13), (0.9, 3), (1.4, -9), (2.1, -2), (3.25, 0)), body_roll=K(t, (0, 0), (0.35, -8), (0.95, 7), (1.6, -3.5), (2.4, 1), (3.25, 0)), body_z=K(t, (0, 0), (0.8, 34), (1.6, 30), (2.6, 4), (3.25, 0)),
          body_x=K(t, (0, 0), (0.6, 16), (1.4, -9), (2.4, 0), (3.25, 0)), body_y=K(t, (0, 0), (0.3, -4), (0.86, -34), (1.3, -14), (1.55, -26), (2.2, -8), (3.25, 0)), chest_yaw=K(t, (0, 0), (0.4, 9), (1.2, -7), (2.2, 0)))
    p.add(foot_z_R=K(t, (0.25, 0), (0.80, 66), (2.15, 66), (2.7, 0)), foot_y_R=30 * hump(t, 0.25, 0.5, 0.55, 0.80) + 24 * hump(t, 2.1, 2.4, 2.45, 2.7), foot_z_L=K(t, (0.95, 0), (1.5, 26), (2.75, 26), (3.15, 0)), foot_y_L=22 * hump(t, 0.95, 1.2, 1.25, 1.5) + 14 * hump(t, 2.75, 2.92, 2.96, 3.15),
          heel_R=22 * hump(t, 0.2, 0.42, 0.5, 0.78), foot_x_R=12 * hump(t, 0.3, 0.8, 2.1, 2.7))
    p.add(fold=-K(t, (0, 0), (0.4, 0.62), (1.1, 0.42), (1.7, 0.26), (3.0, 0)), flap_R=K(t, (0, 0), (0.45, 14), (1.0, -22), (1.8, 0)), flap_L=K(t, (0, 0), (0.45, -16), (1.0, 10), (1.8, 0)), flutter=3 * a, flutter_phase=t * 8, mane=0.7 * a)
    for k, y, d in (('C', 10, 0.0), ('R', -26, 0.08), ('L', 28, 0.14)):
        e = K(t, (0, 0), (0.3 + d, 1), (0.9 + d, -0.7), (1.6 + d, 0.35), (2.5, 0), (3.25, 0))
        setv(p, 'np', k, (6, 14, 4, -18), e); setv(p, 'ny', k, (0, y * 0.3, y * 0.6, y * 0.5), e)
        p.add(**{f'head_yaw_{k}': y * e, f'head_pitch_{k}': 14 * e, f'head_roll_{k}': 0.8 * y * e, f'jaw_{k}': K(t, (0, 0), (0.25 + d, 32), (1.0, 14), (1.8, 6), (3.0, 0))})
    p.add(ears_L=-a, tr_yaw=K(t, (0, 0), (0.5, -12), (1.2, 12), (2.2, 0))); setv(p, 'tp', '', (-8, -12, -8, 0), a); setv(p, 'ty', '', (0, -10, -16, -20), K(t, (0, 0), (0.6, 1), (1.3, -0.8), (2.3, 0)))
    return p


@anim('death', 9.0, 'hold', [(0.2, ev('roar', MOUTH['C'], 0.8)), (2.55, ev('footstep', 'right_foot_fx') + shake(0.8, 0.5)), (4.05, shake(2.6, 1.4) + shock(20) + knock(16, 1.4)), (4.75, shake(0.8, 0.5) + ev('dust', MOUTH['L'])), (5.2, shake(0.9, 0.5) + ev('dust', MOUTH['R'])), (6.3, shake(1.4, 0.8) + ev('dust', MOUTH['C'])), (6.5, glow('normal', 0.0, 2.0) + glow('charge', 0.0, 2.0))], detail=0.75)
def death(t):
    p = Pose(fold=1.0); r = hump(t, 0.0, 0.5, 1.1, 1.8); f = ramp(t, 2.6, 4.05) ** 1.5; dn = f
    p.add(body_pitch=K(t, (0, 0), (0.5, 12), (1.6, -5), (2.5, 5), (4.05, -14), (4.35, -11), (5, -12)), body_roll=K(t, (0, 0), (0.8, -5), (1.7, 7), (2.6, -3), (4.05, 11), (4.5, 9), (5, 9.5)),
          body_y=K(t, (0, 0), (0.5, 4), (1.3, -22), (2.0, -12), (2.6, -34), (4.05, -136), (4.28, -128), (4.6, -134), (9, -135)), body_x=K(t, (0, 0), (1.0, 12), (1.9, -10), (2.7, 6), (4.05, 20), (9, 20)), body_z=K(t, (0, 0), (1.2, 14), (2.6, 4), (4.05, -26), (9, -28)))
    p.add(foot_z_R=K(t, (1.9, 0), (2.5, 34), (3.2, 34), (4.05, 10)), foot_y_R=20 * hump(t, 1.9, 2.15, 2.25, 2.5), foot_x_R=44 * f, foot_x_L=40 * f, foot_z_L=-40 * f, foot_z=-14 * f, meta=27 * f, knee_out=60 * ramp(t, 2.3, 3.9))
    p['fold'] = K(t, (0, 1), (0.6, 0.35), (1.6, 0.62), (2.6, 0.42), (4.05, 0.05), (5.0, 0.10), (9, 0.10))
    fl = K(t, (0, 0), (0.6, 20), (1.6, -8), (2.7, 30), (3.7, 40), (4.3, -40), (4.62, -31), (5.1, -46), (9, -48))
    p.add(flap_R=fl - 3 * f, flap_L=fl + 5 * f, flap2=-9 * f, flap3=-9 * f + hit(t, 4.25, 6, 2, 4), sweep=-10 * f, flutter=4 * hump(t, 3.0, 3.7, 3.9, 4.8), flutter_phase=t * 8, mane=r - 0.4 * f, ring=0.8 * r - 0.35 * f, core_open=0.8 * r, core=r)
    drop = dict(L=(3.7, 4.75), R=(4.2, 5.2), C=(4.6, 6.3))
    pose = dict(C=((-46, -104, -108, -34), (2, 8, 14, 24), 30, 9, -9), R=((-24, -86, -90, -20), (-6, -14, -20, -34), -44, 13, 10), L=((-28, -96, -108, -30), (6, 14, 22, 36), 46, 8, -12))
    for k, (a, b) in drop.items():
        w = ramp(t, a, b) ** 1.6; e = hump(t, 0.0, 0.5, 1.1, 1.9); sw = hump(t, 1.4, 2.2, a, b)
        N, Y, hy, hp, hr = pose[k]; d = dict(C=0, R=2.0, L=4.0)[k]
        setv(p, 'np', k, (12, 24, 22, 30), e); setv(p, 'np', k, (-8, -18, -20, -14), sw); setv(p, 'np', k, N, w); setv(p, 'ny', k, Y, w)
        setv(p, 'ny', k, (2, 7, 11, 8), sw * np.sin(t * 2.6 + d))
        p.add(**{f'head_pitch_{k}': 42 * e - 16 * sw + hp * w, f'head_yaw_{k}': hy * w + 10 * sw * np.sin(t * 2.6 + d - 0.7), f'head_roll_{k}': hr * w, f'jaw_{k}': 46 * e + 12 * sw + (13 if k != 'C' else 3) * w, f'shake_{k}': 1.5 * e})
    p.add(ears_L=1.2 * r - 1.1 * f, tr_pitch=-8 * r - 12 * f, tsway=9 * hump(t, 0.3, 1, 3, 4.2), tswayph=t * 3.4, tclose=-0.5 * f); setv(p, 'tp', '', (-10, -18, -10, 6), r); setv(p, 'tp', '', (6, 6, 12, 30), f); setv(p, 'ty', '', (6, 16, 26, 34), f)
    return p


@anim('regeneration', 7.0, 'once', [(0.6, glow('charge', 0.7, 1.2) + ev('heal_start', 'chest_fx')), (2.0, ev('heal_pulse', 'chest_fx')), (3.0, ev('heal_pulse', 'chest_fx')), (4.0, ev('heal_pulse', 'chest_fx')), (4.9, ev('heal_burst', 'chest_fx') + shake(0.7, 0.6) + glow('charge', 0.0, 1.4))])
def regeneration(t):
    p = stand(); w = hump(t, 0.2, 1.6, 4.4, 5.1); b = hump(t, 4.55, 5.0, 5.4, 6.8); pl = (0.5 - 0.5 * np.cos(TAU * (t - 1.5))) * hump(t, 1.4, 1.6, 4.3, 4.6)
    p.add(body_y=-52 * w + 3 * pl + 7 * b, body_pitch=-6 * w + 9 * b, chest_pitch=-5 * w + 2.5 * pl + 6 * b, breath=3.0 * pl + 2 * b, core=2.2 * pl + 2 * b, core_open=0.4 * w + 0.6 * pl + 0.9 * b, ring=-0.35 * w + 0.5 * pl + 1.0 * b, mane=0.4 * pl + b)
    p.add(fold=-0.44 * b, flap=5 * w + 7 * b, sweep=6 * w)
    for i, (k, s) in enumerate((('C', 0), ('R', 1), ('L', -1))):
        setv(p, 'np', k, ((2, -18, -70, -92) if k == 'C' else (-4, -40, -78, -62)), w); setv(p, 'ny', k, (0, 8 * s, 30 * s, 50 * s), w); setv(p, 'np', k, (6, 14, 12, 14), b)
        p.add(**{f'head_pitch_{k}': (-46 if k == 'C' else -26) * w + 16 * b + 3 * pl, f'head_yaw_{k}': 58 * s * w, f'jaw_{k}': 9 * pl + 24 * b, f'nwave_{k}': 2 * w, f'nphase_{k}': t * 5 + i})
    p.add(ears_L=-0.7 * w + 1.3 * b, tr_pitch=-3 * w); setv(p, 'tp', '', (-4, -16, -4, 10), w); setv(p, 'tx', '', (0, -2, -5, -9), w)
    return p


# --------------------------------------------------------------------------- 6. flight
FL, HV = 2.5, 2.0


def flight_pose(t, T=FL):
    p = fly(); flaps(p, t, T, up=46, down=-32, bob=13); u = t / T
    p.add(body_pitch=1.8 * np.cos(TAU * u - 0.6), chest_pitch=2.0 * np.cos(TAU * u - 1.1), breath=S(t, T, 0.8), flutter=1.6, flutter_phase=TAU * 3 * u, thigh=2 * np.cos(TAU * u - 1.4), shin=3 * np.cos(TAU * u - 2.0), footp=5 * np.cos(TAU * u - 2.4))
    for i, k in enumerate(ALL): p.add(**{f'nwave_{k}': (4.5, 7.0, 8.0)[i], f'nphase_{k}': TAU * u + 1.8 + i * 2.1, f'nsway_{k}': (2.5, 5.0, 6.0)[i], f'nswayph_{k}': TAU * u + i * 2.0, f'head_pitch_{k}': (3, 5, 6)[i] * np.cos(TAU * u - 2.4 - i * 2.1)})
    p.add(ears_L=-0.6, twave=5, tphase=TAU * u - 0.9, tsway=4.5, tswayph_R=TAU * u, tswayph_L=TAU * u + 1.6)
    return p


def hover_pose(t, T=HV):
    p = hov(); flaps(p, t, T, up=44, down=-38, bob=17, sweep=19, twist=17, tuck=1.15); u = t / T
    p.add(body_pitch=2.2 * np.cos(TAU * u - 0.5), chest_pitch=2.4 * np.cos(TAU * u - 1.0), breath=S(t, T, 0.8), body_z=5 * np.cos(TAU * u), flutter=1.8, flutter_phase=TAU * 3 * u, thigh=4 * np.cos(TAU * u - 1.5), shin=-5 * np.cos(TAU * u - 1.9), ankle=4 * np.cos(TAU * u - 2.3), footp=6 * np.cos(TAU * u - 2.6))
    for i, k in enumerate(ALL): p.add(**{f'nwave_{k}': (4.5, 7.0, 8.0)[i], f'nphase_{k}': TAU * u + 1.4 + i * 2.1, f'nsway_{k}': (3.0, 5.0, 6.0)[i], f'nswayph_{k}': TAU * u + i * 2.0, f'head_pitch_{k}': (3, 5, 6)[i] * np.cos(TAU * u - 2.2 - i * 2.1)})
    p.add(twave=6, tphase=TAU * u - 0.6, tsway=6, tswayph_R=TAU * u, tswayph_L=TAU * u + 1.9)
    return p


WIND = lambda a: ev('wing_beat', 'left_wing_fx', a) + ev('wing_beat', 'right_wing_fx', a)


@anim('takeoff', 4.5, 'once', [(1.42, ev('launch', 'ground_impact_fx') + shake(1.8, 0.9) + shock(18) + knock(14, 1.3) + WIND(1.6)), (3.05, WIND(1.0) + shake(0.5, 0.4))], ground=False, detail=0.7)
def takeoff(t):
    a = stand(); b = flight_pose(np.zeros_like(t)); p = blend(a, b, ramp(t, 2.2, 4.5))
    p['air'] = ramp(t, 1.55, 2.05); p['fold'] = K(t, (0, 1), (0.25, 0.98), (0.95, 0.0), (4.5, 0)); p['floor'] = 1 - ramp(t, 1.40, 2.1)
    h = hov()
    for n in ('thigh', 'shin', 'ankle', 'footp', 'toe', 'splay'): p[n] = h[n] + (b[n] - h[n]) * ramp(t, 2.2, 4.0)
    q = 1 - ramp(t, 2.2, 4.5)
    # crouch -> hold -> explode upwards
    p.add(body_y=K(t, (0, 0), (0.85, -64), (1.14, -68), (1.36, -20), (1.58, 48), (2.1, 30), (2.7, 6), (4.5, 0)), body_pitch=K(t, (0, 0), (0.9, -9), (1.14, -10), (1.6, 17), (2.4, 16), (3.4, 4), (4.5, 0)), body_z=K(t, (0, 0), (1.0, 12), (1.6, -12), (3, 0)),
          heel=K(t, (1.12, 0), (1.45, 58), (1.7, 64), (2.2, 40), (2.6, 0)), thigh=K(t, (1.4, -14), (2.3, -6), (3.2, 0)), chest_pitch=K(t, (0, 0), (1.0, 5), (1.5, -5), (2.4, 0)))
    v = K(t, (0, 0), (0.45, 16), (1.12, 62), (1.20, 62), (1.60, -44), (1.78, -46), (2.42, 48), (2.60, 50), (3.22, -34), (3.4, -34), (4.5, 0))
    lag = lambda d, *kv: K(t - d, *kv)
    kv = ((0.45, 0), (1.12, 1), (1.20, 1), (1.60, -1), (1.78, -1), (2.42, 0.9), (2.60, 0.9), (3.22, -0.8), (3.4, -0.8), (4.35, 0))
    p.add(flap=v, flap2=14 * lag(0.10, *kv), flap3=18 * lag(0.17, *kv), flap4=8 * lag(0.23, *kv), flap5=11 * lag(0.30, *kv), sweep=K(t, (0.4, 0), (1.1, -8), (1.45, 16), (1.9, -4), (2.5, -8), (3.0, 10), (4.5, 0)), twist=K(t, (0.6, 0), (1.1, 8), (1.4, -14), (1.9, 6), (2.5, 6), (3.0, -9), (4.5, 0)),
          billow=K(t, (1.1, 0), (1.4, 15), (1.9, -6), (2.5, -3), (3.0, 10), (4.5, 0)), elbow=30 * hump(t, 1.75, 2.1, 2.15, 2.5) + 26 * hump(t, 3.4, 3.8, 3.85, 4.4), wrist=-38 * hump(t, 1.75, 2.1, 2.15, 2.5) - 34 * hump(t, 3.4, 3.8, 3.85, 4.4))
    for i, k in enumerate(ALL):
        up = hump(t, 0.95 + 0.05 * i, 1.5 + 0.05 * i, 2.2, 3.6); lo = hump(t, 0.1, 0.8, 1.05, 1.4)
        setv(p, 'np', k, (-8, -20, -10, 12), lo); setv(p, 'np', k, (6, 10, 16, 20), up); p.add(**{f'head_pitch_{k}': 12 * lo + 22 * up, f'jaw_{k}': 26 * hump(t, 1.2, 1.45, 1.8, 2.4)})
    p.add(ears_L=0.9 * hump(t, 0.2, 0.7, 1.2, 1.7), mane=hump(t, 0.6, 1.2, 1.8, 2.8), ring=0.6 * hump(t, 0.6, 1.2, 1.8, 2.8), tr_pitch=K(t, (0, 0), (0.95, -12), (1.55, 14), (2.6, 0))); setv(p, 'tp', '', (6, 12, 10, 6), hump(t, 1.2, 1.7, 2.1, 3.4)); setv(p, 'tp', '', (-6, -16, -14, -10), hump(t, 0.2, 0.9, 1.1, 1.6))
    return p


@anim('flight', FL, 'loop', [(0.55, WIND(0.8))], ground=False, detail=0.7)
def flight(t):
    return flight_pose(t)


@anim('fast_flight', 1.5, 'loop', [(0.35, WIND(1.2))], ground=False)
def fast_flight(t):
    T = 1.5; u = t / T; p = fly(-31); flaps(p, t, T, up=40, down=-34, bob=10, tuck=1.2, sweep=11, twist=12)
    p.add(sweep=-9, elbow=6, wrist=-8, body_pitch=2.2 * np.cos(TAU * u - 0.6), chest_pitch=2 * np.cos(TAU * u - 1.1), thigh=-8, shin=-4, nclose=0.22, breath=S(t, T, 0.9), flutter=2.4, flutter_phase=TAU * 3 * u)
    setv(p, 'np', '', (-6, -12, -10, 2))
    for i, k in enumerate(ALL): p.add(**{f'nwave_{k}': 2.4, f'nphase_{k}': TAU * u + 1.8 + i * 0.5, f'nsway_{k}': 1.6, f'nswayph_{k}': TAU * u + i * 2.0, f'head_pitch_{k}': 4 + 2 * np.cos(TAU * u - 2.4), f'jaw_{k}': (3, 14, 4)[i] + 3 * np.cos(TAU * u - i)})
    p.add(ears_L=-1.0, twave=5.5, tphase=TAU * u - 0.9, tsway=4, tswayph_R=TAU * u, tswayph_L=TAU * u + 1.6, tclose=0.35); setv(p, 'tp', '', (-4, -6, -6, -4))
    return p


@anim('glide', 6.0, 'loop', ground=False)
def glide(t):
    T = 6.0; p = fly(-25); u = t / T
    p.add(flap=9 + S(t, T, 3.4), flap2=4 + S(t, T, 2.4, 1, -0.7), flap3=5 + S(t, T, 3, 1, -1.2), flap4=3, flap5=5 + S(t, T, 3, 2, -1.6), flap_R=S(t, T, 2.6, 1, 1.0), flap_L=-S(t, T, 2.6, 1, 1.0), twist=S(t, T, 2, 2), billow=7 + S(t, T, 2, 3), spread=0.6, sweep=3,
          flutter=3.4, flutter_phase=TAU * 7 * u, body_roll=S(t, T, 4.5), body_y=S(t, T, 6, 1, 0.9), body_yaw=S(t, T, 2.2, 1, -0.6), body_pitch=S(t, T, 1.6, 2), breath=S(t, T, 0.8, 2))
    drift(p, t, T, 0.9); p.add(head_yaw_L=KL(t, T, (0, 0), (1.4, 24), (2.8, 22), (4.0, 0)), head_pitch_L=KL(t, T, (0, 0), (1.4, -18), (2.8, -16), (4.0, 0)), head_roll_L=KL(t, T, (0, 0), (1.6, 12), (2.8, -8), (4.0, 0)), head_yaw_R=KL(t, T, (0, 0), (2.8, 0), (3.5, -26), (4.8, -22), (5.7, 0)), ears_L=-0.5)
    return p


@anim('hover', HV, 'loop', [(0.45, WIND(1.0) + ev('wind', 'ground_impact_fx', 8))], ground=False, detail=0.7)
def hover(t):
    return hover_pose(t)


@anim('ascend', 1.75, 'loop', [(0.4, WIND(1.3))], ground=False)
def ascend(t):
    T = 1.75; u = t / T; p = fly(9); flaps(p, t, T, up=56, down=-44, bob=20, sweep=15, twist=14, tuck=1.3)
    p.add(body_pitch=2.6 * np.cos(TAU * u - 0.6), chest_pitch=2.6 * np.cos(TAU * u - 1.1), thigh=6 + 4 * np.cos(TAU * u - 1.5), shin=-4, breath=S(t, T, 0.9), flutter=1.6, flutter_phase=TAU * 3 * u)
    setv(p, 'np', '', (16, 26, 30, 30)); p.add(head_pitch=30)
    for i, k in enumerate(ALL): p.add(**{f'nwave_{k}': 3, f'nphase_{k}': TAU * u + 1.5 + i * 0.5, f'nsway_{k}': 2, f'nswayph_{k}': TAU * u + i * 2.0})
    p.add(ears_L=-0.7, twave=6, tphase=TAU * u - 0.8, tsway=4, tswayph_R=TAU * u, tswayph_L=TAU * u + 1.6); setv(p, 'tp', '', (30, 34, 26, 12)); p['tr_pitch'] = 14
    return p


def dive_pose(t, T=2.0):
    u = t / T; p = fly(-58); p.update(fold=0.36, neck_follow=0.0, tail_follow=0.0)
    p.add(splay=3, flap=-34 + 1.6 * np.sin(TAU * 2 * u), flap2=4, flap3=5 + 1.8 * np.sin(TAU * 2 * u - 1), sweep=-22, twist=3, thigh=-14, shin=-10, nclose=0.36, flutter=5.0, flutter_phase=TAU * 4 * u, billow=4, body_roll=S(t, T, 2.4), body_y=S(t, T, 3, 2), breath=S(t, T, 0.5))
    for k in ALL: setv(p, 'np', k, ((-36, -46, -44, -36) if k == 'C' else (-28, -34, -38, -30))); p.add(**{f'head_pitch_{k}': -26 + S(t, T, 1.2, 2, ord(k)), f'jaw_{k}': 6 + S(t, T, 3, 2, ord(k))})
    p.add(ears_L=-1.3, twave=4, tphase=TAU * 2 * u, tsway=4, tswayph_R=TAU * u, tswayph_L=TAU * u + 1.6, tclose=0.10); setv(p, 'tp', '', (-26, -24, -26, -24)); p['tr_pitch'] = -46
    return p


@anim('dive', 2.0, 'loop', [(0.0, ev('dive_trail', 'left_wing_fx') + ev('dive_trail', 'right_wing_fx'))], ground=False)
def dive(t):
    return dive_pose(t)


def turning(t, sg):
    """sg = +1 banks into the creature's left."""
    p = flight_pose(t); hi, lo = ('R', 'L') if sg > 0 else ('L', 'R')
    p.add(body_roll=27 * sg, body_yaw=9 * sg, chest_yaw=5 * sg, **{f'flap_{hi}': 9, f'flap_{lo}': -10, f'sweep_{lo}': -8, f'elbow_{lo}': 7, f'wrist_{lo}': -10, f'twist_{hi}': 5, f'twist_{lo}': -5})
    for k in ALL: setv(p, 'ny', k, (4, 12, 22, 28), sg); p.add(**{f'head_yaw_{k}': 34 * sg, f'head_roll_{k}': 7 * sg})
    setv(p, 'ty', '', (0, 8, 18, 24), sg); p.add(tr_yaw=4 * sg, tr_pitch=-5)
    return p


@anim('turn_left', FL, 'loop', [(0.55, WIND(0.8))], ground=False)
def turn_left(t): return turning(t, 1)


@anim('turn_right', FL, 'loop', [(0.55, WIND(0.8))], ground=False)
def turn_right(t): return turning(t, -1)


@anim('air_brake', 2.5, 'once', [(0.55, WIND(1.8) + ev('wind', 'chest_fx', 16) + shake(0.6, 0.5))], ground=False, detail=0.7)
def air_brake(t):
    z = np.zeros_like(t); p = blend(flight_pose(z), hover_pose(z), ramp(t, 0.5, 2.5)); w = hump(t, 0.0, 0.55, 1.25, 2.4)
    p.add(body_pitch=38 * w, body_y=K(t, (0, 0), (0.6, 14), (1.2, -10), (2.5, 0)), body_z=16 * w, flap=K(t, (0, 0), (0.55, -20), (0.8, -30), (1.35, -58), (2.5, 0)), sweep=34 * w, twist=26 * w, billow=17 * hump(t, 0.15, 0.55, 1.1, 1.9), flap2=8 * w, flap3=11 * w, flap5=8 * w, spread=w, flutter=4 * w, flutter_phase=t * 9,
          thigh=46 * w, shin=16 * w, ankle=-8 * w, footp=22 * w, toe=-26 * w)
    for k in ALL: setv(p, 'np', k, (10, 14, -6, -22), w); p.add(**{f'head_pitch_{k}': -9 * w, f'jaw_{k}': 14 * w})
    p.add(ears_L=1.6 * w, tr_pitch=24 * w, mane=w); setv(p, 'tp', '', (22, 26, 18, 6), w); setv(p, 'tx', '', (0, 6, 12, 14), w)
    return p


@anim('aerial_roar', 4.0, 'once', [(0.0, WIND(1.0)), (1.05, ev('roar', MOUTH['C'], 1.0) + ev('roar', MOUTH['R'], 0.9) + ev('roar', MOUTH['L'], 1.15) + shake(1.3, 1.9)), (2.4, WIND(1.0))], ground=False)
def aerial_roar(t):
    p = hover_pose(t); i = hump(t, 0.1, 0.8, 0.9, 1.1); r = hump(t, 0.95, 1.2, 2.8, 3.5)
    p.add(body_pitch=8 * i + 9 * r, chest_pitch=5 * i - 3 * r, breath=2.4 * i, core_open=r, core=r, ring=r, mane=1.1 * r, thigh=12 * r, shin=-14 * r, toe=-18 * r, sweep=10 * r)
    for k, d, ya in (('C', 0.0, 0), ('R', 0.08, -24), ('L', 0.14, 24)):
        r2 = hump(t, 0.95 + d, 1.2 + d, 2.8 + d, 3.5)
        setv(p, 'np', k, (8, 18, 6, -14), i); setv(p, 'np', k, (-4, -4, 12, 24), r2); p.add(**{f'jaw_{k}': 50 * r2, f'head_pitch_{k}': -10 * i + 30 * r2, f'head_yaw_{k}': ya * r2, f'ny3_{k}': ya * 0.5 * r2, f'shake_{k}': 1.5 * r2})
    p.add(ears_L=1.5 * r); setv(p, 'tp', '', (4, 8, 4, -6), r); setv(p, 'tx', '', (0, 6, 14, 18), r)
    return p


LANDED = lambda s, r, k: shake(s, 1.0) + shock(r) + knock(int(r * 0.8), k) + ev('dust', 'left_foot_fx') + ev('dust', 'right_foot_fx')


@anim('landing', 4.5, 'once', [(0.75, WIND(1.4)), (1.6, WIND(1.5)), (2.15, ev('touchdown', 'ground_impact_fx') + LANDED(1.5, 14, 1.0))], ground=False, detail=0.7)
def landing(t):
    z = np.zeros_like(t); a = flight_pose(z); b = stand(); p = blend(a, b, ramp(t, 1.7, 3.4)); fl = 1 - ramp(t, 1.9, 2.4); w = hump(t, 0.1, 0.9, 1.7, 2.3); TD = 2.15
    p['floor'] = ramp(t, 1.65, TD); p['air'] = 1 - ramp(t, 1.80, TD); p['fold'] = K(t, (0, 0), (2.5, 0.0), (3.9, 1.0), (4.5, 1.0))
    p.add(body_pitch=30 * w + K(t, (1.8, 0), (2.35, -10), (2.9, -4), (3.8, 0)), body_y=K(t, (0, 0), (0.8, 30), (1.7, 22), (TD, 2), (2.42, -58), (2.75, -44), (3.1, -48), (4.2, 0)), body_z=K(t, (0, 0), (1.2, 14), (2.4, -10), (3.6, 0)), chest_pitch=hit(t, TD, -7, 1.4, 3.2))
    kv = ((0, 0.9), (0.55, -0.75), (0.72, -0.8), (1.18, 0.95), (1.30, 0.95), (1.78, -0.9), (2.0, -0.7), (2.45, 0.5), (3.2, 0))
    lag = lambda d: K(t - d, *kv); base0 = 48 * 0 + 1
    p['flap'] = 40 * lag(0) + K(t, (0, 6), (2.6, 10), (3.6, 0)); p['flap2'] = 14 * lag(0.10); p['flap3'] = 17 * lag(0.17); p['flap4'] = 7 * lag(0.23); p['flap5'] = 10 * lag(0.30)
    p['sweep'] = 26 * w + 6 * lag(0.2) * fl; p['twist'] = 18 * w - 6 * lag(0.25) * fl; p['billow'] = 13 * hump(t, 0.2, 0.5, 0.6, 1.0) + 15 * hump(t, 1.3, 1.6, 1.8, 2.3); p['elbow'] = 24 * hump(t, 0.75, 1.0, 1.02, 1.25) * 1.0; p['wrist'] = -30 * hump(t, 0.75, 1.0, 1.02, 1.25); p['root_roll'] = 4 * lag(0.05); p['fingers'] = 0
    for n in ('flap', 'flap2', 'flap3', 'flap4', 'flap5', 'sweep', 'twist', 'billow', 'elbow', 'wrist', 'root_roll', 'fingers', 'flutter'): p[n] = a[n] + (p[n] - a[n]) * ramp(t, 0, 0.4)   # leave the flight pose exactly
    # legs swing forward, toes spread, then take the whole weight
    g = hump(t, 0.5, 1.5, 1.85, 2.2)
    p.add(thigh=92 * g, shin=2 * g, ankle=18 * g, footp=60 * g, toe=-30 * g, toe_spread=2.0 * g)
    for i, k in enumerate(ALL):
        imp = K(t, (TD, 0), (2.42 + 0.05 * i, 1), (2.85, -0.25), (3.3, 0)); setv(p, 'np', k, (8, 10, -12, -26), w); setv(p, 'np', k, (-10, -22, -18, -4), imp)
        p.add(**{f'head_pitch_{k}': -14 * w - 8 * imp, f'jaw_{k}': 12 * w + 10 * np.maximum(imp, 0)})
    p.add(ears_L=1.2 * w, mane=w + hump(t, TD, 2.4, 2.6, 3.4), tr_pitch=22 * w - 16 * hump(t, 2.0, 2.4, 2.8, 3.8)); setv(p, 'tp', '', (18, 22, 14, 4), w); setv(p, 'tp', '', (-14, -26, -16, -6), hump(t, 1.95, 2.3, 2.6, 3.6)); setv(p, 'tx', '', (0, 6, 10, 10), w)
    return p


@anim('heavy_landing', 5.0, 'once', [(0.70, ev('touchdown', 'ground_impact_fx') + shake(3.2, 1.8) + shock(30) + knock(26, 2.2) + ev('dust', 'left_foot_fx') + ev('dust', 'right_foot_fx') + ev('crater', 'ground_impact_fx', 7)), (1.0, ev('wind', 'chest_fx', 20)), (2.6, ev('roar', MOUTH['C'], 0.9))], ground=False, detail=0.65)
def heavy_landing(t):
    z = np.zeros_like(t); p = blend(dive_pose(z), stand(), ramp(t, 0.22, 0.72)); TD = 0.70
    p['floor'] = ramp(t, 0.40, TD); p['air'] = 1 - ramp(t, 0.45, TD); p['fold'] = K(t, (0, 0.36), (0.45, 0.0), (1.9, 0.0), (3.6, 1.0), (5, 1))
    p['neck_follow'] = K(t, (0, 0), (0.7, 0.35)); p['tail_follow'] = p['neck_follow']
    p.add(body_y=K(t, (0, 0), (0.45, 40), (TD, 0), (0.92, -84), (1.15, -72), (1.45, -78), (2.1, -68), (3.6, 0)), body_pitch=K(t, (0, 0), (0.4, 20), (TD, 4), (0.95, -14), (1.6, -11), (2.4, 5), (3.4, 0)), body_z=K(t, (0, 0), (0.95, -18), (2.2, -10), (3.6, 0)), chest_pitch=hit(t, TD, -10, 1.5, 3),
          foot_x=26 * hump(t, 0.5, 0.75, 2.4, 3.4), knee_out=34 * hump(t, 0.6, 0.95, 1.8, 3.2), foot_z=-14 * hump(t, 0.5, 0.75, 2.4, 3.4), thigh=70 * hump(t, 0.12, 0.45, 0.5, 0.75), shin=10 * hump(t, 0.12, 0.45, 0.5, 0.75), footp=50 * hump(t, 0.12, 0.45, 0.5, 0.75), toe=-26 * hump(t, 0.1, 0.4, 0.6, 0.9), toe_spread=2 * hump(t, 0.4, 0.7, 2, 3))
    s = K(t, (0, 0), (0.42, 1), (0.60, 1), (0.98, -1), (1.3, -0.72), (2.0, -0.4), (2.7, 0.5), (3.6, 0)); L = lambda d: K(t - d, (0, 0), (0.42, 1), (0.60, 1), (0.98, -1), (1.3, -0.72), (2.0, -0.4), (2.7, 0.5), (3.6, 0))
    p.add(flap=46 * s, flap2=15 * L(0.07), flap3=20 * L(0.13), flap4=8 * L(0.18), flap5=12 * L(0.24), sweep=22 * hump(t, 0.2, 0.6, 1.2, 2.4), twist=-10 * hump(t, 0.6, 0.85, 1, 1.6), billow=18 * hump(t, 0.6, 0.8, 0.95, 1.5), flutter=4.5 * hump(t, 0.8, 1.0, 1.4, 2.6), flutter_phase=t * 9)
    for i, k in enumerate(ALL):
        imp = K(t, (0.62, 0), (0.98 + 0.05 * i, 1), (1.5, 0.75), (2.1, 0.35), (2.7, 0), (5, 0)); up = hump(t, 2.0 + 0.12 * i, 2.7 + 0.12 * i, 3.1, 4.4)
        setv(p, 'np', k, (-16, -38, -30, 4), imp); setv(p, 'np', k, (4, 10, 14, 20), up)
        p.add(**{f'head_pitch_{k}': -10 * imp + 24 * up, f'jaw_{k}': 14 * imp + 42 * up, f'shake_{k}': 1.2 * up})
    p.add(ears_L=1.3 * hump(t, 2.1, 2.7, 3.2, 4.2) - 0.8 * hump(t, 0.6, 0.9, 1.3, 2), mane=1.3 * hump(t, 0.6, 0.9, 1.4, 2.6), ring=0.9 * hump(t, 0.6, 0.9, 1.4, 2.6), core_open=0.8 * hump(t, 2.0, 2.6, 3.2, 4.2), tr_pitch=-20 * hump(t, 0.6, 0.95, 1.4, 2.8)); setv(p, 'tp', '', (-18, -34, -26, -8), hump(t, 0.62, 0.98, 1.3, 2.8)); setv(p, 'tx', '', (0, 8, 16, 20), hump(t, 0.62, 0.98, 1.6, 3.2))
    return p


def spread_stand():
    p = Pose(fold=0.0, flap=17.0, flap2=5.0, flap3=6.0, flap5=5.0, sweep=8.0, body_pitch=3.0, chest_pitch=2.0, ring=0.3); return p


@anim('wing_unfold', 2.25, 'hold', [(0.7, ev('wind', 'chest_fx', 10))], detail=0.7)
def wing_unfold(t):
    p = blend(stand(), spread_stand(), ramp(t, 0.35, 1.9)); p['fold'] = K(t, (0, 1), (0.25, 1.0), (1.35, 0.0), (2.25, 0))
    p.add(flap=K(t, (0, 0), (0.3, -4), (1.0, 14), (1.45, -7), (1.85, 2), (2.25, 0)), flap3=K(t, (0.8, 0), (1.35, 13), (1.75, -6), (2.25, 0)), flap5=K(t, (0.9, 0), (1.5, 14), (1.9, -5), (2.25, 0)), billow=K(t, (0.8, 0), (1.3, 11), (1.8, -3), (2.25, 0)), body_y=K(t, (0, 0), (0.35, -10), (1.1, 6), (2.25, 0)), mane=0.6 * hump(t, 0.5, 1.1, 1.3, 2.1), ears_L=0.8 * hump(t, 0.4, 0.9, 1.2, 2.0))
    for k in ALL: setv(p, 'np', k, (4, 8, 6, 2), hump(t, 0.3, 1.1, 1.3, 2.2))
    return p


@anim('wing_fold', 2.25, 'once', [(1.7, ev('wind', 'chest_fx', 5))], detail=0.7)
def wing_fold(t):
    p = blend(spread_stand(), stand(), ramp(t, 0.3, 1.9)); p['fold'] = K(t, (0, 0), (0.2, 0.0), (1.65, 1.0), (2.25, 1))
    p.add(flap=K(t, (0, 0), (0.35, 9), (1.2, 4), (1.75, -4), (2.25, 0)), flap3=K(t, (0, 0), (0.5, -9), (1.2, 0), (2.25, 0)), body_y=K(t, (0, 0), (0.5, 4), (1.7, -8), (2.25, 0)), root_roll=K(t, (1.3, 0), (1.75, 4), (2.25, 0)), mane=0.3 * hump(t, 1.4, 1.7, 1.8, 2.2))
    return p


# --------------------------------------------------------------------------- 2 + 7. independent heads
def only_head(k):
    side = {'C': 'Center', 'R': 'Right', 'L': 'Left'}[k]
    return lambda n: n.startswith(f'{side}_Neck') or n in (f'{side}_Head', f'{side}_Jaw') or (k == 'L' and n.startswith('Left_Head_Ear'))


SIGN = {'C': 0, 'R': -1, 'L': 1}
COIL = {'C': (14, 26, -2, -34), 'R': (16, 24, -10, -36), 'L': (12, 24, 0, -32)}
AIM = {'C': (-10, -20, -14, 2), 'R': (-6, -20, -16, 4), 'L': (-10, -26, -20, 2)}


def coil(p, k, w, trem=0.0):
    setv(p, 'np', k, COIL[k], w); p.add(**{f'head_pitch_{k}': -8 * w, f'jaw_{k}': 7 * w, f'shake_{k}': trem})


def aim(p, k, w):
    setv(p, 'np', k, AIM[k], w); p.add(**{f'head_pitch_{k}': {'C': -11, 'R': -7, 'L': -10}[k] * w, f'jaw_{k}': 46 * w})
    if k == 'L': p.add(ears_L=1.1 * w)


def head_set(k, air=False):
    """Clips that only move one head. The _air set starts from the flight pose of the necks."""
    nm, O = FULL[k], only_head(k); m = MOUTH[k]; s = SIGN[k]; X = '_air' if air else ''; base = fly if air else stand; CH = f'charge_{nm}'

    @anim(f'{nm}_idle{X}', FL if air else 8.0, 'loop', only=O, detail=0.5)
    def head_idle(t): return flight_pose(t) if air else idle(t)

    @anim(f'{nm}_look{X}', 5.0, 'once', only=O, detail=0.35)
    def look(t):
        p = base(); T = 5.0
        kv = {'C': ((0.9, 24, 6, 0), (1.9, 26, 4, 0), (3.0, -24, 2, 0), (4.0, -22, 8, 0)), 'R': ((0.5, -30, -10, 5), (1.6, -26, -14, 0), (2.0, 14, 8, -4), (3.1, 10, 4, 0), (3.5, -38, 12, 6), (4.3, -30, 6, 0)),
              'L': ((0.8, 24, 22, 18), (1.7, 32, 16, -16), (2.6, 10, -24, 20), (3.5, 0, -28, -16), (4.2, 26, 8, 10))}[k]
        kv = [(0, 0, 0, 0), *kv, (T, 0, 0, 0)]
        y, h, r = (K(t, *[(a[0], a[i]) for a in kv]) for i in (1, 2, 3))
        p.add(**{f'head_yaw_{k}': y, f'ny3_{k}': 0.62 * y, f'ny2_{k}': 0.34 * y, f'ny1_{k}': 0.08 * y, f'head_pitch_{k}': h, f'np3_{k}': 0.5 * h, f'np2_{k}': 0.25 * h, f'head_roll_{k}': r})
        if k == 'L': p.add(ears_L=K(t, (0, 0), (0.7, 1.2), (1.5, 0.2), (2.5, 1.3), (3.6, 0.5), (5, 0)))
        if k == 'R': p.add(jaw_R=K(t, (0.4, 0), (0.7, 18), (1.7, 8), (2.2, 0), (3.4, 4), (3.7, 24), (4.6, 0)))
        return p

    @anim(f'{nm}_roar{X}', 3.0, 'once', [(0.62, ev('roar', m, {'C': 1.0, 'R': 0.9, 'L': 1.15}[k]) + shake(0.6, 1.3))], only=O, detail=0.35)
    def roar(t):
        p = base(); i, r = hump(t, 0.05, 0.5, 0.55, 0.75), hump(t, 0.55, 0.8, 2.0, 2.7)
        setv(p, 'np', k, (8, 18, 8, -16), i); setv(p, 'np', k, (-10, -12, 4, 14), r)
        p.add(**{f'jaw_{k}': 6 * i + 52 * r, f'head_pitch_{k}': -10 * i + 20 * r, f'head_yaw_{k}': 12 * s * r, f'shake_{k}': 1.7 * r, f'nsway_{k}': 2.4 * r, f'nswayph_{k}': t * 5})
        if k == 'L': p.add(ears_L=1.5 * r)
        return p

    @anim(f'{nm}_bite{X}', 1.5, 'once', [(0.52, ev('bite', m, 1.0))], only=O, detail=0.35)
    def bite(t):
        p = base(); i, r = hump(t, 0.0, 0.34, 0.36, 0.50), hump(t, 0.36, 0.54, 0.62, 1.35)
        setv(p, 'np', k, (16, 30, 6, -30), i); setv(p, 'np', k, ((-24, -58, -58, -12) if k == 'C' else (-14, -46, -52, -10)), r); setv(p, 'ny', k, (0, -14 * s, -22 * s, -10 * s), r)
        p.add(**{f'jaw_{k}': K(t, (0, 0), (0.34, 48), (0.48, 56), (0.54, 0), (0.60, 7), (0.7, 0), (1.5, 0)), f'head_pitch_{k}': -6 * i - 22 * r, f'head_yaw_{k}': -6 * s * r, f'head_roll_{k}': K(t, (0.52, 0), (0.64, 14), (0.78, -13), (0.92, 7), (1.1, 0))})
        return p

    @anim(f'storm_beam_{nm}_charge{X}', 2.0, 'hold', [(0.0, ev('charge_start', m) + glow(CH, 1.0, 1.8))], only=O, detail=0.5)
    def charge(t):
        p = base(); w = ramp(t, 0.0, 1.5); coil(p, k, w, 0.9 * ramp(t, 0.8, 2.0) * (1 - ramp(t, 1.85, 2.0)))
        p.add(**{f'bulge_{k}': 0.13 * hump(t, 0.1, 0.4, 1.7, 2.0), f'bulge_at_{k}': (((t - 0.1) / 0.95) % 1.0) * 17 - 2})
        return p

    @anim(f'storm_beam_{nm}_open{X}', 0.5, 'hold', [(0.30, ev('beam_ready', m))], only=O, detail=0.35)
    def opn(t):
        p = base(); w = K(t, (0, 0), (0.10, -0.10), (0.36, 1.06), (0.5, 1.0)); coil(p, k, 1 - np.clip(w, -0.1, 1)); aim(p, k, w); return p

    @anim(f'storm_beam_{nm}_fire{X}', 1.5, 'loop', [(0.0, ev('beam_start', m) + shake(0.5, 1.5))], only=O, detail=0.5)
    def fire(t):
        T = 1.5; p = base(); aim(p, k, 1.0)
        p.add(**{f'shake_{k}': 1.5, f'nwave_{k}': 1.5, f'nphase_{k}': TAU * 2 * t / T, f'head_yaw_{k}': S(t, T, 3.0), f'ny2_{k}': S(t, T, 2.0), f'bulge_{k}': 0.10, f'bulge_at_{k}': ((2 * t / T) % 1.0) * 17 - 2})
        return p

    @anim(f'storm_beam_{nm}_end{X}', 1.25, 'once', [(0.0, ev('beam_stop', m) + glow(CH, 0.0, 0.8)), (0.35, ev('smoke', m))], only=O, detail=0.35)
    def end(t):
        p = base(); w = 1 - ramp(t, 0.12, 1.15); aim(p, k, w); r = K(t, (0, 0), (0.16, 1), (0.6, -0.2), (1.25, 0))
        setv(p, 'np', k, (8, 14, 8, -8), r); p[f'jaw_{k}'] = K(t, (0, 46), (0.12, 46), (0.45, 8), (0.62, 14), (1.1, 0)); p.add(**{f'head_pitch_{k}': 11 * r, f'head_roll_{k}': K(t, (0.4, 0), (0.55, 8), (0.72, -7), (0.95, 0))})
        return p

    for d, sg in (('left', 1), ('right', -1)):
        @anim(f'{nm}_turn_{d}{X}', 0.75, 'hold', only=O, detail=0.3)
        def turn(t, sg=sg):
            p = base(); w = K(t, (0, 0), (0.55, 1.05), (0.75, 1.0)); lim = 44 if s * sg >= 0 else 26
            p.add(**{f'head_yaw_{k}': sg * lim * w, f'ny3_{k}': sg * lim * 0.72 * w, f'ny2_{k}': sg * lim * 0.40 * w, f'ny1_{k}': sg * lim * 0.10 * w, f'head_roll_{k}': -sg * 5 * w}); return p


for _k in ALL: head_set(_k)
for _k in ALL: head_set(_k, air=True)


# --------------------------------------------------------------------------- 7. body attacks
BEAM = lambda n: ''.join(ev(n, MOUTH[k]) for k in ALL)


@anim('triple_storm_beam', 7.0, 'once', [(0.2, BEAM('charge_start') + glow('charge', 1.0, 2.0)), (2.35, BEAM('beam_start') + shake(1.6, 3.0)), (5.35, BEAM('beam_stop') + glow('charge', 0.0, 1.2)), (5.7, BEAM('smoke'))])
def triple_storm_beam(t):
    p = stand(); c = hump(t, 0.1, 1.6, 2.0, 2.3); f = hump(t, 2.05, 2.35, 5.3, 6.0)
    p.add(body_y=-26 * c - 36 * f, body_pitch=8 * c - 7 * f, body_z=10 * c + 13 * f, chest_pitch=6 * c - 4 * f, foot_x=7 * f, breath=2.5 * c, core_open=c + f, core=c + f, ring=0.7 * c + f, mane=0.5 * c + 1.1 * f)
    p.add(fold=-0.20 * c - 0.72 * f, flap=8 * c - 26 * f, sweep=10 * f, flap2=-6 * f, flap3=-8 * f, twist=8 * f, flutter=3.6 * f, flutter_phase=t * 9)
    for k, d, y in (('C', 0.0, 0), ('R', 0.06, -26), ('L', 0.10, 26)):
        c2, f2 = hump(t, 0.1 + d, 1.6 + d, 2.0 + d, 2.3 + d), hump(t, 2.02 + d, 2.32 + d, 5.35, 6.2)
        coil(p, k, c2, 1.0 * hump(t, 1.0, 1.6, 1.9, 2.1)); aim(p, k, f2)
        sw = {'C': np.sin((t - 2.3) * 1.7) * 9, 'R': -8 * np.sin((t - 2.3) * 2.0), 'L': 8 * np.sin((t - 2.3) * 2.0)}[k] * hump(t, 2.4, 2.9, 4.7, 5.3)
        setv(p, 'ny', k, (0, 0.10 * y, 0.45 * y, 0.85 * y), f2); setv(p, 'ny', k, (0, 0.2, 0.6, 0.9), sw)
        p.add(**{f'head_yaw_{k}': y * f2 + sw, f'shake_{k}': 1.4 * f2, f'bulge_{k}': 0.12 * hump(t, 0.2, 0.5, 2.0, 2.4), f'bulge_at_{k}': (((t + d) / 1.05) % 1.0) * 17 - 2})
    p.add(tr_pitch=-12 * f, tsway=6 * f, tswayph=t * 6, ears_L=-0.5 * c); setv(p, 'tp', '', (-12, -22, -10, 6), f); setv(p, 'tx', '', (0, 5, 10, 12), f)
    return p


@anim('triple_bite', 3.5, 'once', [(0.74, ev('bite', MOUTH['L'], 0.8)), (1.40, ev('bite', MOUTH['R'], 1.0) + shake(0.4, 0.2)), (2.10, ev('bite', MOUTH['C'], 1.5) + shake(0.8, 0.4))], detail=0.6)
def triple_bite(t):
    p = stand(); crouch = hump(t, 0.0, 0.45, 2.3, 3.3)
    p.add(body_y=-22 * crouch - 14 * hump(t, 1.8, 2.1, 2.2, 2.9), body_pitch=-6 * crouch - 6 * hump(t, 1.85, 2.1, 2.25, 2.9) + 6 * hump(t, 1.45, 1.8, 1.82, 2.0), body_z=-12 * crouch - 22 * hump(t, 1.85, 2.1, 2.25, 3.0) + 10 * hump(t, 1.4, 1.8, 1.82, 2.0),
          chest_yaw=9 * hump(t, 0.35, 0.72, 0.8, 1.15) * -1 + 11 * hump(t, 1.0, 1.38, 1.45, 1.8), fold=-0.16 * crouch, flap=5 * crouch, mane=0.6 * crouch)
    for k, th, y in (('L', 0.74, -30), ('R', 1.40, 30), ('C', 2.10, 0)):
        i, r = hump(t, th - 0.62, th - 0.24, th - 0.20, th - 0.05), hump(t, th - 0.20, th, th + 0.09, th + 0.75)
        setv(p, 'np', k, (18, 34, 4, -34), i); setv(p, 'np', k, ((-28, -66, -62, -10) if k == 'C' else (-16, -54, -56, -8)), r); setv(p, 'ny', k, (0, 0.55 * y, 0.95 * y, 0.6 * y), r)
        q = t - th
        p.add(**{f'jaw_{k}': np.interp(q, [-0.62, -0.24, -0.05, 0.0, 0.05, 0.14], [0, 50, 58, 0, 8, 0]), f'head_pitch_{k}': -6 * i - 24 * r, f'head_yaw_{k}': 0.5 * y * r, f'head_roll_{k}': r * 15 * np.sin(np.clip(q, 0, 0.6) * 21) * np.exp(-np.clip(q, 0, 2) * 3.4)})
    p.add(ears_L=-0.8 * crouch, tr_yaw=8 * hump(t, 0.35, 0.72, 0.8, 1.15) - 10 * hump(t, 1.0, 1.38, 1.45, 1.8), tsway=8 * crouch, tswayph=t * 5); setv(p, 'tp', '', (-8, -16, -12, -8), crouch)
    return p


@anim('lightning_storm', 8.0, 'once', [(0.5, glow('charge', 1.0, 2.0) + glow('wing', 1.0, 2.4)), (1.6, ev('storm_start', 'storm_origin_fx', 5.2) + ev('wind', 'chest_fx', 16))] + [(x, ev('lightning', 'storm_origin_fx', n) + shake(0.9 + 0.2 * n, 0.4)) for x, n in ((2.4, 1), (3.3, 2), (4.1, 3), (4.8, 4), (5.4, 6))] + [(6.4, glow('charge', 0.0, 1.4) + glow('wing', 0.0, 1.4))])
def lightning_storm(t):
    p = stand(); a = hump(t, 0.0, 0.7, 0.8, 1.6); w = hump(t, 0.8, 2.0, 5.9, 7.6)
    z = sum(np.exp(-np.maximum(t - x, 0) * 6.0) * (t >= x) * np.clip((t - x) / 0.04, 0, 1) for x in (2.4, 3.3, 4.1, 4.8, 5.4))
    p.add(body_y=-24 * a + 8 * w - 9 * z, body_pitch=-5 * a + 12 * w - 2 * z, chest_pitch=6 * w, breath=2 * a + w * S(t, 1.6, 0.8), core_open=w, core=w + z, ring=1.15 * w + 0.4 * z, mane=1.2 * w + 0.5 * z)
    p['fold'] = 1 - w; p.add(flap=10 * a + (36 + S(t, 2.0, 2.5)) * w + 7 * z, flap2=9 * w + 3 * z, flap3=12 * w + 5 * z, flap5=8 * w + 5 * z, sweep=9 * w, twist=8 * w, spread=w, flutter=3.4 * w, flutter_phase=t * 8)
    for i, (k, y) in enumerate((('C', 0), ('R', -30), ('L', 30))):
        d = 0.18 * i; u2 = hump(t, 0.9 + d, 2.1 + d, 5.7, 7.2)
        setv(p, 'np', k, (-8, -18, -16, -6), a); setv(p, 'np', k, ((10, 20, 34, 62) if k == 'C' else (16, 28, 40, 66)), u2)
        setv(p, 'ny', k, (0, y * 0.5, y * 0.65, y * 0.5), u2)
        p.add(**{f'head_pitch_{k}': (72 if k == 'C' else 64) * u2 + 5 * z, f'head_yaw_{k}': y * 0.6 * u2, f'jaw_{k}': (30 + 6 * np.sin(t * 3 + i)) * u2 + 16 * z * w, f'shake_{k}': 1.0 * u2, f'nsway_{k}': 4 * u2, f'nswayph_{k}': t * 2.6 + i * 2, f'bulge_{k}': 0.12 * hump(t, 1.8, 2.3, 5.4, 5.9), f'bulge_at_{k}': (((t + d) / 1.2) % 1.0) * 17 - 2})
    p.add(ears_L=1.4 * w, tr_pitch=-8 * w, tsway=7 * w, tswayph=t * 3.2, tip_pitch=-10 * z); setv(p, 'tp', '', (-6, -20, -34, -48), w); setv(p, 'tx', '', (0, 6, 10, 4), w)
    return p


@anim('wing_hurricane', 7.0, 'once', [(0.8, ev('wind', 'chest_fx', 8))] + [(x, ev('hurricane', 'storm_origin_fx', n + 1) + WIND(1.6) + shake(0.9 + 0.25 * n, 0.5) + f"push('chest_fx',{16 + 4 * n},{0.8 + 0.25 * n});") for n, x in enumerate((1.72, 2.72, 3.62, 4.42, 5.22))], detail=0.8)
def wing_hurricane(t):
    p = stand(); w = hump(t, 0.1, 1.2, 5.5, 6.9)
    beats = ((1.72, 1.0), (2.72, 1.05), (3.62, 1.1), (4.42, 1.15), (5.22, 1.25))
    kv = [(0.3, 0.0), (1.30, 1.0), (1.42, 1.0)]
    for i, (b, a) in enumerate(beats):
        kv += [(b + 0.06, -a), (b + 0.14, -a)]
        if i + 1 < len(beats): nb = beats[i + 1][0]; kv += [(nb - 0.36, 1.0), (nb - 0.28, 1.0)]
    kv += [(6.2, 0.15), (7.0, 0.0)]; V = lambda d: K(t - d, *kv); s = V(0); vel = np.gradient(s, t); dn = np.clip(-vel / 6.5, 0, 1.2)
    p['fold'] = K(t, (0, 1), (0.2, 1), (1.15, 0), (5.7, 0), (6.9, 1))
    p.add(flap=(4 + 43 * s) * w, flap2=13 * V(0.09) * w, flap3=17 * V(0.16) * w, flap4=8 * V(0.22) * w, flap5=12 * V(0.29) * w, sweep=(3 - 17 * V(0.05)) * w, twist=(24 - 20 * dn) * w, billow=16 * dn * w, elbow=22 * np.clip(vel / 6, 0, 1) * w, wrist=-28 * np.clip(vel / 6, 0, 1) * w, root_roll=5 * s * w, spread=w)
    p.add(body_y=-34 * w + 13 * s * w, body_pitch=(10 - 6 * V(0.08)) * w, body_z=(8 + 9 * V(0.10)) * w, chest_pitch=5 * V(0.06) * w, foot_x=9 * w, mane=(0.7 + 0.5 * dn) * w, ring=0.6 * w, toe=8 * w)
    for i, k in enumerate(ALL): setv(p, 'np', k, (-2, -14, -20, -10), w); setv(p, 'np', k, (0, 6, 8, 5), V(0.16 + 0.05 * i) * w); p.add(**{f'head_pitch_{k}': (-2 - 6 * V(0.2)) * w, f'jaw_{k}': (10 + 16 * dn) * w})
    p.add(ears_L=-0.9 * w, tr_pitch=(-8 + 6 * V(0.12)) * w, tsway=5 * w, tswayph=t * 4); setv(p, 'tp', '', (-10, -18, -8, 4), w); setv(p, 'tx', '', (0, 5, 10, 12), w)
    return p


@anim('twin_tail_strike', 3.5, 'once', [(1.28, ev('tail_swing', 'right_tail_fx', 1.0)), (1.52, ev('tail_hit', 'right_tail_fx', 1.3) + shake(1.0, 0.4)), (1.72, ev('tail_swing', 'left_tail_fx', 1.0)), (1.98, ev('tail_hit', 'left_tail_fx', 1.3) + ev('spark', 'left_tail_fx') + shake(1.2, 0.5))], detail=0.6)
def twin_tail_strike(t):
    p = stand(); w = hump(t, 0.0, 0.9, 2.3, 3.4)
    y = K(t, (0, 0), (0.95, -17), (1.12, -18), (1.55, 21), (1.75, 16), (2.05, -13), (2.5, -4), (3.5, 0))                 # hips whip one way, then the other
    p.add(hips_yaw=y, body_yaw=-0.30 * y, spine_yaw=-0.25 * y, chest_yaw=-0.35 * y, body_y=-26 * w, body_pitch=-7 * w, body_x=-0.5 * y, body_roll=0.16 * y, foot_x=8 * w, fold=-0.26 * w, flap=6 * w, flap_R=0.35 * y, flap_L=-0.35 * y, mane=0.5 * w)
    # the scythe flips blade-down and reaps from the right, then lifts away while the fork sweeps the ground from the left
    a = K(t, (0, 0), (0.95, 1), (1.14, 1.04), (1.52, -0.45), (1.72, -0.40), (2.25, 0.35), (3.2, 0), (3.5, 0)); b = K(t, (0, 0), (0.9, 0.75), (1.42, 1.15), (1.60, 1.18), (1.98, -0.80), (2.3, -0.55), (3.4, 0), (3.5, 0))
    p.add(tr_yaw=0.5 * y, tr_pitch=-4 * w, tstiff=0.35 * w)
    setv(p, 'ty', 'R', (14, 34, 50, 58), a); setv(p, 'ty', 'L', (-14, -34, -48, -56), b)
    r1 = hump(t, 0.45, 1.05, 1.54, 1.80); r2 = hump(t, 1.54, 1.80, 2.5, 3.35); l1 = hump(t, 0.4, 1.0, 1.55, 1.80); l2 = hump(t, 1.52, 1.82, 2.1, 2.9)
    setv(p, 'tp', 'R', (-9, -8, 8, 26), r1); setv(p, 'tp', 'R', (-34, -34, -8, 10), r2); setv(p, 'tp', 'L', (-2, 0, 8, 22), l1); setv(p, 'tp', 'L', (22, 20, 10, 24), l2)
    p.add(tip_roll_R=K(t, (0.35, 0), (1.05, 168), (1.62, 168), (2.35, 0)), tip_pitch_R=-14 * r1, tip_yaw_R=-16 * hump(t, 1.2, 1.4, 1.5, 1.8), tip_yaw_L=20 * hump(t, 1.66, 1.86, 1.96, 2.3))
    for i, k in enumerate(ALL): setv(p, 'np', k, (-4, -10, -12, -6), w); setv(p, 'ny', k, (0, 4, 10, 16), -y / 18); p.add(**{f'head_yaw_{k}': -1.2 * y, f'head_pitch_{k}': -2 * w, f'jaw_{k}': (14, 26, 10)[i] * hump(t, 1.0, 1.4, 2.0, 2.6)})
    return p


@anim('energy_absorption', 7.0, 'once', [(0.8, ev('absorb_start', MOUTH['R'], 4.6) + ev('absorb_start', MOUTH['L'], 4.6) + glow('charge', 1.0, 4.0)), (3.0, ev('absorb_pulse', 'chest_fx', 1)), (4.0, ev('absorb_pulse', 'chest_fx', 2)), (5.0, ev('absorb_pulse', 'chest_fx', 3)), (5.4, ev('absorb_stop', MOUTH['R']) + ev('absorb_stop', MOUTH['L']) + shake(0.8, 0.5)), (6.0, glow('charge', 0.0, 1.0))], detail=0.8)
def energy_absorption(t):
    p = stand(); w = hump(t, 0.2, 1.7, 5.4, 6.8); pl = 0.5 - 0.5 * np.cos(TAU * t)
    p.add(body_y=-16 * w + 3 * pl * w, body_pitch=6 * w, chest_pitch=5 * w + 1.2 * pl * w, breath=(1.0 + 1.6 * pl) * w, core=(0.8 + 1.6 * pl) * w, core_open=(0.7 + 0.3 * pl) * w, ring=(0.8 + 0.35 * pl) * w, mane=0.7 * w, fold=-0.36 * w, flap=(6 + 3 * pl) * w, flap3=4 * w)
    setv(p, 'np', 'C', (14, 24, 34, 52), w); p.add(head_pitch_C=(64 + 3 * np.sin(t * 2)) * w, jaw_C=(16 + 10 * pl) * w, nsway_C=3 * w, nswayph_C=t * 2)
    for i, (k, s) in enumerate((('R', -1), ('L', 1))):
        d = 0.35 * i; u = hump(t, 0.4 + d, 1.9 + d, 5.3, 6.7)
        setv(p, 'np', k, (-8, -34, -34, -4), u); setv(p, 'ny', k, (0, 18 * s, 34 * s, 36 * s), u)
        sw = np.sin(t * 1.9 + i * 2.2) * u; setv(p, 'ny', k, (0, 4, 10, 13), sw)
        p.add(**{f'head_yaw_{k}': 34 * s * u + 14 * sw, f'head_pitch_{k}': -3 * u + 6 * np.sin(t * 2.7 + i) * u, f'jaw_{k}': (34 + 8 * np.sin(t * 6.3 + i)) * u, f'shake_{k}': 0.7 * u, f'bulge_{k}': 0.13 * hump(t, 1.4, 1.9, 5.0, 5.5), f'bulge_at_{k}': 15 - (((t + d) / 1.1) % 1.0) * 17})
    p.add(ears_L=1.2 * w, tsway=7 * w, tswayph=t * 3); setv(p, 'tp', '', (-4, -14, -20, -26), w)
    return p


@anim('wing_lightning_burst', 5.5, 'once', [(0.2, glow('charge', 1.0, 1.6) + ev('charge_start', 'chest_fx')), (1.5, glow('wing', 1.0, 1.0)), (2.62, ev('burst', 'left_wing_fx', 24) + ev('burst', 'right_wing_fx', 24) + ev('lightning', 'storm_origin_fx', 8) + shake(2.4, 1.0) + shock(24, 'chest_fx') + knock(22, 1.8)), (3.6, glow('charge', 0.0, 1.2) + glow('wing', 0.0, 1.2))], detail=0.75)
def wing_lightning_burst(t):
    p = stand(); c = hump(t, 0.1, 1.9, 2.35, 2.6); b = hump(t, 2.42, 2.66, 3.7, 5.2); q = K(t, (2.4, 0), (2.68, 1), (2.95, -0.3), (3.3, 0.12), (3.7, 0))
    p.add(body_y=-58 * c + 14 * b + 8 * q, body_pitch=-12 * c + 11 * b, chest_pitch=-8 * c + 8 * b, breath=2.6 * c, core=2 * c + 2 * b, core_open=0.3 * c + b, ring=-0.4 * c + 1.25 * b, mane=0.3 * c + 1.4 * b, heel=0)
    p['fold'] = K(t, (0, 1), (2.36, 1.0), (2.72, 0.0), (3.8, 0), (5.2, 1)); p.add(flap=8 * c + 20 * b + 12 * q, flap2=6 * b + 8 * q, flap3=8 * b + 12 * K(t - 0.06, (2.4, 0), (2.68, 1), (2.95, -0.3), (3.3, 0.12), (3.7, 0)), flap5=6 * b + 12 * K(t - 0.10, (2.4, 0), (2.68, 1), (2.95, -0.3), (3.3, 0.12), (3.7, 0)), sweep=6 * c + 11 * b, spread=1.3 * b, twist=6 * b, flutter=4.2 * b, flutter_phase=t * 10)
    for i, (k, s) in enumerate((('C', 0), ('R', 1), ('L', -1))):
        setv(p, 'np', k, ((-2, -20, -52, -64) if k == 'C' else (4, -18, -50, -56)), c); setv(p, 'ny', k, (0, 8 * s, 22 * s, 30 * s), c); setv(p, 'np', k, (8, 14, 18, 26), b); setv(p, 'ny', k, (0, -6 * s, -12 * s, -14 * s), b)
        p.add(**{f'head_pitch_{k}': -26 * c + 34 * b, f'head_yaw_{k}': 26 * s * c - 20 * s * b, f'jaw_{k}': 8 * c + 46 * b, f'shake_{k}': 0.9 * c + 1.5 * b, f'bulge_{k}': 0.15 * hump(t, 0.3, 0.7, 2.0, 2.4), f'bulge_at_{k}': 15 - (((t + 0.1 * i) / 0.95) % 1.0) * 17})
    p.add(ears_L=-0.8 * c + 1.6 * b, tr_pitch=-10 * b); setv(p, 'tp', '', (-2, -10, 0, 8), c); setv(p, 'tp', '', (-14, -30, -34, -30), b); setv(p, 'tx', '', (0, -2, -5, -8), c); setv(p, 'tx', '', (2, 12, 20, 18), b)
    return p


@anim('aerial_destruction', 6.5, 'once', [(0.45, WIND(1.4)), (1.25, WIND(1.8)), (1.9, ev('dive_trail', 'left_wing_fx') + ev('dive_trail', 'right_wing_fx') + glow('wing', 1.0, 0.8) + glow('charge', 1.0, 0.8)), (3.40, ev('touchdown', 'ground_impact_fx') + shake(4.0, 2.2) + shock(36) + knock(32, 2.6) + ev('crater', 'ground_impact_fx', 9) + ev('lightning', 'ground_impact_fx', 8)), (4.0, glow('wing', 0.0, 1.5) + glow('charge', 0.0, 1.5))], ground=False, detail=0.75)
def aerial_destruction(t):
    z = np.zeros_like(t); TD = 3.40; d = dive_pose(t)
    p = blend(flight_pose(z), d, ramp(t, 1.35, 2.1)); p = blend(p, stand(), ramp(t, 2.95, TD))
    p['neck_follow'] = K(t, (0, 0.35), (1.35, 0.35), (2.1, 0), (3.0, 0), (TD, 0.35)); p['tail_follow'] = p['neck_follow']
    p['floor'] = ramp(t, 3.05, TD); p['air'] = 1 - ramp(t, 3.12, TD); p['fold'] = K(t, (0, 0), (1.35, 0.0), (2.0, 0.36), (2.9, 0.36), (3.18, 0.0), (4.6, 0.0), (6.1, 1.0), (6.5, 1))
    kv = ((0, 0), (0.42, -1.0), (0.55, -1.0), (0.98, 0.35), (1.06, 0.35), (1.42, -1.0), (1.55, -0.9), (2.0, 0), (6.5, 0)); V = lambda e: K(t - e, *kv)
    s2 = lambda e: K(t - e, (2.9, 0), (3.16, 1), (3.30, 1), (3.66, -1), (4.0, -0.7), (4.7, -0.35), (5.3, 0.35), (6.2, 0))
    p.add(flap=70 * V(0) + 46 * s2(0), flap2=20 * V(0.08) + 15 * s2(0.07), flap3=24 * V(0.14) + 20 * s2(0.13), flap4=10 * V(0.2) + 8 * s2(0.18), flap5=14 * V(0.26) + 12 * s2(0.24), sweep=22 * hump(t, 2.9, 3.3, 3.9, 5.0) + 10 * V(0.1), billow=14 * hump(t, 0.1, 0.35, 0.45, 0.7) + 14 * hump(t, 1.1, 1.35, 1.45, 1.7) + 18 * hump(t, 3.3, 3.5, 3.65, 4.2))
    p.add(body_y=K(t, (0, 0), (0.5, 26), (1.3, 44), (1.9, 60), (2.9, 24), (3.16, 44), (TD, 0), (3.64, -84), (3.86, -73), (4.15, -80), (4.8, -70), (6.1, 0)), body_pitch=K(t, (0, 0), (1.0, 13), (1.5, 9), (2.0, 0), (2.9, 0), (3.14, 24), (TD, 4), (3.64, -15), (4.3, -11), (5.0, 4), (6, 0)), body_z=K(t, (3.2, 0), (3.64, -20), (4.9, -10), (6.1, 0)), chest_pitch=hit(t, TD, -11, 1.5, 3),
          foot_x=26 * hump(t, 3.2, 3.45, 5.0, 6.0), knee_out=34 * hump(t, 3.3, 3.65, 4.5, 5.8), foot_z=-14 * hump(t, 3.2, 3.45, 5.0, 6.0), thigh=70 * hump(t, 2.8, 3.14, 3.2, 3.45), footp=50 * hump(t, 2.8, 3.14, 3.2, 3.45), toe=-26 * hump(t, 2.8, 3.1, 3.3, 3.6), toe_spread=2 * hump(t, 3.0, 3.4, 4.6, 5.6))
    p['flutter'] = 5 * hump(t, 1.6, 2.1, 2.9, 3.2) + 4.5 * hump(t, 3.5, 3.7, 4.1, 5.2); p['flutter_phase'] = t * 10
    for i, k in enumerate(ALL):
        imp = K(t, (3.3, 0), (3.68 + 0.05 * i, 1), (4.2, 0.75), (4.8, 0.35), (5.4, 0), (6.5, 0)); up = hump(t, 4.7 + 0.1 * i, 5.2 + 0.1 * i, 5.4, 6.4)
        setv(p, 'np', k, (-16, -38, -30, 4), imp); setv(p, 'np', k, (3, 7, 9, 10), up); p.add(**{f'head_pitch_{k}': -10 * imp + 12 * up, f'jaw_{k}': 34 * hump(t, 2.2, 2.6, 3.2, 3.5) + 14 * imp + 26 * up})
    p.add(ears_L=-0.8 * hump(t, 3.3, 3.6, 4.0, 4.8), mane=1.3 * hump(t, 3.3, 3.6, 4.1, 5.4), ring=hump(t, 1.8, 2.3, 4.2, 5.4), core_open=hump(t, 1.8, 2.3, 4.2, 5.4), core=hump(t, 1.8, 2.3, 4.2, 5.4), tr_pitch=-20 * hump(t, 3.3, 3.65, 4.1, 5.5)); setv(p, 'tp', '', (-18, -34, -26, -8), hump(t, 3.32, 3.68, 4.0, 5.5)); setv(p, 'tx', '', (0, 8, 16, 20), hump(t, 3.32, 3.68, 4.3, 5.8))
    return p


# --------------------------------------------------------------------------- 8. ultimate
@anim('ultimate_heart_of_the_storm', 15.0, 'once', [
    (0.0, glow('normal', 0.25, 2.5)), (2.6, ev('rumble', 'ground_impact_fx') + shake(0.3, 2.4)), (3.0, BEAM('charge_start') + glow('normal', 1.0, 0.6) + glow('charge', 1.0, 4.0)), (4.0, ev('absorb_pulse', 'chest_fx', 1) + shake(0.5, 0.4)), (5.0, ev('storm_start', 'storm_origin_fx', 9.0) + glow('wing', 1.0, 3.0)),
    (6.0, ev('wind', 'chest_fx', 14)), (7.0, ev('lightning', 'storm_origin_fx', 2) + shake(0.7, 0.4)), (8.0, ev('roar', MOUTH['C'], 1.0) + shake(1.8, 2.0) + ev('wind', 'chest_fx', 24)), (8.2, ev('roar', MOUTH['R'], 0.9) + ev('roar', MOUTH['L'], 1.15)), (8.9, ev('lightning', 'storm_origin_fx', 4)), (9.5, ev('lightning', 'storm_origin_fx', 5)),
    (10.25, BEAM('beam_start') + shake(2.0, 1.7)), (12.0, BEAM('beam_stop')), (12.55, ev('burst', 'left_wing_fx', 32) + ev('burst', 'right_wing_fx', 32) + ev('lightning', 'storm_origin_fx', 12) + shock(40) + knock(36, 2.8) + shake(4.0, 1.6)), (13.2, glow('charge', 0.0, 1.6) + glow('wing', 0.0, 1.6)), (14.0, ev('storm_stop', 'storm_origin_fx'))])
def ultimate(t):
    p = stand()
    low = hump(t, 0.2, 2.3, 3.0, 4.7); rise = hump(t, 3.0, 4.9, 7.6, 8.2); open_ = ramp(t, 5.0, 8.0); roar = hump(t, 7.8, 8.3, 9.6, 10.2); fire = hump(t, 9.95, 10.25, 11.95, 12.3); coil2 = hump(t, 11.95, 12.35, 12.38, 12.6); burst = hump(t, 12.4, 12.65, 13.8, 14.85)
    q = K(t, (12.38, 0), (12.68, 1), (12.95, -0.3), (13.3, 0.12), (13.7, 0))
    p.add(body_y=-66 * low - 18 * rise + 12 * roar - 30 * fire - 46 * coil2 + 16 * burst + 8 * q, body_pitch=-13 * low + 4 * rise + 15 * roar - 6 * fire - 9 * coil2 + 12 * burst, body_z=-4 * low + 8 * roar + 12 * fire, chest_pitch=-9 * low + 5 * rise + 9 * roar - 3 * fire - 6 * coil2 + 8 * burst, foot_x=10 * hump(t, 1.0, 2.2, 13.8, 14.9))
    pl = (0.5 - 0.5 * np.cos(TAU * t)) * hump(t, 3.0, 3.6, 7.5, 8.0)
    p.add(breath=S(t, 3.0, 0.8) * hump(t, 0, 0.6, 14, 15) + 1.6 * pl, core=0.2 * low + rise + 1.4 * pl + roar + fire + 2 * burst, core_open=0.6 * rise + 0.35 * pl + roar + fire + 0.4 * coil2 + burst, ring=-0.5 * low + 0.7 * rise + 0.25 * pl + 1.15 * roar + fire + 1.3 * burst, mane=-0.4 * low + 0.6 * rise + 1.2 * roar + fire + 1.4 * burst)
    # wings: wrap shut, open like a slow curtain, brace, snap, fold
    p['fold'] = K(t, (0, 1), (4.8, 1.0), (5.5, 0.62), (6.0, 0.52), (6.5, 0.44), (7.0, 0.37), (7.5, 0.26), (8.0, 0.0), (11.95, 0.0), (12.3, 0.34), (12.42, 0.34), (12.62, 0.0), (13.8, 0.0), (14.9, 1.0), (15, 1.0))
    wo = open_ * (1 - ramp(t, 13.8, 14.9))
    p.add(flap=6 * low + (18 + S(t, 3.0, 2.5)) * wo + 16 * roar - 24 * fire + 26 * coil2 - 16 * burst - 6 * q, flap2=5 * wo + 5 * roar - 5 * fire + 8 * q, flap3=7 * wo + 6 * roar - 7 * fire + 12 * K(t - 0.06, (12.38, 0), (12.68, 1), (12.95, -0.3), (13.3, 0.12), (13.7, 0)), flap5=5 * wo + 5 * roar + 12 * K(t - 0.1, (12.38, 0), (12.68, 1), (12.95, -0.3), (13.3, 0.12), (13.7, 0)), sweep=(6 + 4 * low) * wo + 6 * roar + 6 * fire + 5 * burst + 5 * low, twist=5 * wo + 6 * fire,
          spread=0.8 * wo + 0.6 * burst, flutter=2.4 * wo + 1.6 * roar + 1.6 * burst, flutter_phase=t * 8)
    for i, (k, s) in enumerate((('C', 0), ('R', -1), ('L', 1))):
        d = (0.0, 0.18, 0.30)[i]
        lo = hump(t, 0.2 + d, 2.2 + d, 3.0 + d * 1.5, 4.8 + d); up = hump(t, 3.3 + d, 5.2 + d, 7.7 + d * 0.5, 8.3 + d * 0.5); ro = hump(t, 7.75 + d * 0.6, 8.25 + d * 0.6, 9.55, 10.15); fi = hump(t, 9.9 + d * 0.3, 10.22 + d * 0.2, 11.95, 12.35); bu = hump(t, 12.4, 12.66 + d * 0.3, 13.75, 14.85)
        setv(p, 'np', k, ((-16, -52, -66, -34) if k == 'C' else (-4, -42, -54, -20)), lo); setv(p, 'ny', k, (0, -8 * s, -16 * s, -20 * s), lo)
        setv(p, 'np', k, (12, 18, 6, -16), up); setv(p, 'np', k, ((12, 22, 34, 58) if k == 'C' else (16, 28, 38, 62)), ro); aim(p, k, fi); setv(p, 'ny', k, (0, 1.5 * s, 8 * s, 15 * s), fi); setv(p, 'np', k, (-4, -14, -26, -24), coil2); setv(p, 'np', k, (8, 14, 20, 30), bu); setv(p, 'ny', k, (0, 4 * s, 10 * s, 13 * s), bu)
        sw = np.sin((t - 10.2) * 2.4) * hump(t, 10.3, 10.8, 11.5, 11.95) * (8 if k == 'C' else 6 * s); setv(p, 'ny', k, (0, 0.2, 0.6, 0.9), sw)
        oj = hump(t, 7.95 + d * 0.5, 8.15 + d * 0.5, 9.5, 10.0)
        p.add(**{f'head_pitch_{k}': (-30 if k == 'C' else -18) * lo - 6 * up + (66 if k == 'C' else 60) * ro - 10 * coil2 + 38 * bu, f'head_yaw_{k}': -20 * s * lo + 14 * s * ro + 18 * s * fi + sw + 20 * s * bu, f'jaw_{k}': 5 * up + 4 * pl + 52 * oj + 44 * bu, f'shake_{k}': 0.7 * hump(t, 4.0, 5.0, 7.4, 7.9) + 1.7 * oj + 1.3 * fi + 1.5 * bu,
                 f'nwave_{k}': 2.4 * up, f'nphase_{k}': t * 2.4 + i * 2, f'nsway_{k}': 3 * up + 1.5 * lo, f'nswayph_{k}': t * 1.7 + i * 2.1, f'bulge_{k}': 0.13 * hump(t, 3.4, 4.2, 7.6, 8.0), f'bulge_at_{k}': (((t + d) / 1.2) % 1.0) * 17 - 2})
    p.add(ears_L=-0.9 * low + 0.6 * rise + 1.5 * roar + 1.5 * burst, tr_pitch=-4 * low - 6 * roar - 8 * fire - 8 * burst, tsway=7 * hump(t, 0.5, 2, 13.5, 14.8), tswayph_R=t * 2.1, tswayph_L=t * 2.1 + 2.2)
    setv(p, 'tp', '', (-4, -16, -4, 8), low); setv(p, 'tx', '', (0, -2, -5, -10), low); setv(p, 'tp', '', (-4, -14, -24, -32), hump(t, 3.5, 6, 12.0, 14.8)); setv(p, 'tp', '', (-8, -14, -10, -8), burst); setv(p, 'tx', '', (0, 7, 14, 12), hump(t, 5, 8, 13.6, 14.8))
    return p
