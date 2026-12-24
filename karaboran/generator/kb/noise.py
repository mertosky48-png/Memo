"""Fast noise, scale lattice, polygon and ray helpers (numba)."""
import math
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _h(ix, iy, iz, seed):
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = (n ^ (n >> 16)) & 0xFFFFFFFF
    return n / 4294967295.0


@njit(cache=True)
def vnoise(P, seed):
    """Value noise in [0,1] for points (n,3)."""
    out = np.empty(P.shape[0])
    for i in range(P.shape[0]):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
        fx, fy, fz = x - ix, y - iy, z - iz
        fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz)
        ix, iy, iz = int(ix), int(iy), int(iz)
        v = 0.0
        for a in range(2):
            wa = fx if a else 1 - fx
            for b in range(2):
                wb = fy if b else 1 - fy
                for c in range(2):
                    wc = fz if c else 1 - fz
                    v += wa * wb * wc * _h(ix + a, iy + b, iz + c, seed)
        out[i] = v
    return out


def fbm(P, scale, seed=0, octaves=4, gain=0.5, lac=2.03):
    P = np.asarray(P, float).reshape(-1, 3) / scale
    out = np.zeros(len(P)); a, tot = 1.0, 0.0
    for o in range(octaves):
        out += a * vnoise(P * lac ** o + 17.3 * o, seed + o * 101); tot += a; a *= gain
    return out / tot


@njit(cache=True)
def scales(a, b, rs, cs, seed):
    """Overlapping scale lattice. a: along the flow, b: across. Returns shade 0..1, rim mask, id noise."""
    n = a.shape[0]
    sh, rim, rid = np.empty(n), np.empty(n), np.empty(n)
    Ra, Rb = rs * 1.42, cs * 0.60
    for i in range(n):
        r0 = math.floor(a[i] / rs)
        chosen = 0; da = 0.0; q = 0.0; prevq = 9.0; cc = 0
        for r in (r0 - 1, r0, r0 + 1):
            odd = 0.5 if (int(r) & 1) else 0.0
            c = math.floor(b[i] / cs - odd + 0.5)
            db = (b[i] - (c + odd) * cs) / Rb
            d = (a[i] - r * rs) / Ra
            e = db * db + (d * d if d > 0 else 0.0)
            if e < 1.0 or r == r0 + 1:
                chosen = int(r); cc = int(c); da = d; q = e
                break
            prevq = min(prevq, e)
        t = max(-0.4, min(1.0, da))
        s = 0.34 + 0.42 * (t + 0.4) / 1.4
        edge = 1.0 - q
        rm = 0.0
        if da > 0 and edge < 0.30:
            rm = 1.0 - edge / 0.30
        if prevq < 9.0:
            s -= 0.34 * math.exp(-(prevq - 1.0) * 5.0)
        sh[i] = s; rim[i] = rm; rid[i] = _h(chosen, cc, 7, seed)
    return sh, rim, rid


@njit(cache=True)
def poly_sd(X, Z, poly):
    """Signed distance to a polygon (negative inside)."""
    n, m = X.shape[0], poly.shape[0]
    out = np.empty(n)
    for i in range(n):
        x, z = X[i], Z[i]
        best = 1e18; ins = False
        j = m - 1
        for k in range(m):
            x0, z0, x1, z1 = poly[j, 0], poly[j, 1], poly[k, 0], poly[k, 1]
            dx, dz = x1 - x0, z1 - z0
            L = dx * dx + dz * dz
            t = 0.0 if L < 1e-12 else max(0.0, min(1.0, ((x - x0) * dx + (z - z0) * dz) / L))
            ex, ez = x - x0 - t * dx, z - z0 - t * dz
            best = min(best, ex * ex + ez * ez)
            if (z1 > z) != (z0 > z) and x < (x0 - x1) * (z - z1) / (z0 - z1) + x1: ins = not ins
            j = k
        d = math.sqrt(best)
        out[i] = -d if ins else d
    return out


@njit(cache=True)
def seg_dist(X, Y, S):
    """Distance to the nearest of many 2D segments S (x0,y0,x1,y1,w). Returns distance / width."""
    n = X.shape[0]
    out = np.full(n, 1e9)
    for i in range(n):
        for k in range(S.shape[0]):
            x0, y0, x1, y1, w = S[k, 0], S[k, 1], S[k, 2], S[k, 3], S[k, 4]
            dx, dy = x1 - x0, y1 - y0
            L = dx * dx + dy * dy
            t = 0.0 if L < 1e-12 else max(0.0, min(1.0, ((X[i] - x0) * dx + (Y[i] - y0) * dy) / L))
            ex, ey = X[i] - x0 - t * dx, Y[i] - y0 - t * dy
            d = math.sqrt(ex * ex + ey * ey) / w
            if d < out[i]: out[i] = d
    return out


def bolt(p, q, rng, rough=0.22, depth=5, w0=1.0, w1=0.4, branch=0.35, blen=0.45, _lvl=0):
    """Jagged lightning poly-line between two 2D points, with branches. Rows: x0,y0,x1,y1,width."""
    pts = [np.asarray(p, float), np.asarray(q, float)]
    L = np.linalg.norm(pts[1] - pts[0])
    amp = L * rough
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a; n = np.array((-d[1], d[0])); nl = np.linalg.norm(n)
            m = (a + b) / 2 + (n / nl if nl > 0 else n) * rng.uniform(-1, 1) * amp
            new += [m, b]
        pts = new; amp *= 0.5
    out = []
    N = len(pts) - 1
    for i in range(N):
        t = i / N
        w = w0 + (w1 - w0) * t
        out.append((*pts[i], *pts[i + 1], w))
        if _lvl < 2 and i > 0 and rng.random() < branch * 6 / N:
            d = pts[min(i + 2, N)] - pts[i - 1]
            ang = rng.choice((-1, 1)) * rng.uniform(0.35, 0.95)
            c, s = math.cos(ang), math.sin(ang)
            d = np.array((c * d[0] - s * d[1], s * d[0] + c * d[1]))
            nd = np.linalg.norm(d)
            if nd > 1e-6:
                e = pts[i] + d / nd * L * blen * rng.uniform(0.35, 1.0) * (1 - t * 0.5)
                out += bolt(pts[i], e, rng, rough, max(2, depth - 2), w * 0.72, w * 0.25, branch * 0.6, blen, _lvl + 1)
    return out


@njit(cache=True, parallel=True)
def ao_rays(P, N, inv, half, cen, rad, own, box_id, dirs, R):
    """Ambient occlusion by short ray casts against oriented boxes. Returns openness 0..1."""
    n, m, k = P.shape[0], inv.shape[0], dirs.shape[0]
    out = np.empty(n)
    for i in prange(n):
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
        # tangent frame
        if abs(nx) > 0.7: tx, ty, tz = 0.0, 1.0, 0.0
        else: tx, ty, tz = 1.0, 0.0, 0.0
        bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
        l = math.sqrt(bx * bx + by * by + bz * bz); bx /= l; by /= l; bz /= l
        tx, ty, tz = by * nz - bz * ny, bz * nx - bx * nz, bx * ny - by * nx
        px += nx * 0.35; py += ny * 0.35; pz += nz * 0.35
        cand = np.empty(m, np.int64); nc = 0
        for j in range(m):
            if j == own[i]: continue
            dx, dy, dz = cen[j, 0] - px, cen[j, 1] - py, cen[j, 2] - pz
            if dx * dx + dy * dy + dz * dz < (rad[j] + R) ** 2:
                cand[nc] = j; nc += 1
        tot = 0.0; wsum = 0.0
        for d in range(k):
            a, b, c = dirs[d, 0], dirs[d, 1], dirs[d, 2]
            wx = a * tx + b * bx + c * nx; wy = a * ty + b * by + c * ny; wz = a * tz + b * bz + c * nz
            tmin = R
            for q in range(nc):
                j = cand[q]
                ox = inv[j, 0, 0] * px + inv[j, 0, 1] * py + inv[j, 0, 2] * pz + inv[j, 0, 3]
                oy = inv[j, 1, 0] * px + inv[j, 1, 1] * py + inv[j, 1, 2] * pz + inv[j, 1, 3]
                oz = inv[j, 2, 0] * px + inv[j, 2, 1] * py + inv[j, 2, 2] * pz + inv[j, 2, 3]
                vx = inv[j, 0, 0] * wx + inv[j, 0, 1] * wy + inv[j, 0, 2] * wz
                vy = inv[j, 1, 0] * wx + inv[j, 1, 1] * wy + inv[j, 1, 2] * wz
                vz = inv[j, 2, 0] * wx + inv[j, 2, 1] * wy + inv[j, 2, 2] * wz
                t0, t1 = 0.0, tmin
                for o, v, h in ((ox, vx, half[j, 0]), (oy, vy, half[j, 1]), (oz, vz, half[j, 2])):
                    if abs(v) < 1e-9:
                        if abs(o) > h: t0 = 1e9
                    else:
                        ta, tb = (-h - o) / v, (h - o) / v
                        if ta > tb: ta, tb = tb, ta
                        t0 = max(t0, ta); t1 = min(t1, tb)
                if t0 <= t1 and t0 < tmin: tmin = t0
            tot += tmin / R; wsum += 1.0
        out[i] = tot / wsum
    return out
