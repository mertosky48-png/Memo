"""GeckoLib blends clip to clip linearly per Euler axis. Flags bones that would spin the long way round between clip ends and starts."""
import sys, json, itertools
import numpy as np
A = json.load(open(sys.argv[1] + '/karaboran.animation.json'))['animations']; ends = {}
for n, a in A.items():
    for b, c in a['bones'].items():
        if 'rotation' in c:
            k = sorted(c['rotation'].items(), key=lambda x: float(x[0])); f = lambda e: np.array(e['post'] if isinstance(e, dict) else e, float); ends.setdefault(b, []).append((n.split('.')[-1], f(k[0][1]), f(k[-1][1])))
bad = []
for b, L in ends.items():
    L = L + [('(rest)', np.zeros(3), np.zeros(3))]
    for (n1, _, e1), (n2, s2, _) in itertools.permutations(L, 2):
        d = np.abs(e1 - s2)
        if d.max() > 185: bad.append((d.max(), b, n1, n2))
bad.sort(reverse=True); print(len(bad), 'risky transitions'); seen = set()
for d, b, x, y in bad:
    if b not in seen: seen.add(b); print(f'  {b}: {x} -> {y} {d:.0f} deg')
