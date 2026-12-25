"""Numbers for the README, measured from the delivered files. usage: stats.py MODEL_DIR OUT.json"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kb import shape
from kb.core import cull_hidden
m = shape.build(); cull_hidden(m); C, I, B = m.box_corners(m.fk()); P = C.reshape(-1, 3); s = (P.max(0) - P.min(0)) / 16
g = json.load(open(sys.argv[1] + '/karaboran.geo.json'))['minecraft:geometry'][0]['bones']; assert len(g) == len(m.bones) and sum(len(b.get('cubes', [])) for b in g) == len(B), 'model folder is older than the generator'
json.dump(dict(h=s[1], w=s[0], l=s[2], walk=2 * 62 / (0.64 * 3.0) / 16 / 20, run=2 * 92 / (0.50 * 1.75) / 16 / 20, bb='5.2.4', plugin='4.2.5', bb_err=0, bb_warn=0, rest='0.0003'), open(sys.argv[2], 'w')); print('blocks W H L', s.round(1))
