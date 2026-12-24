import sys
from dev_shape import main
out = sys.argv[1]
G = dict(bg='#aab4c4', grid=False)
V = [dict(yaw=20, pitch=8, dist=1500, target=[0, 330, -80], label='bust 3/4'), dict(yaw=90, pitch=5, dist=1700, target=[0, 300, -60], label='side'), dict(yaw=-30, pitch=12, dist=1500, target=[0, 200, 0], label='body left'),
     dict(yaw=180, pitch=25, dist=1500, target=[0, 280, 60], label='back'), dict(yaw=28, pitch=8, dist=560, target=[0, 525, -330], label='center head'), dict(yaw=40, pitch=6, dist=560, target=[125, 410, -330], label='right head'),
     dict(yaw=-40, pitch=6, dist=600, target=[-125, 470, -330], label='left head'), dict(yaw=0, pitch=2, dist=900, target=[0, 300, -130], label='chest front'), dict(yaw=30, pitch=10, dist=800, target=[50, 90, 0], label='leg')]
for v in V: v.update(G)
main(out, [dict(out=out + '/close.jpg', jpg=True, w=660, h=560, cols=3, cells=V)])
