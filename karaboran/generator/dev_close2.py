import sys
from dev_paint import job
out=sys.argv[1]; A='animation.karaboran.'
V=[dict(anim=A+'idle',t=3.6,yaw=40,pitch=6,dist=620,target=[125,395,-330],label='idle: right head snarl'),dict(anim=A+'idle',t=1.8,yaw=-38,pitch=8,dist=620,target=[-125,440,-330],label='idle: left head'),dict(anim=A+'triple_roar',t=1.8,yaw=22,pitch=2,dist=640,target=[0,430,-360],label='center head roar'),
   dict(anim=A+'idle',t=0,yaw=95,pitch=8,dist=1150,target=[60,290,60],label='folded wing'),dict(anim=A+'idle',t=0,yaw=165,pitch=32,dist=1100,target=[0,280,60],label='back / hips'),dict(anim=A+'walk',t=1.75,yaw=60,pitch=6,dist=700,target=[40,95,0],label='walk: feet'),
   dict(anim=A+'alpha_roar',t=3.6,yaw=8,pitch=-2,dist=1000,target=[0,330,-120],label='alpha roar: chest'),dict(anim=A+'glide',t=1,yaw=165,pitch=40,dist=1500,target=[150,240,120],label='glide: wing + hip sail'),dict(anim=A+'twin_tail_strike',t=1.5,yaw=170,pitch=20,dist=1100,target=[0,140,420],label='tail weapons')]
for v in V: v.update(bg='#8e9bb1',grid=v['label'].startswith('walk'))
job(out,[dict(out=out+'/q1.jpg',jpg=True,w=660,h=540,cols=3,cells=V)],anim=out+'/karaboran.animation.json')
