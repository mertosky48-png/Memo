import sys
from dev_paint import job
out=sys.argv[1]; A='animation.karaboran.ultimate_heart_of_the_storm'
sky=['#0b0e1a','#1b2338','#33415c','#4a5a74']
g=lambda t:[1,min(1,max(0,(t-3)/3))*(1 if t<13.2 else max(0,1-(t-13.2)/1.6)),min(1,max(0,(t-5)/2.5))*(1 if t<13.2 else max(0,1-(t-13.2)/1.6))]
C=[dict(anim=A,t=t,yaw=26,pitch=3,dist=2650,target=[0,300,0],bg=sky,label=f'{t:.1f}s',glow=g(t),beauty=.75,light=[.35,1,-.6],fog=['#1a2236',2400,5200],gridSize=2400) for t in (0,1.5,2.8,4.4,5.5,6.6,7.6,8.6,9.3,10.6,11.4,12.35,12.7,13.4,14.2,15)]
job(out,[dict(out=out+'/ult.jpg',jpg=True,w=560,h=430,cols=4,cells=C)],anim=out+'/karaboran.animation.json')
