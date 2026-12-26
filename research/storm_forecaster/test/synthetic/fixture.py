"""Generate a physically bounded synthetic input for a cross-language pipeline test. No observations are read."""
import json, os
from pathlib import Path
import numpy as np

root=Path(os.environ['STORM_HOME'])
assert root.name=='fixture'
a=root/'archive'
r=root/'realtime'
s=root/'shown'
f=root/'runs'/'synthetic'
g=np.random.default_rng(562)
n=49380
hour=np.arange(n)
amplitude=g.uniform(.0,1.,n)
b=g.uniform(6.,69.,n)
v=g.uniform(350.,750.,n)
p=g.uniform(2.,22.,n)
bz=-b*amplitude
bx=np.sqrt(np.maximum(0.,b*b-bz*bz))
by=np.zeros_like(bz)
density=p/(2e-6*v*v)
temperature=g.uniform(3.e4,2.5e5,n)
E=-v*bz*1e-3
dst=np.zeros(n)
for i in range(1,n):
    dst[i]=.82*dst[i-1] - 1.9*E[i-1] + g.normal(0,3) + 6*(np.sqrt(p[i])-np.sqrt(p[i-1]))
def write(path,x,kind='f8'):
    np.array(x,kind).tofile(path)
for k,column in enumerate((bx,by,bz,b,v,density,temperature,p,dst),start=1):
    series=np.repeat(column,12)
    if k==9: series+=g.normal(0.,.2,len(series))
    write(a/f'{k}.f64',series)
    if k<9: write(r/f'{k}.f64',series)
write(a/'10.f64',dst)
(a/'history.bin').write_text('0')
for v in ('early','late'): write(s/f'shown_{v}.f64',dst)
e=np.full((24*11655+1,14),np.nan,'f4')
e[n+1,12:]=[-15.,1.]
write(r/'start_values.f32',e,'f4')
write(r/'start_rows.f32',np.full(26,np.nan),'f4')
write(r/'start_rows.i64',[60*(2000+1)+5,0],'i8')
write(r/'start_late.f32',[],'f4')
(f/'split.json').write_text(json.dumps(dict(train=[720,43608],test=[43824,49300])))
print('synthetic input generated',n,'hours')
