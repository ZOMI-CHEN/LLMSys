"""NumPy implementation of a one-block character GPT following Karpathy's microgpt.
Usage: python3 capture.py names.txt. Recreates tensors.js; no model download.
"""
from pathlib import Path
import sys, hashlib, json
import numpy as np

source=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest()=='0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d'
names=source.decode().splitlines()
rng=np.random.default_rng(52)
# 16 embedding channels, 4 heads; tied start/end symbol 26.
shapes=dict(E=(27,16),pos=(16,16),W=(16,48),O=(16,16),U=(16,64),D=(64,16),H=(16,27))
w={k:rng.normal(0,.08,s) for k,s in shapes.items()}

def rms(x):
    return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)

def back(x,g):
    y=rms(x)
    return (g-y*(g*y).mean(-1,keepdims=True))/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)

def soft(x):
    a=np.exp(x-x.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)

def step(name):
    ids=[26]+[ord(c)-97 for c in name]+[26]
    n=len(ids)-1
    a=w['E'][ids[:-1]]+w['pos'][:n]
    x=rms(a)
    h=rms(x)
    q,k,v=(h@w['W']).reshape(n,3,4,4).transpose(1,2,0,3)
    score=q@k.transpose(0,2,1)/2
    p=soft(np.where(np.tri(n),score,-np.inf))
    att=(p@v).transpose(1,0,2).reshape(n,16)
    z=x+att@w['O']
    f=rms(z)
    u=np.maximum(f@w['U'],0)
    y=z+u@w['D']
    prob=soft(y@w['H'])
    idx=(np.arange(n),ids[1:])
    loss=-np.log(prob[idx]).mean()
    prob[idx]-=1
    prob/=n
    dy=prob@w['H'].T
    du=(dy@w['D'].T)*(u>0)
    dz=dy+back(z,du@w['U'].T)
    do=(dz@w['O'].T).reshape(n,4,4).transpose(1,0,2)
    dv=p.transpose(0,2,1)@do
    dp=do@v.transpose(0,2,1)
    ds=p*(dp-(dp*p).sum(-1,keepdims=True))
    dq=ds@k/2
    dk=ds.transpose(0,2,1)@q/2
    grad=np.stack([dq,dk,dv]).transpose(2,0,1,3).reshape(n,48)
    da=back(a,dz+back(x,grad@w['W'].T))
    g={k:np.zeros_like(v) for k,v in w.items()}
    np.add.at(g['E'],ids[:-1],da)
    g['pos'][:n]=da
    g.update(W=h.T@grad,O=att.T@dz,U=f.T@du,D=u.T@dy,H=y.T@prob)
    sample={'Wq':w['W'][:,:16],'Q':q.transpose(1,0,2).reshape(n,16),'P₀':p[0],
            'FFN':u,'dY':dy,'dWq':g['W'][:,:16]}
    return loss,g,sample

m={k:0 for k in w}
v=m.copy()
for t,name in enumerate(rng.permutation(names)[:1000],1):
    loss,g,_=step(name)
    for key in w:
        m[key]=.85*m[key]+.15*g[key]
        v[key]=.99*v[key]+.01*g[key]**2
        w[key]-=.01*(1-(t-1)/1000)*m[key]/(1-.85**t)/(np.sqrt(v[key]/(1-.99**t))+1e-8)

loss,g,sample=step('olivia')
for key in w:
    i=np.unravel_index(abs(g[key]).argmax(),w[key].shape)
    old=w[key][i]
    w[key][i]=old+1e-6
    plus=step('olivia')[0]
    w[key][i]=old-1e-6
    minus=step('olivia')[0]
    w[key][i]=old
    assert np.isclose((plus-minus)/2e-6,g[key][i],atol=1e-7)
print('cross entropy',loss)
data={}
for k,a in sample.items():
    print(k,a.shape,abs(a).max())
    data[k]=dict(cols=a.shape[1],data=a.flatten().round(10).tolist())
Path(__file__).with_name('tensors.js').write_text('const measured='+json.dumps(data,ensure_ascii=False)+'\n')
