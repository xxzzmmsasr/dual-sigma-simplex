"""A standalone implementation of report pp. 8-10. Use normalized coordinates.
Input is one query, candidate offsets and orthonormal directions. Outputs a
joint mixed distribution. This does not require or approximate the Transformer.
"""
import math, random, json
from dataclasses import dataclass

def inner(left,right):
    return math.fsum(a*b for a,b in zip(left,right,strict=True))

@dataclass(frozen=True)
class Slot:
    name: str
    offset: tuple
    axes: tuple=()
    def project(self,q):
        delta=[x-y for x,y in zip(q,self.offset,strict=True)]
        for i,x in enumerate(self.axes):
            for j,y in enumerate(self.axes):
                if abs(inner(x,y)-int(i==j))>1e-10: raise ValueError('Orthonormal axes required')
        mu=tuple(inner(x,delta) for x in self.axes)
        residual=[z-math.fsum(a[i]*m for a,m in zip(self.axes,mu,strict=True))
                  for i,z in enumerate(delta)]
        return mu,inner(residual,residual)

class Distribution:
    def __init__(self,query,slots,sigma_s,sigma_v=None):
        self.slots=tuple(slots)
        self.s=sigma_s
        self.v=sigma_s if sigma_v is None else sigma_v
        if min(self.s,self.v)<=0:raise ValueError('Scales must be positive')
        self.mu,self.d2=zip(*(slot.project(query) for slot in self.slots))
        a=[len(u)*math.log(math.sqrt(math.tau)*self.s)-d/(2*self.s**2)
           for u,d in zip(self.mu,self.d2)]
        b=max(a)
        z=math.log(math.fsum(math.exp(x-b) for x in a))
        self.logp=tuple((x-b)-z for x in a)
        self.p=tuple(math.exp(x) for x in self.logp)
    def decode(self,rng=None):
        """Pass a seeded random.Random to sample. By default use greedy slot and mean."""
        if rng is None:
            i=max(range(len(self.slots)),key=self.logp.__getitem__)
            y=self.mu[i]
        else:
            i=rng.choices(range(len(self.slots)),self.p)[0]
            y=tuple(rng.gauss(x,self.v) for x in self.mu[i])
        return self.slots[i].name,y
    def nll_grad(self,k,y=()):
        if len(y)!=len(self.mu[k]): raise ValueError('Wrong target dimension')
        err=math.dist(y,self.mu[k])**2/self.v**2
        nll=-self.logp[k]+len(y)*math.log(math.sqrt(math.tau)*self.v)+err/2
        a=[len(u)+d/self.s**2 for u,d in zip(self.mu,self.d2)]
        return nll,inner(self.p,a)-a[k],len(y)-err

def demo():
    # Match the construction with ten point masses, one line and one plane.
    slots=[Slot(f'op{j}',(math.cos(j*math.pi/5),math.sin(j*math.pi/5),0)) for j in range(10)]
    slots.extend([Slot('value',(0,0,1),((1,0,0),)),Slot('xy',(0,0,-1),((1,0,0),(0,1,0)))])
    z=math.sqrt(math.tau)
    def model(t,r=None):
        return Distribution((0,0,0),slots,t/z,None if r is None else r/z)
    A=model(1)
    C=model(math.sqrt(10),.5)
    copy=model(1,1)
    assert A.p==copy.p and A.v==copy.v
    target=(.5/z,)
    loss,gs,gv=A.nll_grad(10,target)
    new,ds,dv=C.nll_grad(10,target)
    assert abs(gs+.75)+abs(gv-.75)+abs(ds)+abs(dv)<1e-12
    assert new<loss and abs(sum(C.p)-1)<1e-12
    assert C.decode()==model(math.sqrt(10),1).decode()
    return dict(shared_nll=loss,shared_logscale_gradient=gs+gv,slot_gradient=gs,
                value_gradient=gv,dual_nll=new,gap=loss-new,dual_greedy=C.decode(),
                one_sample=C.decode(random.Random(46)))
if __name__=='__main__':
    print(json.dumps(demo(),indent=2))
