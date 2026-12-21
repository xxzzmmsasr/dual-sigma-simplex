"""Executable counterexample. Analytic values are compared to the project's own NLL."""
import argparse, math, json, sys
from pathlib import Path

def exact():
    A=math.log(12)+1/8
    C=math.log(1+2*math.sqrt(10))-math.log(2)+.5
    return {'shared_t':1.,'dual_t':math.sqrt(10),'dual_r':.5,
            'shared_nll':A,'dual_nll':C,'gap_nats':A-C,
            'gs_at_shared':-.75,'gv_at_shared':.75,'shared_grad':0.}
def verify(root):
    sys.path.insert(0,str(root.resolve()))
    import torch
    from simplex.joint_mixed import MixedDecoder,SplitSigmaDecoder,SCALAR
    torch.manual_seed(46)
    # Zero-pad the 3D geometry to width four for the decoder. No backbone is used.
    def model(cls):
        m=cls(width=4,heads=1,layers=0,ff_width=8).double().eval()
        m.requires_grad_(False)
        assert m.allowed.sum().item()==10
        angle=torch.arange(10,dtype=torch.float64)*(math.pi/5)
        m.symbols.weight.zero_()
        m.symbols.weight[2:,0]=angle.cos(); m.symbols.weight[2:,1]=angle.sin()
        m.offset.zero_(); m.offset[2]=1
        m.directions.copy_(torch.eye(4,1,dtype=torch.float64))
        m.point_offset.zero_(); m.point_offset[2]=-1
        m.point_directions.copy_(torch.eye(4,2,dtype=torch.float64))
        return m
    k=torch.tensor([SCALAR])
    z=math.sqrt(2*math.pi)
    y=torch.tensor([[1/(2*z),0]],dtype=torch.float64)
    def eval_at(m,*scales):
        r=torch.tensor([[0.]*4+[math.log(u/z) for u in scales]],dtype=torch.float64,requires_grad=True)
        loss=m.nll(r,k,y)[0].sum()
        g=torch.autograd.grad(loss,r)[0][0,4:].tolist()
        return loss.item(),g
    A=model(MixedDecoder); C=model(SplitSigmaDecoder)
    a,h=eval_at(A,1)
    b,g=eval_at(C,1,1)
    c,hc=eval_at(C,math.sqrt(10),.5)
    ans=exact()
    errors=[abs(a-ans['shared_nll']),abs(b-a),abs(c-ans['dual_nll']),abs(g[0]+.75),abs(g[1]-.75),abs(h[0]),*map(abs,hc)]
    assert max(errors)<1e-12 and a>c
    return {'A_nll':a,'C_at_copy':b,'C_nll':c,'C_gradient_at_copy':g,'A_gradient_at_optimum':h,'C_gradient_at_optimum':hc,'max_abs_error':max(errors)}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,help="path to outer simplex/ for verification with PyTorch")
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    r={'analytic':exact()}
    if args.root: r['decoder']=verify(args.root)
    s=json.dumps(r,indent=2)+'\n'
    print(s)
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        (args.out/'counterexample.json').write_text(s,encoding='utf-8')
