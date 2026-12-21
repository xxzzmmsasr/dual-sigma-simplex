"""Check the two decoder heads, holding query and geometry fixed. CPU only.
Run from any working directory. --root points to the repo's outer simplex/ folder.
"""
from pathlib import Path
import argparse, json, math, sys, copy, hashlib
import torch
import numpy as np

def checks(root,out):
    sys.path.insert(0,str(root.resolve()))
    from simplex.joint_mixed import MixedDecoder, SplitSigmaDecoder, SCALAR, POINT, PAD, TOKEN_ID
    from simplex.solver import PREFIX
    from simplex.data import Batches
    from simplex.evaluate import generate
    from simplex.runtime import setup
    setup('cpu')
    paths=[root/'task4/shared/1m/last.pt',root/'control-3epochs/1m/last.pt']
    test=root/'data/short-test.jsonl'
    with test.open(encoding='utf-8') as f:
        rows=[json.loads(x)['sequence'] for x in f]
    assert len(rows)==5000
    a,c=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    assert a['epoch']==c['epoch']==3
    cfg=a['config']
    keys=['width','ff_width','heads','layers','seed','scale','training_samples','training_seed',
          'steps_per_epoch','batch_size','micro_batch_size','optimizer','lr','warmup','weight_decay','clip']
    assert all(cfg[k]==c['config'][k] for k in keys)
    args={k:cfg[k] for k in keys[:4]}
    A=MixedDecoder(**args); A.load_state_dict(a['state'])
    clone=SplitSigmaDecoder(**args)
    st=dict(a['state'])
    st['value_log_sigma']=st['log_sigma'].clone()
    st['value_sigma_delta.weight']=st['sigma_delta.weight'].clone()
    clone.load_state_dict(st)
    C=SplitSigmaDecoder(**args); C.load_state_dict(c['state'])
    for m in (A,clone,C): m.eval().double().requires_grad_(False)
    scale=cfg['scale']
    maxima={}
    def compare(k,x,y):
        diff=(x-y).abs().max().item()
        maxima[k]=max(maxima.get(k,0.),diff)
        torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-8)
    def parts(model,r,labels,truth):
        loss,m,sc,pt=model.nll(r,labels,truth)
        s,v=(r[:,-2],r[:,-1]) if isinstance(model,SplitSigmaDecoder) else (r[:,-1],r[:,-1])
        dim=labels.eq(SCALAR).double()+2*labels.eq(POINT).double()
        sq=torch.where(labels.eq(SCALAR),(sc-truth[:,0]).square(),
                       torch.where(labels.eq(POINT),(pt-truth).square().sum(1),0.))
        zz=sq*torch.exp(-2*v)
        slot=-m.log_softmax(-1).gather(1,labels[:,None]).squeeze(1)
        val=dim*(v+.5*math.log(2*math.pi))+.5*zz
        compare('loss_decomposition',slot+val,loss)
        return loss,m.softmax(-1),sc,pt,s,v,dim,zz,slot,val
    def forward(m,ids,values,mask):
        with torch.no_grad():
            return m(ids[:,:-1],values[:,:-1])[0][:,PREFIX-1:][mask]
    grad_parts=[]
    stats={k:[] for k in ['A','C']}
    for ids,values in Batches(rows,scale).batches(32):
        values=values.double()
        mask=ids[:,PREFIX:].ne(PAD)
        labels=ids[:,PREFIX:][mask]; truth=values[:,PREFIX:][mask]
        prev=ids[:,PREFIX-1:-1][mask]
        ra,rb,rc=[forward(m,ids,values,mask) for m in (A,clone,C)]
        pa=parts(A,ra,labels,truth); pb=parts(clone,rb,labels,truth); pc=parts(C,rc,labels,truth)
        for j,name in enumerate(['NLL','probability','scalar_mean','point_mean','slot_logscale','value_logscale']):
            compare('copy_'+name,pa[j],pb[j])
        rz=rb.clone(); rz[:,-1]+=math.log(2)
        pz=parts(clone,rz,labels,truth)
        for j in [1,2,3,4]: compare('double_'+str(j),pz[j],pb[j])
        compare('double_NLL_delta',pz[0]-pb[0],pb[6]*math.log(2)-.375*pb[7])
        # Treat the two log-scales at a copied shared model as independent leaves.
        r=rb.detach().requires_grad_(True)
        loss,masses,_,_=clone.nll(r,labels,truth)
        gs,gv=torch.autograd.grad(loss.sum(),r)[0][:,-2:].unbind(-1)
        # Analytic derivatives of the shifted logits. Keep blocked logits out of sums.
        dims=torch.zeros(masses.shape[-1],dtype=torch.float64); dims[SCALAR]=1; dims[POINT]=2
        b=(1+2*(rb[:,-2:-1]+.5*math.log(2*math.pi)))*dims-2*masses.detach()
        b=b.masked_fill(~torch.isfinite(masses),0.)
        gs_formula=(pb[1]*(b-b.gather(1,labels[:,None]))).sum(1)
        compare('slot_derivative',gs,gs_formula); compare('value_derivative',gv,pb[6]-pb[7])
        r0=ra.detach().requires_grad_(True)
        g0=torch.autograd.grad(A.nll(r0,labels,truth)[0].sum(),r0)[0][:,-1]
        compare('sum_derivative',g0,gs+gv)
        grad_parts.append(torch.stack((gs,gv,labels.double(),prev.double()),dim=1).numpy())
        for k,p in [('A',pa),('C',pc)]:
            stats[k].append(torch.stack([p[8],p[9],p[4],p[5],p[6]],1).numpy())
    gs,gv,labels,prev=np.concatenate(grad_parts).T
    def summary(mask):
        opposite=(gs*gv<0)&mask
        res={'n':int(mask.sum()),'opposite':int(opposite.sum()),'rate':float(opposite.sum()/mask.sum())}
        for threshold in [1e-6,1e-3,1e-2]:
            active=mask & (np.minimum(abs(gs),abs(gv))>threshold)
            res[str(threshold)]={'active':int(active.sum()),'active_opposite':int((active&opposite).sum())}
        # A scale-free cancellation index. Exclude simultaneous zeros.
        size=abs(gs)+abs(gv)
        use=mask & (size>0)
        res['cancellation_mean']=float((1-abs(gs[use]+gv[use])/size[use]).mean())
        res['cancellation_ge_half']=int(((abs(gs+gv)<=.5*size)&use).sum())
        return res
    roles={'all_numeric':labels>=SCALAR,'scalar':labels==SCALAR,'point':labels==POINT,
           'reflect_point':(labels==POINT)&(prev==TOKEN_ID['REFLECT'])}
    diag={k:summary(mask) for k,mask in roles.items()}
    summary_nll={}
    for k,items in stats.items():
        slot,val,s,v,dim=np.concatenate(items).T
        num=dim>0
        summary_nll[k]={'slot_nll':float(slot.mean()),'value_nll':float(val.mean()),
                        'joint_nll':float((slot+val).mean()),'numeric_median_sigma_s':float(np.median(np.exp(s[num]))),
                        'numeric_median_sigma_v':float(np.median(np.exp(v[num]))),
                        'numeric_median_abs_log_ratio':float(np.median(abs(s[num]-v[num])))}
    print('Checked target objects:',len(labels),diag,summary_nll,flush=True)
    # Original generate() uses FP32. Execute matched interventions on the same prefixes.
    clone.float()
    two=copy.deepcopy(clone)
    with torch.no_grad(): two.value_log_sigma.add_(math.log(2))
    unchanged=0
    for start in range(0,len(rows),64):
        prefixes=[x[:PREFIX] for x in rows[start:start+64]]
        y0=generate(clone,prefixes,scale,'cpu')
        y1=generate(two,prefixes,scale,'cpu')
        unchanged+=sum(x==y for x,y in zip(y0,y1))
    result={'scope':'full test, FP64 teacher forcing on FP32-packed inputs; FP32 greedy copy vs doubled value sigma',
            'torch':str(torch.__version__),'files':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[test]},
            'A_params':sum(p.numel() for p in A.parameters()),'C_params':sum(p.numel() for p in C.parameters()),
            'valid_targets':len(labels),'maximum_absolute_difference':maxima,'grad_at_A':diag,
            'nll_per_valid_target':summary_nll,'greedy_unchanged':unchanged,'greedy_total':len(rows)}
    out.mkdir(exist_ok=True,parents=True)
    (out/'checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Identical traces:',unchanged,'/',len(rows))
    assert unchanged==len(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',default=Path(__file__).resolve().parent/'results',type=Path)
    args=parser.parse_args()
    checks(args.root,args.out)
