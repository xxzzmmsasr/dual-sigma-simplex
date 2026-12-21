"""Recompute paired comparisons from original test records. Needs only numpy."""
import argparse, json, csv
from pathlib import Path
import numpy as np

def load(folder):
    with (folder/'predictions.jsonl').open(encoding='utf-8') as f:
        records=[json.loads(x) for x in f]
    m=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    assert m['split']=='test' and m['epoch']==3 and m['decoding']=='greedy'
    assert len(records)==m['free']['samples']==5000
    for r in records:
        r['answer']=r['parseable'] and max(r['point_error'],r['value_error']) < .1
        assert r['legal']==(r['matched'] and r['replay_error'] is None)
        assert r['joint']==(r['legal'] and r['answer'])
    for name in ('joint','parseable','matched','legal','answer'):
        count=sum(int(x[name]) for x in records)
        assert count==(m['free'][name] if name!='answer' else m['free']['thresholds']['0.1']['both'])
    return records

def paired(a,c):
    """Multinomial draws of (-1,0,+1) are exact empirical paired bootstraps for a binary mean difference."""
    n=len(a)
    losses=int(np.sum(a & ~c)); wins=int(np.sum(~a & c)); both=int(np.sum(a & c))
    rng=np.random.default_rng(20261221)
    x=rng.multinomial(n,np.array([losses,n-losses-wins,wins])/n,50000)
    ci=np.percentile(100*(x[:,2]-x[:,0])/n,[2.5,97.5])
    return dict(n=n,A=int(a.sum()),C=int(c.sum()),A_only=losses,C_only=wins,both=both,
                neither=n-losses-wins-both,delta_pp=(wins-losses)*100/n,CI95_pp=ci.tolist())

def main(folder):
    A,C=[load(folder/x) for x in 'AC']
    assert len({json.dumps(a['sequence'][:8]) for a in A})==len(A)
    for a,c in zip(A,C):
        assert a['sequence'][:8]==c['sequence'][:8]
        assert all(a[k]==c[k] for k in ('reference_updates','reference_point','reference_value'))
    updates=np.asarray([a['reference_updates'] for a in A])
    out={}
    for field in ['parseable','matched','answer','legal','joint']:
        a,c=(np.array([r[field] for r in s],dtype=bool) for s in [A,C])
        out[field]=paired(a,c)
    for label,mask in [(str(i),updates==i) for i in range(4)]+[('2_3',updates>=2)]:
        out['joint_steps_'+label]=paired(a[mask],c[mask])
    (folder/'paired.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    with (folder/'paired.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['test_row','reference_updates','A_joint','C_joint','A_answer','C_answer'])
        for i,(p,q) in enumerate(zip(A,C),1):
            w.writerow([i,p['reference_updates'],int(p['joint']),int(q['joint']),int(p['answer']),int(q['answer'])])
    for k,z in out.items(): print(k,z)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path,help='Working folder containing predictions and metadata')
    main(parser.parse_args().results)
