"""Small standalone generator. Write JSONL for any subset without fetching weights."""
from pathlib import Path
import json, random, argparse, math
from offline import trace

def questions(cfg,key,n):
    c=cfg['generation']
    rng=random.Random(cfg['splits'][key]['seed'])
    def logdraw(key):
        low,high=c[key]
        return math.exp(rng.uniform(math.log(low),math.log(high)))
    def coordinate():
        return rng.uniform(-c['radius'],c['radius'])
    for _ in range(n):
        a=rng.uniform(*c['a'])
        b=logdraw('b')
        while True:
            vec=[complex(coordinate(),coordinate()) for _ in range(3)]
            if ((vec[1]-vec[0]).conjugate()*(vec[2]-vec[0])).imag: break
        lo,hi=c['budget']
        eps=logdraw('epsilon')
        steps=lo+math.floor((hi-lo+1)*rng.random())
        prefix=['<BOS>',a,b,*([z.real,z.imag] for z in vec),eps,steps]
        row=trace(prefix)
        trace(prefix,row)
        yield {'prefix_length':8,'sequence':row}

if __name__=='__main__':
    cfg=json.loads((Path(__file__).resolve().parents[1]/'data/splits.json').read_text(encoding='utf8'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=cfg['splits'],default='test')
    p.add_argument('--n',type=int)
    p.add_argument('--out',required=True,type=Path)
    opts=p.parse_args()
    total=cfg['splits'][opts.split]['n']
    n=total if opts.n is None else opts.n
    if not 1<=n<=total: p.error(f'Expected 1 to {total} rows')
    with opts.out.open('x',encoding='utf8') as f:
        for item in questions(cfg,opts.split,n):
            f.write(json.dumps(item)+'\n')
    print(f'Generated and replayed {n} {opts.split} examples in {opts.out}')
