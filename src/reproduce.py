"""Rerun from an existing project checkout, without modifying the checkout."""
from pathlib import Path
import hashlib,subprocess,sys,argparse,json
HERE=Path(__file__).resolve().parent

def main(root,out):
    root=root.resolve()
    if (root/'simplex/simplex/evaluate.py').exists():
        root=root/'simplex'
    if not (root/'simplex/evaluate.py').is_file():
        raise SystemExit('Use --root <repository> or --root <repository>/simplex')
    out=out.resolve()
    if out.exists():
        raise SystemExit('Please choose a new --out folder so the previous results stay intact.')
    baseline=json.loads((HERE.parent/'results/checks.json').read_text(encoding='utf8'))
    for name,digest in baseline['files'].items():
        target=root/name
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            raise SystemExit(f'Input missing or different: {name}. Check the 397a556 snapshot and line endings.')
    out.mkdir(parents=True)
    def run(*args):
        print('Running',*args,flush=True)
        subprocess.run([sys.executable,'-B',*map(str,args)],cwd=root,check=True)
    for letter,path in [('A','task4/shared/1m/last.pt'),('C','control-3epochs/1m/last.pt')]:
        run('-m','simplex.evaluate',path,'--split','test','--device','cpu','--output',out/letter)
    run(HERE/'paired.py',out)
    for script in ['branch_check.py','counterexample.py','verify.py']:
        run(HERE/script,'--root',root,'--out',out)
    run(HERE/'summary.py',out)
    print('Saved',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE/'rerun')
    args=parser.parse_args()
    main(args.root,args.out)
