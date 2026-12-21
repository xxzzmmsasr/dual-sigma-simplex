"""Rescore archived predictions in a fresh folder without retraining or generating."""
from pathlib import Path
import argparse, csv, json, math, shutil, subprocess, sys
S=Path(__file__).resolve().parent
P=S.parent

def run(script,*args):
    subprocess.run([sys.executable,'-B',str(S/script),*map(str,args)],check=True)

def same(a,b):
    if a==b: return True
    try: return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11)
    except (TypeError, ValueError): return False

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    opt=ap.parse_args()
    root=opt.root.resolve()
    if (root/'simplex/simplex/scoring.py').is_file(): root=root/'simplex'
    if not (root/'simplex/scoring.py').is_file(): raise SystemExit('Missing original scoring module. See origin/README.md.')
    dest=opt.out.resolve()
    if dest.exists(): raise SystemExit('Choose a new --out folder. Nothing was overwritten.')
    shutil.copytree(P/'outputs',dest)
    # The two counts of trainable parameters used by summary.py come from checks.json.
    shutil.copyfile(P/'results/checks.json',dest/'checks.json')
    run('offline.py','--outputs',dest)
    run('paired.py',dest)
    run('branch_check.py','--root',root,'--out',dest)
    run('summary.py',dest)
    run('compare_abc.py','--root',root,'--ac',dest,'--out',dest)
    for name in ('paired','branches','summary','summary_abc','steps_abc','paired_abc','branches_abc'):
        path=name+'.csv'
        for n,(row1,row2) in enumerate(zip(read(P/'results'/path),read(dest/path),strict=True),1):
            if not all(same(a,b) for a,b in zip(row1,row2,strict=True)):
                raise ValueError(f'{path} differs at row {n}. Check NumPy version, scoring code and input files.')
        print('PASS',path)
    q=json.loads((dest/'checks_abc.json').read_text())
    if q['rounded_reference_with_original_input']['joint']!=5000: raise ValueError('Rounding audit failed')
    print('All seven tables agree. The recorded generation times were reused.')
if __name__=='__main__':main()
