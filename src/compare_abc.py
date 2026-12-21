"""Reproduce the 1M, epoch-3 test comparison from the original repo and A/C results.

Use python compare_abc.py --root REPOSITORY --ac outputs --out NEW_DIR
If NEW_DIR/B exists the saved discrete predictions are rescored, not regenerated.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

CHECKPOINTS = {
    'A': 'task4/shared/1m/last.pt',
    'B': 'task4/discrete-5dp/1m/epoch-3.pt',
    'C': 'control-3epochs/1m/last.pt',
}
EXPECTED = {
    'A': 'f5d99e3802634e1c1594636bae55002b86c4859072081f52b565d62a87dc8775',
    'B': 'ee08a236b1f9be09e523346bb72df854bb8cde24d8f89758cc1812ebd6ed7497',
    'C': 'f9ea16adbd70309b1b5e68fbce86e51314491d91b7c006300035675e0450d59c',
    'test': 'de522bb598f39ea9c4a1dd94c5d296781c741fd95483fb5fe990b682be2330b5'
}
FIELDS = ('parseable', 'answer', 'length_match', 'type_match', 'matched', 'legal',
          'joint', 'first_three', 'eos')
N = 5000
SEED, DRAWS = 20261221, 50000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f]


def write_csv(path, records):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def equal(x, y):
    if isinstance(x, float) and isinstance(y, (float, int)):
        return math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-12)
    return x == y


def paired(rows, first, second, metric):
    # The empirical distribution of paired differences is supported on -1, 0, 1.
    pairs = Counter((r[first][metric], r[second][metric]) for r in rows)
    n = len(rows)
    a, b, both, neither = (pairs[k] for k in [(1, 0), (0, 1), (1, 1), (0, 0)])
    sims = np.random.default_rng(SEED).multinomial(n, np.array([a, both+neither, b])/n, DRAWS)
    lo, hi = np.percentile(100*(sims[:, 2]-sims[:, 0])/n, [2.5, 97.5])
    return dict(contrast=second+'-'+first, metric=metric, n=n, first_only=a,
                second_only=b, both=both, neither=neither, first_success=both+a,
                second_success=both+b, delta_pp=100*(b-a)/n,
                paired_p025_pp=float(lo), paired_p975_pp=float(hi))


def grouped(rows, label):
    n = len(rows)
    info = dict(group=label, n=n)
    for tag in CHECKPOINTS:
        for k in FIELDS[:7]:
            count = sum(r[tag][k] for r in rows)
            info[tag+'_'+k] = count
            info[tag+'_'+k+'_pct'] = round(100*count/n, 6) if n else ''
    return info


def main(root, ac, out):
    root, ac, out = root.resolve(), ac.resolve(), out.resolve()
    if (root/'simplex/simplex/evaluate_discrete.py').is_file():
        root = root/'simplex'
    check((root/'simplex/evaluate_discrete.py').is_file(), 'Use --root REPOSITORY or REPOSITORY/simplex')
    test = root/'data/short-test.jsonl'
    sources = {tag: root/path for tag, path in CHECKPOINTS.items()}
    sources['test'] = test
    for key, path in sources.items():
        data = path.read_bytes()
        if key == 'test':
            data = data.replace(b'\r\n', b'\n')
        check(hashlib.sha256(data).hexdigest() == EXPECTED[key], f'Unexpected snapshot for {path}')
    for name in 'AC':
        check((ac/name/'predictions.jsonl').is_file(), f'Need A/C predictions in {ac}')
    out.mkdir(parents=True, exist_ok=True)
    if not (out/'B').exists():
        # Original evaluator uses torch.load(..., weights_only=True).
        subprocess.run([sys.executable, '-B', '-m', 'simplex.evaluate_discrete', CHECKPOINTS['B'],
                        '--device', 'cpu', '--split', 'test', '--output', str(out/'B')],
                       cwd=root, check=True)
    import torch
    sys.path.insert(0, str(root))
    from simplex.checker import check_trace
    from simplex.scoring import score, summarize, TOL
    from simplex.simplex_discrete import encode, decode
    from simplex.solver import PREFIX, ACTIONS
    refs = jsonl(test)
    check(len(refs) == N and len({json.dumps(x['sequence'][:PREFIX]) for x in refs}) == N,
          'Unexpected number of unique test prompts')
    folders = {'A': ac/'A', 'B': out/'B', 'C': ac/'C'}
    meta = {k: load(d/'metrics.json') for k,d in folders.items()}
    cfg = {k: load((root/p).with_name('config.json')) for k,p in CHECKPOINTS.items()}
    archived = {}
    with (root/'task4/results.csv').open(encoding='utf-8-sig', newline='') as f:
        for x in csv.DictReader(f):
            if x['size'] == '1m':
                archived[{'shared':'A','discrete':'B','split':'C'}[x['model']]] = float(x['train_s'])
    pred = {k: jsonl(d/'predictions.jsonl') for k,d in folders.items()}
    for k, m in meta.items():
        check((m['split'], m['epoch'], m['decoding'], m['device'], m['free']['samples'], len(pred[k])) ==
              ('test', 3, 'greedy', 'cpu', N, N), f'Unexpected evaluation setup for {k}')
        check((cfg[k]['seed'],cfg[k]['training_seed'],cfg[k]['epochs'],cfg[k]['steps_per_epoch']) ==
              (46, 43, 3, 1565), f'Unexpected training setup for {k}')
    # A symbol is identified only by its modality in type_match. matched also checks its identity.
    def typ(x):
        return 'symbol' if isinstance(x, str) else 'point' if isinstance(x, list) else 'scalar'

    rows, oracle = [], Counter()
    for i, doc in enumerate(refs, 1):
        y = doc['sequence']
        check(doc['prefix_length'] == PREFIX, f'Invalid reference prefix {i}')
        check_trace(y, atol=1e-10)
        ids, start = encode(y)
        rounded = y[:PREFIX]+decode(ids[start:])
        r = score(rounded, y)
        oracle.update({k:int(r[k]) for k in ['parseable','matched','legal','joint']})
        oracle['answer'] += int(r['parseable'] and max(r['point_error'],r['value_error']) < TOL)
        row = {'actions': {s for s in y[PREFIX:] if isinstance(s, str)}, 'steps': y.count('REFLECT')}
        for k in CHECKPOINTS:
            saved = pred[k][i-1]
            tr = saved['sequence']
            check(tr[:PREFIX] == y[:PREFIX], f'Input mismatch {k}, row {i}')
            if k == 'B':
                check(decode(saved['output_ids']) == tr[PREFIX:] and start == saved['prefix_tokens'],
                      f'B token mismatch at row {i}')
            cur = score(tr, y)
            for field, value in cur.items():
                if field == 'replay_error':
                    ok = (saved[field] or {}).get('position') == (value or {}).get('position')
                else:
                    ok = equal(value, saved[field])
                check(ok, f'Replay mismatch for {k} row {i}, {field}')
            cur.update(answer=cur['parseable'] and max(cur['point_error'], cur['value_error']) < TOL,
                       length_match=len(tr) == len(y),
                       type_match=tuple(map(typ, tr[PREFIX:])) == tuple(map(typ, y[PREFIX:])),
                       first_three=len(tr) >= PREFIX+3 and all(
                           type(tr[j]) in (int,float) and abs(tr[j]-y[j]) <= TOL
                           for j in range(PREFIX,PREFIX+3)),
                       output_objects=len(tr)-PREFIX, reference_objects=len(y)-PREFIX,
                       output_positions=len(saved['output_ids']) if k == 'B' else len(tr)-PREFIX,
                       reference_positions=len(ids)-start if k == 'B' else len(y)-PREFIX,
                       full_reference_positions=len(ids) if k == 'B' else len(y))
            check(not cur['matched'] or cur['type_match'], 'Inconsistent identity match')
            row[k] = cur
        rows.append(row)
    summary = []
    for tag in CHECKPOINTS:
        sub = [r[tag] for r in rows]
        free = meta[tag]['free']
        recalc = summarize(sub)
        for key in ('parseable','matched','legal','joint','eos','samples','thresholds','tolerance'):
            check(free[key] == recalc[key], f'{tag}: {key} mismatch')
        for key in ('point_error','value_error'):
            check(free[key]['count']==recalc[key]['count'] and equal(free[key]['mean'],recalc[key]['mean']),
                  f'{tag}: {key} mismatch')
        entry = dict(model=tag, n=N, parameters=cfg[tag]['parameters'], train_steps=4695,
                     archived_train_s_mps=archived[tag], free_s_cpu=free['seconds'])
        for key in FIELDS:
            entry[key] = sum(x[key] for x in sub)
            entry[key+'_pct'] = round(100*entry[key]/N, 6)
        entry.update(error_n=free['point_error']['count'], point_mean=recalc['point_error']['mean'],
                     value_mean=recalc['value_error']['mean'], position_unit='token' if tag=='B' else 'object')
        for key in ('output_objects','reference_objects','output_positions',
                    'reference_positions','full_reference_positions'):
            entry['mean_'+key] = mean(x[key] for x in sub)
        summary.append(entry)
        print(tag, entry)
    write_csv(out/'summary_abc.csv', summary)
    write_csv(out/'paired_abc.csv', [paired(rows, i, j, metric)
                                    for i,j in ('AC','BA','BC') for metric in ('joint','answer')])
    write_csv(out/'branches_abc.csv', [grouped([r for r in rows if action in r['actions']], action)
                                       for action in ACTIONS])
    write_csv(out/'steps_abc.csv', [grouped([r for r in rows if r['steps']==i],i) for i in range(4)]
              + [grouped([r for r in rows if r['steps']>=2],'2+3')])
    checks = dict(samples=N, replayed_predictions=3*N, rounded_reference_with_original_input=dict(oracle),
                  canonical_sha256=EXPECTED, comparison_python=sys.version.split()[0],
                  comparison_torch=str(torch.__version__), comparison_numpy=str(np.__version__),
                  paired_resamples=DRAWS, seed=SEED, reference_action_groups_overlap=True,
                  inference='CPU greedy epoch 3; archived training times on MPS', tolerance=TOL)
    (out/'checks_abc.json').write_text(json.dumps(checks, indent=2)+'\n', encoding='utf-8')
    print('Read and replayed all 15,000 predictions. Reference-only rounding check:', dict(oracle))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Local project checkout or outer simplex/')
    p.add_argument('--ac', type=Path, required=True, help='Results folder with A/ and C/')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent,
                   help='Output folder. An existing B/ is reused, otherwise B is generated.')
    args = p.parse_args()
    main(args.root, args.ac, args.out)
