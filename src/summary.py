"""Quick local check and A/C table. Standard library only. No network or model needed."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))

def main(folder):
    checks=read_json(folder/'checks.json')
    paired=read_json(folder/'paired.json')
    rows=[]
    pred={}
    for model in ('A','C'):
        m=read_json(folder/model/'metrics.json')
        f=m['free']
        tf=m['teacher_forced']
        with (folder/model/'predictions.jsonl').open(encoding='utf8') as file:
            records=[json.loads(x) for x in file]
        pred[model]=records
        n=len(records)
        assert n==f['samples']==5000 and m['split']=='test' and m['epoch']==3 and f['tolerance']==.1
        for r in records:
            r['answer']=r['parseable'] and max(r['point_error'],r['value_error'])<.1
            assert r['legal']==(r['matched'] and r['replay_error'] is None)
            assert r['joint']==(r['legal'] and r['answer'])
        counts={k:sum(r[k] for r in records) for k in ['parseable','answer','matched','legal','joint']}
        for k,v in counts.items():
            assert v==paired[k][model]
            assert v==(f[k] if k!='answer' else f['thresholds']['0.1']['both'])
        rows.append([model,'shared' if model=='A' else 'dual',m['split'],n,checks[model+'_params'],3,4695,
                     m['decoding'],f['tolerance'],*[f'{100*v/n:.2f}' for v in counts.values()],
                     counts['joint'],f['point_error']['count'],f"{f['point_error']['mean']:.6f}",
                     f"{f['value_error']['mean']:.6f}",f"{tf['joint_nll']:.6f}",m['device'],f"{f['seconds']:.3f}"])
        print(model,counts)
    assert len({json.dumps(p['sequence'][:8]) for p in pred['A']})==5000
    net=Counter()
    for i,(a,c) in enumerate(zip(pred['A'],pred['C'],strict=True),1):
        assert a['sequence'][:8]==c['sequence'][:8]
        assert all(a[k]==c[k] for k in ['reference_updates','reference_value','reference_point'])
        net[a['reference_updates']]+=int(c['joint'])-int(a['joint'])
        if i in [117,147]:
            for k,r in [('A',a),('C',c)]:
                print(i,k,'answer',r['answer'],'legal',r['legal'],'first replay error',r['replay_error'])
    for k,v in sorted(net.items()):
        step=paired['joint_steps_'+str(k)]
        assert v==step['C']-step['A']
        print('reference updates',k,'net',v)
    print('joint net',sum(net.values()),'of 5000. Paired 95% CI in percentage points',paired['joint']['CI95_pp'])
    with (folder/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['组别','尺度','数据划分','题数','参数量','训练轮数','更新次数','解码','容差','可解析率(%)',
        '答案正确率(%)','指令类型及终止匹配率(%)','整链合法率(%)','联合成功率(%)','联合成功题数','连续误差有效题数',
        '返回点平均欧氏误差','返回值平均绝对误差','教师强制联合NLL','评测设备','生成评测耗时(秒)'])
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path,help='Working folder containing predictions and metadata')
    main(p.parse_args().results)
