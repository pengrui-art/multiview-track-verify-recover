"""Reproduce nine AP50 measurements with Python 3.10+ and the source archive. No external packages."""
from pathlib import Path
import hashlib, sys, json, tarfile
out = Path(__file__).resolve().parents[2] / "experiments/table7_rc3d_transfer"
if len(sys.argv) != 2:
    raise SystemExit("Usage: python3 src/rc3d_transfer/replay_portable.py /path/to/rc3d.tar")
arc = Path(sys.argv[1])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
assert sha(arc)=='ca7e06025eaa900a2044db172bd649fc9955b6b7026afcfe9be8267c09de732b'
assert sha(out/'freeze.json')==(out/'freeze.sha256').read_text().split()[0]
audit=json.loads((out/'freeze.json').read_text())
preds={}
for a in audit['arms']:
    key=f'outputs/frozen/{a}.jsonl'
    pool = out / 'frozen' / (a + '.jsonl')
    assert sha(pool)==audit['sha256'][key]
    rows=[json.loads(x) for x in pool.read_text().splitlines()]
    preds[a]={r['id']:r['pred'] for r in rows}
    assert len(preds[a])==len(rows)==100
def hit(x,y):
    w=max(0,min(x[2],y[2])-max(x[0],y[0]))
    h=max(0,min(x[3],y[3])-max(x[1],y[1]))
    return 3*w*h>=sum((b[2]-b[0])*(b[3]-b[1]) for b in [x,y])
gt={}
with tarfile.open(arc,'r:') as tf:
    for p in range(1,5):
        z=json.load(tf.extractfile(f'part{p}/coco_annotations.json'))
        for i in range(0,len(z['images']),3):
            k=f'part{p}/'+Path(z['images'][i]['file_name']).stem.rsplit('_',1)[0]
            gt[k]=[]
            for t in [i,i+2]:
                im=z['images'][t]; ann=z['annotations'][t]
                assert ann['image_id']==im['id']
                x,y,w,h=ann['bbox']
                gt[k].append([round(1000*u/im[s]) for u,s in zip([x,y,x+w,y+h],['width','height']*2)])
ref=json.loads((out/'rc3d_summary.json').read_text())['results']
hit_sets = {}
for a,arm in preds.items():
    hit_sets[a] = set()
    assert arm.keys()==gt.keys()
    for key,views in [('Both',[1,2]),('Present',[1]),('Absent',[2])]:
        flat=[]
        for k in gt:
            for v in views:
                found=False
                for q in sorted((q for q in arm[k] if q['video']==v),key=lambda q:-q['conf']):
                    ok=not found and hit(q['bbox_2d'],gt[k][v-1])
                    if ok:
                        hit_sets[a].add((k, v))
                    found |= ok
                    flat.append((q['conf'],ok))
        flat.sort(key=lambda r:-r[0])
        tp=sum(h for c,h in flat); remain=tp; acc=best=0
        for j in range(len(flat),0,-1):
            if flat[j-1][1]:
                best=max(best,remain/j)
                acc+=best
                remain-=1
        ap=acc*100/(len(views)*len(gt))
        assert abs(ap-ref[a][key]['ap50_pct'])<1e-10 and tp==ref[a][key]['tp']
        print(f'{a:6s} {key:8s} AP50 {ap:.4f}   TP {tp:3d}   FP {len(flat)-tp:3d}')
assert hit_sets['B0'] == hit_sets['T1'] == hit_sets['Full']
