"""Local offline timing harness. Nothing in a previous run is overwritten."""
import csv, os, sys, json, time, math, hashlib, pickle
from pathlib import Path
from collections import defaultdict, Counter
from contextlib import contextmanager

B=Path('/data2/ACL2026/benchmark/results/pr_ext')
ROOT=Path(os.environ.get('COST_ROOT',B/'scenediff_table7_cost_4b'))
SRC=Path(__file__).resolve().parent
SD=B/'scenediff_official'
REPO=SD/'repos/scene_diff'
STILL=SD/'repos/STILL/scripts'
T=B/'scenediff_t1_test_frozen'
R=B/'scenediff_r5d_test_frozen_4b'
P5=B/'scenediff_r5d_p5_test_frozen_4b'
W=ROOT/'work'
STATS=ROOT/'stats'
FRAMES=W/'frames'
PREDS=W/'b0'
SPLITS=('varied','kitchen')
VAL='bed_3_bed_4'
MODEL=Path('/data3/pengrui/models/Qwen/Qwen3.5-4B')
def dump(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,indent=2,default=str)+'\n')
    tmp.replace(p)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def pick(p):
    with p.open('rb') as f:
        return pickle.load(f)
def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def jsonlines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
def masks(base,sc):
    return pick(base/sc/'object_masks.pkl')
def scenarios():
    return json.loads((ROOT/'manifest.json').read_text())['scenes']
def targets():
    lane=int(os.environ['COST_LANE'])
    subset=[(x['split'],x['scene']) for x in scenarios() if x['lane']==lane]
    return [('warm',VAL)]+subset
def stat_path(stage,sc):
    return STATS/stage/(f'warm_{os.environ["COST_LANE"]}.json' if sc==VAL else f'{sc}.json')
def read_stat(stage,sc):
    return json.loads(stat_path(stage,sc).read_text())
def record(stage,split,sc,measurement,**kwargs):
    x=dict(scene=sc,split=split,lane=int(os.environ['COST_LANE']),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),stage=stage,
           time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**measurement,**kwargs)
    dump(stat_path(stage,sc),x)
    print('MEASURED',stage,sc,round(x['seconds'],3),round(x['peak']/2**30,3),flush=True)
@contextmanager
def timing(gpu=True):
    import gc
    res={}
    if gpu:
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        res['resident']=torch.cuda.memory_allocated()
    start=time.perf_counter_ns()
    yield res
    if gpu:
        torch.cuda.synchronize()
    res['seconds']=(time.perf_counter_ns()-start)/1e9
    res['peak']=torch.cuda.max_memory_allocated() if gpu else 0
    res['reserved']=torch.cuda.max_memory_reserved() if gpu else 0

if __name__=='__main__':
    test=json.loads((B.parents[1]/'data/raw/scenediff/scenediff_benchmark/splits/test_split.json').read_text())
    out=[]
    for sp,n in zip(SPLITS,(150,100)):
        assert len(test[sp])==n and test[sp]==json.loads((R/f'outputs/stageA/test_{sp}_scenes.json').read_text())
        for i,name in enumerate(test[sp]):
            assert name!=VAL
            out.append(dict(scene=name,split=sp,lane=i%3))
    assert len(set(x['scene'] for x in out))==250
    path=ROOT/'manifest.json'
    if path.exists():
        assert scenarios()==out
    else:
        dump(path,dict(scenes=out,warmup=VAL,vlm_bs=8,cpu_threads=4,seed=42))
