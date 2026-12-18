from pathlib import Path
import os,sys,hashlib,json,pickle
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
OFF=BASE/'scenediff_official'
R=BASE/'scenediff_r5d_test_frozen_4b/scripts'
T=BASE/'scenediff_t1_test_frozen/scripts'
VL=BASE/'scenediff_b0_vlm_4b/scripts'
ST=OFF/'repos/STILL/scripts'
M=Path('/data3/pengrui/models/Qwen/Qwen3.5-4B')
O=ROOT/'outputs'
C=Path('/data3/pengrui/scenediff_rc3d_transfer_4b_cache')
F=C/'frames'
B=OFF/'outputs/rc3d_official_projected/masks'
sys.path[:0]=[str(p) for p in [R,T,VL,ST]]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.part')
 t.write_bytes(s.encode() if isinstance(s,str) else s)
 t.replace(p)
def save(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_bytes())
def dump(p,x):write(p,pickle.dumps(x,protocol=5))
def pkl(p):return pickle.loads(p.read_bytes())
def jl(p):return [json.loads(l) for l in p.read_text().splitlines() if l]
def savel(p,x):write(p,''.join(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n' for v in x))
def scenes():return read(O/'scenes.json')
def guard():assert not (O/'freeze.json').exists(),'Frozen, use a fresh copy'
def preds(d,s):return d/s/'object_masks.pkl'
def scores(tag):
 queries=jl(O/(tag+'.jsonl'))
 out={}
 for i in range(4):
  shard=jl(O/f'{tag}.{i}.scores.jsonl')
  assert [q['id'] for q in queries[i::4]]==[r['id'] for r in shard]
  for r in shard:
   assert r['id'] not in out and len(r['p'])==3 and all(0<=x<=1 for x in r['p']) and abs(sum(r['p'])-1)<1e-4
   out[r['id']]=r
 assert len(out)==len(queries)
 return out
def anchors():
 d={}
 for i in range(4):
  a=read(O/f'anchor.{i}.json')
  assert not d.keys()&a.keys()
  d.update(a)
 assert set(d)=={q['id'] for q in jl(O/'queries.jsonl')}
 return d

