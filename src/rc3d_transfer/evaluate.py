"""Read labels only after checksum verification. Joint resampling unit = one image pair."""
from common_rc import *
import csv,io,tarfile,datetime
from collections import Counter
import numpy as np
assert sha(O/'freeze.json')==(O/'freeze.sha256').read_text().split()[0]
meta=read(O/'freeze.json')
for path,h in meta['sha256'].items():assert sha(ROOT/path)==h,path
for path,h in read(O/'precheck.json')['code_models'].items():
 if path.startswith(str(ST)):assert sha(path)==h
from rc3d_ap import ap50, iou
sys.path.append(str(OFF/'scripts'))
from rc3d_prepare_and_eval import compute_rc3d_ap50
tar=ROOT/'data/rc3d.tar'
assert sha(tar)==read(O/'download_verified.json')['archive_sha256']
def norm(im,an):
 assert im['id']==an['image_id']
 x,y,w,h=an['bbox'];W,H=im['width'],im['height']
 return [round(1000*x/W),round(1000*y/H),round(1000*(x+w)/W),round(1000*(y+h)/H)]
gts={}
hashes={}
with tarfile.open(tar,'r:') as tf:
 for part in ['part1','part2','part3','part4']:
  key=part+'/coco_annotations.json'
  buf=tf.extractfile(key).read()
  hashes[key]=hashlib.sha256(buf).hexdigest()
  assert hashes[key]==sha(OFF/'data/rc3d'/key)
  data=json.loads(buf)
  ims=data['images'];anns=data['annotations']
  assert len(ims)==len(anns) and len(ims)%3==0
  for n in range(0,len(ims),3):
   rid=part+'/'+Path(ims[n]['file_name']).stem.rsplit('_',1)[0]
   assert rid not in gts
   sc=rid.replace('/','__')
   for v,idx in [(1,n),(2,n+2)]:
    assert (F/sc/f'video{v}_frames/00000.jpg').resolve()==OFF/'data/rc3d'/part/ims[idx]['file_name']
   gts[rid]=[dict(boxes={'1:1':norm(ims[n],anns[n]),'2:1':norm(ims[n+2],anns[n+2])})]
items=jl(OFF/'data/rc3d/items_rc3d.jsonl')
assert list(gts)==[i['id'] for i in items] and len(gts)==100
assert all(i['gt'][0]['boxes']==gts[i['id']][0]['boxes'] for i in items)
arms=meta['arms']
views={'Both':(1,2),'Present':(1,),'Absent':(2,)}
pairs={k:dict(id=k) for k in gts}
rows={}
for a in arms:
 rs=jl(O/'frozen'/f'{a}.jsonl')
 assert len(rs)==100 and set(gts)=={r['id'] for r in rs}
 by={r['id']:r for r in rs}
 rows[a]=[]
 for rid,gt in gts.items():
  r=by[rid]
  assert r==read(O/'frozen'/a/(rid.replace('/','__')+'.json')) and 'gt' not in r
  rows[a].append(dict(r,gt=gt))
  pairs[rid][a+'_raw']=sum('projected' not in p for p in r['pred'])
  pairs[rid][a+'_projected']=sum('projected' in p for p in r['pred'])
def labeled(row,vs,arm):
 flat=[]
 for v in vs:
  gt=row['gt'][0]['boxes'][f'{v}:1']
  arr=sorted((p for p in row['pred'] if p['video']==v),key=lambda p:-p['conf'])
  used=False
  for p in arr:
   hit=not used and iou(p['bbox_2d'],gt)>=.50
   flat.append((p['conf'],int(hit)))
   used|=hit
  field=arm+('_Present' if v==1 else '_Absent')
  pairs[row['id']][field+'_hit']=int(used)
  pairs[row['id']][field+'_top1']=int(bool(arr) and iou(arr[0]['bbox_2d'],gt)>=.50)
  pairs[row['id']][field+'_max_iou']=max([iou(p['bbox_2d'],gt) for p in arr]+[0.0])
 return np.asarray(flat,dtype=float).reshape(-1,2)
def fast(x,n):
 v=x[np.argsort(-x[:,0],kind='stable'),1]
 p=np.cumsum(v)/np.arange(1,len(v)+1)
 return (np.maximum.accumulate(p[::-1])[::-1]*v).sum()/n
rng=np.random.default_rng(2026)
draws=rng.integers(0,100,(2000,100))
summary={};boots={};errors=[];ties={}
for a in arms:
 summary[a]={}
 for key,vs in views.items():
  ref=ap50(rows[a],vs)
  alt,n,tp,fp=compute_rc3d_ap50(rows[a],vs)
  blocks=[labeled(r,vs,a) for r in rows[a]]
  x=np.concatenate(blocks)
  assert len(x)==tp+fp and int(x[:,1].sum())==tp and n==len(vs)*100
  errors.extend([abs(ref-fast(x,n)),abs(ref-alt)])
  for dr in draws[:3]:
   errors.append(abs(ap50([rows[a][i] for i in dr],vs)-fast(np.concatenate([blocks[i] for i in dr]),n)))
  assert max(errors)<1e-12
  summary[a][key]=dict(ap50_pct=100*ref,gt=n,tp=tp,fp=fp,fn=n-tp,boxes=len(x),recall_pct=100*tp/n)
  boots[a,key]=np.array([100*fast(np.concatenate([blocks[i] for i in dr]),n) for dr in draws])
  if key=='Both':
   # Tied boxes of opposite label share the same confidence. No perturbations applied.
   ties[a]=sum(1 for s in np.unique(x[:,0]) if len(np.unique(x[x[:,0]==s,1]))==2)
 print(a,summary[a],flush=True)
comp={}
for a,b in [('T1','B0'),('Full','T1'),('Full','B0')]:
 diffkey=a+'-'+b
 comp[diffkey]={}
 for k,vs in views.items():
  diff=boots[a,k]-boots[b,k]
  point=summary[a][k]['ap50_pct']-summary[b][k]['ap50_pct']
  lo,hi=np.quantile(diff,[.025,.975])
  gains=loss=0
  for p in pairs.values():
   for v in vs:
    suf=('_Present' if v==1 else '_Absent')+'_hit'
    step=p[a+suf]-p[b+suf];gains+=int(step>0);loss+=int(step<0)
  comp[diffkey][k]=dict(delta_pt=point,ci95_pt=[float(lo),float(hi)],ci_includes_zero=bool(lo<=0<=hi),new_hits=gains,lost_hits=loss)
 print(diffkey,comp[diffkey])
audit=dict(freeze_hash=sha(O/'freeze.json'),verified_frozen=len(meta['sha256']),n_pairs=len(gts),n_gt=200,
 parts=Counter(i.split('/')[0] for i in gts),annotations=hashes,agreement_with_local_items=True,still_code=str(ST/'rc3d_ap.py'),
 replay_max_abs_error=float(max(errors)),mixed_score_ties=ties,seed=2026,n_boot=2000,unit='paired image pair, pooled AP50 in %, 95% unadjusted percentile intervals in points',scoring_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
print(audit)
save(O/'rc3d_summary.json',dict(audit=audit,results=summary,paired=comp))
f=io.StringIO()
w=csv.DictWriter(f,fieldnames=list(next(iter(pairs.values()))));w.writeheader();w.writerows(pairs.values())
write(O/'rc3d_per_pair.csv',f.getvalue())
np.savez_compressed(O/'paired_bootstrap.npz',indices=draws,**{f'{a}_{v}':arr for (a,v),arr in boots.items()})

