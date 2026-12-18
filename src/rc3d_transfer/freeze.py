"""Freeze GT-free per-frame box predictions and independently check STILL projection."""
from common_rc import *
guard()
import subprocess,datetime
from collections import Counter
import stageD3_freeze_r5d_and_orig as D
import math
for path,h in {**read(O/'input_sha256.json'),**read(O/'precheck.json')['code_models']}.items():
 assert sha(path)==h,path
assert read(O/'download_verified.json')['identical_rgb']==300
arms=['B0','T1','Full']
counts={a:Counter() for a in arms}
paths={}
def register(path):
 paths[str(path.relative_to(ROOT))]=sha(path)
raws={a:[] for a in arms}
out={a:[] for a in arms}
queries={q['id']:q['query'] for q in jl(O/'queries.jsonl')}
anc=anchors()
vlm=scores('d')
t1_scores=scores('t1')
st_anchors={}
cover=Counter()
causes=Counter()
details={}
for sc in scenes():
 name=sc.replace('__','/',1)
 b0=pkl(preds(B,sc))
 t=pkl(preds(C/'t1',sc))
 d4=pkl(preds(C/'r4',sc))
 assert D.compare_preds_exact(t,d4,sc)==0
 feats=pkl(C/'features'/f'{sc}.pkl')
 s1=pkl(C/'contrast'/f'{sc}.pkl')
 ids=sorted(feats['tracks'])
 masks=D.predecode_masks(d4,ids)
 contrast,cov=D.compute_track_contrast(s1,vlm)
 cover.update(cov)
 kept,_,dropped,st=D.run_step_C_adaptive_px(feats,d4,masks,contrast,use_bg=False)
 causes.update(dropped.values())
 mult={i:float(contrast[i]['mult_bg']) for i in ids}
 full,orig=D.build_subset_pred_with_mult(d4,kept,mult)
 D.validate_pred_structure(full,sc)
 dump(preds(C/'full',sc),full)
 details[sc]={'n':len(ids),'kept':sorted(int(k) for k in kept),'fallback':bool(st['fallback_single_kept']),'mult':mult}
 for arm,m in zip(arms,[b0,t,full]):
  raw=[];extra=[]
  for k,d in m.items():
   if k in ('H','W'): continue
   src=orig[k] if arm=='Full' else k
   assert set(d)==set(b0[src]),(sc,k)
   counts[arm]['tracks']+=1
   for vk,frames in d.items():
    assert list(frames)==[0]
    v=int(vk[-1]);frame=frames[0]
    qid=f'{sc}|o{src}|{v}:0'
    q=queries[qid];a=anc[qid]
    assert q['video']==v and q['frame']==1 and q['bbox_2d'] and frame['mask']==b0[src][vk][0]['mask']
    score=float(frame['cost'])
    assert math.isfinite(score) and score>=0
    if arm=='Full':
     assert score==float(t[src][vk][0]['cost'])*mult[src]
    if arm=='T1':
     assert score==max(1e-6,float(b0[src][vk][0]['cost']))*(float(t1_scores[qid]['p'][1]) if qid in t1_scores else 1)
    p=dict(video=v,frame=1,bbox_2d=q['bbox_2d'],conf=score,source=qid)
    raw.append(p)
    ak=f"{name}|{v}:1|{','.join(map(str,p['bbox_2d']))}"
    assert st_anchors.setdefault(ak,a)==a,ak
    if a[0] is not None and a[2]>=.30:
     assert a[0]==1
     extra.append(dict(p,video=3-v,frame=a[0],bbox_2d=a[1],projected=True))
  counts[arm].update(raw=len(raw),projected=len(extra),boxes=len(raw+extra),empty=int(not raw))
  raws[arm].append(dict(id=name,pred=raw))
  row=dict(id=name,pred=raw+extra)
  out[arm].append(row)
  filepath=O/'frozen'/arm/(sc+'.json')
  save(filepath,row);register(filepath)
assert counts['B0']==counts['T1']
save(O/'project_check/data/p2/pi3_anchor_vsd_rc3d.json',st_anchors)
for arm in arms:
 rawp=O/'project_check'/f'{arm}_raw.jsonl'
 p=O/'frozen'/f'{arm}.jsonl'
 assert len(out[arm])==100
 savel(rawp,raws[arm]);savel(p,out[arm]);register(p)
 rep=O/'project_check'/f'{arm}_STILL.jsonl'
 subprocess.run([sys.executable,'-B',str(ST/'rc3d_project.py'),str(rawp),str(rep)],check=True,
                env={**os.environ,'STILL_ROOT':str(O/'project_check')})
 assert jl(rep)==out[arm]
save(O/'decisions.json',details)
for f in [O/'decisions.json',O/'input_sha256.json',O/'precheck.json',O/'download_verified.json',O/'r4_counts.json',O/'proposal_counts.json',O/'contrast_queries.json',O/'queries.jsonl',*sorted(O.glob('anchor.*.json')),*sorted(O.glob('*.scores.jsonl')),ROOT/'PLAN.md',*sorted((ROOT/'scripts').glob('*.py')) ,ROOT/'scripts/run.sh']:
 register(f)
audit=dict(arms=arms,pairs=100,counts=counts,coverage=cover,rejections=causes,full_fallback=sum(d['fallback'] for d in details.values()),still_project_agreement=True,T1_equals_R4=True,gt_used_for_prediction=False,sha256=paths,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
save(O/'freeze.json',audit)
write(O/'freeze.sha256',sha(O/'freeze.json')+'  outputs/freeze.json\n')
print(counts,cover,causes,sha(O/'freeze.json'))

