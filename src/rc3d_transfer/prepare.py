from common_rc import *
from collections import defaultdict,Counter
from PIL import Image
from pycocotools import mask as mu
import numpy as np
guard()
import build_t1_queries_and_crops as t
t.FRAMES_DIR=F;t.PRED_DIR=B
images=defaultdict(list)
for p in sorted((OFF/'data/rc3d').glob('part*/*.jpg')):
 images[p.parent.name+'__'+p.stem.rsplit('_',1)[0]].append(p)
assert len(images)==100 and all(len(g)==3 for g in images.values())
audit,stats={},Counter()
for sc,group in images.items():
 for p in group:
  with Image.open(p) as im:im.load()
  audit[str(p)]=sha(p)
 m=preds(B,sc)
 sm=OFF/'cache/rc3d_sam'/sc/'sam_masks.pkl'
 for p in [sm,m]:audit[str(p)]=sha(p)
 om,sam=pkl(m),pkl(sm)
 assert len(sam)==2 and all(a.shape==(om['H'],om['W']) for a in sam)
 for k,d in om.items():
  if k in ('H','W'): continue
  stats['tracks']+=1
  for vk,fs in d.items():
   assert list(fs)==[0]
   mask=mu.decode(fs[0]['mask']).astype(bool)
   assert mask.any() and mask.shape==sam[0].shape
   stats['masks']+=1
   assert np.isfinite(fs[0]['cost'])
 for src,dst in [(group[0],'video1_frames/00000.jpg'),(group[2],'video2_frames/00000.jpg'),(sm,'sam_masks.pkl')]:
  x=F/sc/dst
  x.parent.mkdir(parents=True,exist_ok=True)
  if not x.exists():x.symlink_to(src)
  assert x.resolve()==src
model_files=[M/f for f in set(read(M/'model.safetensors.index.json')['weight_map'].values())]
assert all(p.is_file() for p in model_files)
deps=[*R.glob('stage[A-D]*.py'),VL/'score_verifier.py',VL/'run_pi3_anchor.py',T/'build_t1_queries_and_crops.py',ST/'pi3_anchor.py',ST/'rc3d_ap.py',ST/'rc3d_project.py',ST/'still_common.py',ST/'build_crops.py',ROOT/'PLAN.md',*model_files,*[p for p in (OFF/'checkpoints').rglob('*.safetensors') if 'Pi3' in str(p) or 'dinov3-' in str(p)]]
save(O/'scenes.json',list(images))
save(O/'input_sha256.json',audit)
summary=t.build_test_queries("rc3d",list(images),O/'queries.jsonl')
assert summary['queries']==stats['masks']
for q in jl(O/'queries.jsonl'):
 assert len(q['images'])==2 and q['n1']==q['n2']==1 and q['gold']=='unknown' and q['kind'] is None
print(summary,stats,flush=True)
save(O/'precheck.json',dict(summary=summary,rgb_jpg=300,counts=stats,code_models={str(p):sha(p) for p in deps}))

