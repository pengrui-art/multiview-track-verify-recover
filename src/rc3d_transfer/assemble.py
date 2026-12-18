from common_rc import *
guard()
import copy
from collections import Counter
import stageC2_assemble_r4_and_features as c
c.FRAMES_ROOT=F
scored=scores('t1')
r1=scores('r1');r4=scores('r4')
stats=Counter()
for sc in scenes():
 b0=pkl(preds(B,sc))
 t=copy.deepcopy(b0)
 for k,d in t.items():
  if k in ('H','W'):continue
  for vk,fr in d.items():
   assert list(fr)==[0]
   m=fr[0]
   name=f"{sc}|o{k}|{vk[-1]}:0"
   q=scored.get(name)
   pp=float(q['p'][1]) if q is not None else 1.0
   m['cost']=max(float(m['cost']),1e-6)*pp  # L/T = 1
   stats['t1_valid' if q else 't1_fallback']+=1
   assert m['mask']==b0[k][vk][0]['mask']
 dump(preds(C/'t1',sc),t)
 z=pkl(C/'props'/f'{sc}.pkl')
 sam=pkl(F/sc/'sam_masks.pkl')
 cache=pkl(C/'geo'/f'{sc}.pkl')
 om,counts=c.assemble_r4_one_scene(sc,t,sam,cache,z['r1_tracks'],z['r3_completions'],z['r4_parent_proposals'],r1,r4)
 feat=c.extract_r4_features_one_scene(sc,om,t,cache,sam)
 stats.update(counts)
 for k in ['mapped_masks','total_masks']:stats[k]+=feat[k]
 assert feat['mapped_masks']==feat['total_masks'],(sc,feat['mapped_masks'],feat['total_masks'])
 dump(preds(C/'r4',sc),om)
 dump(C/'features'/f'{sc}.pkl',feat)
assert len(scored)==stats['t1_valid']
save(O/'r4_counts.json',stats)
print(stats)

