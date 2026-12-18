from common_rc import *
guard()
import stageB_build_r1_r3_r4_proposals as b
b.FRAMES_ROOT=F;b.B0_PRED_ROOT=B
from collections import Counter
stats=Counter()
allq={'r1':[],'r4':[]}
for sc in scenes():
 z=b.process_scene_proposals((sc,'rc3d',12,str(C/'geo'),str(C/'prop_crops')))
 assert z['n1']==z['n2']==1
 for key in ['r1_tracks','r3_completions','r4_parent_proposals']: stats[key]+=len(z[key])
 for tag,field in [('r1','r1_r2_queries'),('r4','r4_queries')]:
  allq[tag].extend(z[field])
 dump(C/'props'/f'{sc}.pkl',z)
for tag,qs in allq.items():
 stats[tag+'_queries']=len(qs)
 savel(O/(tag+'.jsonl'),qs)
save(O/'proposal_counts.json',stats)
print(stats)

