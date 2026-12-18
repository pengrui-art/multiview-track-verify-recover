from common_rc import *
guard()
from collections import Counter
stats=Counter()
allq=[]
for sc in scenes():
 x=pkl(C/'contrast'/f'{sc}.pkl')
 assert x['used_pi3_cache']
 for key in ['queries_obj','queries_bg']:stats[key]+=len(x[key])
 for q in x['queries_obj']+x['queries_bg']:
  q.setdefault('gold','unknown')
  q.setdefault('obj',int(q['oid']))
  q.setdefault('kind',q['role'])
  q.setdefault('query',dict(video=int(q['video']),frame=int(q['frame']),opp_frame=int(q['opp_frame'])))
  assert all(Path(p).is_file() for p in q['images'])
  allq.append(q)
assert len(allq)==len(set(q['id'] for q in allq))
savel(O/'d.jsonl',allq)
save(O/'contrast_queries.json',stats)
print(stats)

