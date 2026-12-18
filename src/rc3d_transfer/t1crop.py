from common_rc import *
guard()
import build_t1_queries_and_crops as t
t.PI3_ANC.update(anchors())
t.CROP_DIR=C/'t1_crops'
t.CROP_DIR.mkdir(exist_ok=True,parents=True)
qs=jl(O/'queries.jsonl')
local=[r for q in qs if (r:=t.process_one_crop(q))]
assert len(set(q['id'] for q in local))==len(local)
savel(O/'t1.jsonl',local)
print('valid crops',len(local),'of',len(qs))

