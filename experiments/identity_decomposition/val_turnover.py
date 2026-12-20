"""Count lost and gained matched identities on consecutive validation outputs."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'identity_and_move_audit'))
from identity_audit import read_scene, VAL, em

def one(pair):
    split,sc=pair
    gt,stages=read_scene(sc,split,False)
    def matched(name):
        return {r['gt'] for r in stages[name] if r['gt'] is not None}
    result=Counter()
    for a,b in [('R3','R4'),('T1','R4'),('R4','R5_D')]:
        key=a+' to '+b+' '
        g=matched(b)-matched(a)
        l=matched(a)-matched(b)
        result[key+'G']=len(g)
        result[key+'L']=len(l)
        result[key+'lost moves']=sum(gt[r] for r in l)
        result[key+'net tracks']=len(stages[b])-len(stages[a])
    return result

if __name__=='__main__':
    em.cv2.setNumThreads(1)
    em.torch.set_num_threads(1)
    result={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for split,scenes in VAL.items():
            c=Counter()
            for s in pool.map(one,[(split,sc) for sc in scenes]):
                c.update(s)
            result[split]=c
            print(split,c)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
