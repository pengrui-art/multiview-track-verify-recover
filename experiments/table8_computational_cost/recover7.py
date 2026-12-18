"""Fresh geometry, DINOv3 and unmatched region processing for recovery."""
from paths7 import *
sys.path.insert(0,str(R/'scripts'))
import stageA_extract_geo_dino_4gpu as a
import stageB_build_r1_r3_r4_proposals as b
import torch

def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    a.FRAMES_ROOT=b.FRAMES_ROOT=SPACE/'input'
    a.B0_PRED_ROOT=b.B0_PRED_ROOT=SPACE/'initial'
    sd,features=a.build_scenediff_engine()
    for sp,sc,out in jobs('recovery'):
        import tempfile
        base=Path(tempfile.mkdtemp(dir=out,prefix='links_'))
        cache=SPACE/'features'/f'{sc}.pkl'
        geo=SPACE/'geometry'/f'{sc}.pt'
        with timing() as t:
            a.extract_one_scene(sd,features,sc,cache,geo)
            prop=b.process_scene_proposals((sc,sp,12,str(cache.parent),str(base)))
            q1,q4=prop.pop('r1_r2_queries'),prop.pop('r4_queries')
            jsonlines(out/'links.jsonl',q1)
            jsonlines(out/'parts.jsonl',q4)
            dump(out/'proposals.json',prop)
        assert cache.is_file() and geo.is_file()
        record('recovery',sp,sc,t,n_links=len(q1),n_parts=len(q4))
if __name__=='__main__':
    main()
