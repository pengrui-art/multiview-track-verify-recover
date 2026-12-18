"""DINOv3 contrast, background queries and projected reference regions."""
from paths7 import *
import tempfile
import torch
sys.path.insert(0,str(R/'scripts'))
import stageD1_extract_r5d_contrast_4gpu as d

def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    d.FRAMES_ROOT=SPACE/'input'
    sd,feat=d.build_scenediff_engine('cuda',load_pi3=False)
    for sp,sc,out in jobs('contrast'):
        assert (SPACE/'geometry'/f'{sc}.pt').is_file()
        crops=Path(tempfile.mkdtemp(dir=out,prefix='bg_'))
        with timing() as t:
            d.extract_scene_contrast(sd,feat,sp,sc,SPACE/'r4',SPACE/'geometry',out/'contrast.pkl',crops)
            score=pick(out/'contrast.pkl')
            queries=score['queries_obj']+score['queries_bg']
            for q in queries:
                q.setdefault('gold','unknown')
                q.setdefault('obj',int(q['oid']))
                q.setdefault('kind',q['role'])
                q.setdefault('query',dict(video=int(q['video']),frame=int(q['frame']),opp_frame=int(q['opp_frame'])))
            jsonlines(out/'background.jsonl',queries)
        assert score['used_pi3_cache']
        record('contrast',sp,sc,t,n_obj=len(score['queries_obj']),n_bg=len(score['queries_bg']))
if __name__=='__main__':
    main()
