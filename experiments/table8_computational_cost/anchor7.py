"""Initial box extraction, registration on subsampled frames and paired crop rendering."""
from paths7 import *
import torch
import inspect
sys.path[:0]=[str(B/'scenediff_b0_vlm_4b/scripts'),str(T/'scripts'),str(REPO/'submodules/Pi3'),str(REPO)]
import run_pi3_anchor as pa
import build_t1_queries_and_crops as qb
from pi3.models.pi3 import Pi3
from utils import load_images_as_tensor_from_list

def setup():
    # Keep the frozen implementation of the group loop, with a persistent Pi3
    # instance. Separate its original CLI setup from the measured per-scene work.
    source=inspect.getsource(pa.main)
    body=source[source.index('    by = defaultdict(list)'):source.index('    peak_gb = ')]
    ns=dict(vars(pa),torch=torch,load_images_as_tensor_from_list=load_images_as_tensor_from_list)
    exec(compile('def align(args,model,t0):\n'+body,str(pa.__file__),'exec'),ns)
    return ns['align']

def main():
    from types import SimpleNamespace
    torch.set_num_threads(4)
    torch.manual_seed(42)
    os.chdir(REPO)
    model=Pi3.from_pretrained(pa.PI3_CKPT).to('cuda').eval()
    align=setup()
    qb.FRAMES_DIR=SPACE/'input'
    qb.PRED_DIR=SPACE/'initial'
    for sp,sc,out in jobs('align'):
        # No old projected views or crops may enter a timing measurement.
        import tempfile
        base=Path(tempfile.mkdtemp(dir=out,prefix='crops_'))
        qb.CROP_DIR=base
        qb.PI3_ANC.clear()
        paths_args=SimpleNamespace(queries=str(out/'scene.jsonl'),out=str(base/'anchors.json'),shard='')
        with timing() as t:
            detail=qb.build_test_queries(sp,[sc],out/'scene.jsonl')
            align(paths_args,model,time.time())
            qb.PI3_ANC.update(json.loads((base/'anchors.json').read_text()))
            crops=[c for row in lines(out/'scene.jsonl') if (c:=qb.process_one_crop(row))]
            jsonlines(out/'local.jsonl',crops)
        assert detail['queries']==len(qb.PI3_ANC) and detail['total_masks']==detail['queries']
        assert detail['objects']==read_stat('raw',sc)['tracks']
        record('align',sp,sc,t,n_local=len(crops),n_global=detail['queries'],groups=detail['unique_items'])

if __name__=='__main__':
    main()
