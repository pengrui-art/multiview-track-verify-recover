"""Warm SceneDiff run from original videos to serialized initial tracks."""
from common7 import *
import tempfile
import yaml
import torch
import cv2
sys.path.insert(0,str(SD/'scripts'))
import extract_scenediff_frames as extract
import run_scenediff_official as official

def run(model,split,sc):
    import shutil
    # A unique, empty directory prevents reuse of decoded frames, SAM or cost maps.
    with tempfile.TemporaryDirectory(dir=W,prefix='raw_') as folder:
        base=Path(folder)
        fdir=base/'video'
        bdir=base/'predictions'
        extract.OUT_ROOT=fdir
        official.FRAMES_ROOT=fdir
        model.config['output']['output_dir']=str(bdir)
        official.set_random_seed(42)
        with timing() as t:
            _,n1,n2,sec,status=extract.extract_one_scene(sc)
            f1,f2=official.load_verified_cached_frames(sc)
            model.process_scene(f1+f2,n1,n2,bdir)
        assert status=='extracted' and n1==len(f1) and n2==len(f2)
        src=fdir/sc
        assert (src/'sam_masks.pkl').exists()
        obj=masks(bdir,sc)
        old=masks(SD/'outputs/scenediff_pred',sc)
        ff=SD/'cache/scenediff_frames'/sc
        frames_same=all(sha(f)==sha(ff/f.parent.name/f.name) for f in f1+f2)
        assert frames_same
        sam_same=sha(src/'sam_masks.pkl')==sha(ff/'sam_masks.pkl')
        name=sc if split!='warm' else 'warm_'+os.environ['COST_LANE']
        for source,dest in [(src,FRAMES/name),(bdir/sc,PREDS/name)]:
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                # Keep partial data from an interrupted attempt outside the measured path.
                dest.rename(W/f'partial_{time.time_ns()}_{sc}')
            source.rename(dest)
        record('raw',split,sc,t,decode_s=sec,n1=n1,n2=n2,tracks=len(obj)-2,prior_tracks=len(old)-2,
               sam_bytes_identical=sam_same,exact=(obj==old),frames_identical=frames_same,
               b0_sha256=sha(PREDS/name/'object_masks.pkl'),sam_sha256=sha(FRAMES/name/'sam_masks.pkl'))

def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    official.set_random_seed(42)
    official.install_verified_fast_mask_nms()
    official.install_cpu_voxel_feature_buffer()
    official.install_4k_safe_sam_batching()
    config=yaml.safe_load((SD/'configs/scenediff_official.yml').read_text())
    assert not config['cache']['use_cache'] and not any(config['visualization'].values())
    official.verify_and_configure_dinov3(config)
    from modules.scenediff import SceneDiff
    model=SceneDiff(config,device=torch.device('cuda'))
    for sp,sc in targets():
        if sp!='warm' and stat_path('raw',sc).is_file():
            assert sha(PREDS/sc/'object_masks.pkl')==read_stat('raw',sc)['b0_sha256']
            continue
        run(model,sp,sc)
    model.cleanup()
if __name__=='__main__':
    main()
