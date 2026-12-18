"""Record the inference code, model and configuration identities without embedding the weights."""
from common7 import *
import platform
import importlib.metadata as md
import subprocess

def main():
    files=[SD/'scripts'/name for name in ('extract_scenediff_frames.py','run_scenediff_official.py')]
    files.extend([SD/'configs/scenediff_official.yml',B/'scenediff_b0_vlm_4b/scripts/run_pi3_anchor.py',
                  B/'scenediff_b0_vlm_4b/scripts/score_verifier.py',T/'scripts/build_t1_queries_and_crops.py',
                  P5/'scripts/precheck_and_freeze_r5d_p5_test.py',STILL/'still_common.py',
                  B.parents[1]/'data/raw/scenediff/scenediff_benchmark/splits/test_split.json'])
    files.extend(sorted((R/'scripts').glob('stage*.py')))
    files.extend(sorted((REPO/'modules').rglob('*.py')))
    files.extend([SD/'checkpoints/sam_vit_h_4b8939.pth'])
    for folder in (SD/'checkpoints/Pi3',SD/'checkpoints/dinov3-vith16plus-pretrain-lvd1689m',MODEL):
        files.extend(sorted(p for p in folder.iterdir() if p.suffix in ('.safetensors','.json','.txt','.jinja')))
    signatures={str(p.relative_to(B.parents[1]) if p.is_relative_to(B.parents[1]) else 'Qwen3.5-4B/'+p.name):sha(p) for p in files}
    original=json.loads((B/'scenediff_table2_dual_4b/inputs.json').read_text())
    for p in (MODEL/'config.json',MODEL/'_download_manifest_verified.json',STILL/'still_common.py',
              B/'scenediff_b0_vlm_4b/scripts/score_verifier.py'):
        assert sha(p)==original[p.name],p
    meta=dict(cpu='2 x AMD EPYC 9334',gpu='3 x GeForce RTX 5090, one GPU per scene',
              driver='595.99.02',cuda='12.8',python=platform.python_version(),
              packages={p:md.version(p) for p in ['torch','torchvision','transformers','numpy','pycocotools']},
              ffmpeg=subprocess.check_output(['/home/pengrui/miniconda3/envs/segformer/bin/ffmpeg','-version'],text=True).splitlines()[0],
              sha256=signatures)
    before=ROOT/'inputs7.json'
    if before.exists():
        assert json.loads(before.read_text())==meta, 'inputs changed'
    else:
        dump(before,meta)
    print('Verified',len(signatures),'software, configuration and weight files.')
if __name__=='__main__':
    main()
