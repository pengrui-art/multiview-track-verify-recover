"""Global test queries for Table 2. Keep the original scorer and all T1 files intact."""
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'benchmark/results/pr_ext'
EXP = BASE/'scenediff_table2_dual_4b'
T1 = BASE/'scenediff_t1_test_frozen/outputs'
SCORER = BASE/'scenediff_b0_vlm_4b/scripts/score_verifier.py'
STILL = BASE/'scenediff_official/repos/STILL/scripts'
VLM = Path('/data3/pengrui/venvs/scenediff_b0_vlm_4b/bin/python')
MODEL = Path('/data3/pengrui/models/Qwen/Qwen3.5-4B')
SPLITS = ('varied','kitchen')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker():
    # Repeated frames are decoded and resized only once in a short window.
    sys.path.insert(0, str(STILL))
    import still_common
    still_common.load_image = lru_cache(maxsize=96)(still_common.load_image)
    sys.argv = [str(SCORER), *sys.argv[2:]]
    runpy.run_path(str(SCORER),run_name='__main__')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=EXP)
    args = p.parse_args()
    out = args.root.resolve()
    for name in ['queries','logs','scores']:
        (out/name).mkdir(exist_ok=True,parents=True)
    inputs = [HERE/'table2_protocol.md',Path(__file__), SCORER, STILL/'still_common.py',
              MODEL/'config.json',MODEL/'_download_manifest_verified.json']
    rows = []
    for sp in SPLITS:
        path = T1/f'queries/items_test_{sp}.jsonl'
        inputs += [path,T1/f'qwen_scores/zs_test_{sp}_crop.jsonl']
        part = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(part)==dict(varied=3996,kitchen=2630)[sp]
        assert all(x['task']=='bin3' and x['gold']=='unknown' for x in part)
        assert all(Path(img).is_file() for img in {f for x in part for f in x['images']})
        rows.extend(part)
    assert len({x['id'] for x in rows})==len(rows)
    # Each image group stays intact, retaining the original within-group batch order.
    groups = sorted({r['item'] for r in rows})
    assignment = {name:k%4 for k,name in enumerate(groups)}
    procs = []
    manifest = {x.name:sha(x) for x in inputs}
    for i in range(4):
        f = out/f'queries/global_{i}.jsonl'
        dest = out/f'scores/global_{i}.jsonl'
        subset = [r for r in rows if assignment[r['item']]==i]
        payload = ''.join(json.dumps(r)+'\n' for r in subset)
        if f.exists():
            assert f.read_text()==payload
        else:
            f.write_text(payload)
        manifest[f.name]=sha(f)
        print(f'GPU {i}: {len(subset)} queries',flush=True)
    state = out/'inputs.json'
    if state.exists():
        assert json.loads(state.read_text())==manifest
    else:
        state.write_text(json.dumps(manifest,indent=2)+'\n')
    for i in range(4):
        f = out/f'queries/global_{i}.jsonl'
        dest = out/f'scores/global_{i}.jsonl'
        if dest.exists():
            continue
        cmd = [str(VLM),str(Path(__file__).resolve()),'worker','--model',str(MODEL),
               '--items',str(f),'--out',str(dest),'--full','--bs','8']
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
                   STILL_SCENE_PIX=str(256*1024),TOKENIZERS_PARALLELISM='false',
                   OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        with (out/f'logs/global_{i}.log').open('w') as log:
            procs.append((i,subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)))
    failed = [i for i,p in procs if p.wait()!=0]
    if failed:
        raise RuntimeError(f'Failed GPU shards: {failed}')
    for i in range(4):
        ids = [json.loads(x)['id'] for x in (out/f'scores/global_{i}.jsonl').read_text().splitlines()]
        assert len(ids)==len(set(ids)) and set(ids)=={r['id'] for r in rows if assignment[r['item']]==i}
    print('All 6626 IDs verified.',flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        worker()
    else:
        main()
