"""Resume whole image groups with the same full-forward 4B verifier and framed inputs.

Keep CPU and CUDA outputs separate. Each group is committed atomically. Only
the projection for the final token is needed for the three answer likelihoods.
"""
import argparse
import json
import os
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import subprocess
import sys
import time
from table2_infer import EXP, SCORER, VLM, STILL, MODEL, sha


def write(path, data):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(data)
    os.replace(tmp, path)


def chunks():
    for i in range(4):
        groups = defaultdict(list)
        for row in map(json.loads, (EXP/f'queries/global_{i}.jsonl').read_text().splitlines()):
            groups[row['item']].append(row)
        for j, group in enumerate(groups.values()):
            yield f'{i}_{j:04d}', group


def worker(device, tasks):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    sys.path[:0] = [str(STILL), str(SCORER.parent)]
    import still_common as sc
    from score_verifier import WORDS
    sc.load_image = lru_cache(maxsize=96)(sc.load_image)
    start = time.monotonic()
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
    ids = [sorted({proc.tokenizer(x,add_special_tokens=False)['input_ids'][0]
                   for x in (w,w.capitalize())}) for w in WORDS]
    done = 0
    for path, group in tasks:
        if path.exists():
            continue
        results = []
        for j in range(0,len(group),8):
            batch = group[j:j+8]
            text = [proc.apply_chat_template([{'role':'user', 'content':sc.content(it)}],
                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in batch]
            inputs = sc.encode(proc, text, [im for it in batch for im in sc.images(it)], 'V',padding=True).to(device)
            with torch.no_grad():
                logits = model(**inputs,logits_to_keep=1).logits[:, -1].float()
                probs = torch.softmax(logits,-1)
                raw = torch.stack([probs[:,idx].sum(-1) for idx in ids],-1)
                mass = raw.sum(-1,keepdim=True)
                norm = raw/mass.clamp(min=1e-9)
            for row, p, m in zip(batch,norm.cpu().tolist(),mass.squeeze(-1).cpu().tolist(),strict=True):
                record = {k:row[k] for k in ['id','item','group','gold','obj','kind','query']}
                record.update(p=[round(x,5) for x in p],raw_mass=round(m,5))
                results.append(json.dumps(record)+'\n')
        write(path,''.join(results))
        done += len(group)
        print(path.stem,done,round(time.monotonic()-start,2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--gpus',default='0')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--part',type=int)
    parser.add_argument('--assemble',action='store_true')
    args = parser.parse_args()
    folder = EXP/f'resume_{args.device}'
    folder.mkdir(exist_ok=True)
    frozen = json.loads((EXP/'inputs.json').read_text())
    for f in [SCORER, STILL/'still_common.py', MODEL/'config.json',MODEL/'_download_manifest_verified.json',
              *(EXP/'queries').glob('global_*.jsonl')]:
        assert sha(f)==frozen[f.name]
    gpu_list = args.gpus.split(',')
    n = len(gpu_list) if args.device=='cuda' else args.workers
    tasks = [(folder/(k+'.jsonl'),group) for k,group in chunks()]
    if args.part is not None:
        worker(args.device,tasks[args.part::n])
        return
    state = folder/'manifest.json'
    settings = dict(device=args.device,runner=sha(Path(__file__)),input_manifest=sha(EXP/'inputs.json'),
                    batch_size=8,logits_to_keep=1)
    if state.exists():
        assert settings==json.loads(state.read_text())
    else:
        write(state,json.dumps(settings,indent=2)+'\n')
    if not args.assemble:
        jobs = []
        for i in range(n):
            if all(p.exists() for p,_ in tasks[i::n]):
                continue
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu_list[i] if args.device=='cuda' else '',
                       STILL_SCENE_PIX='262144',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                       PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1')
            cmd = [str(VLM),str(Path(__file__).resolve()),*sys.argv[1:],'--part',str(i)]
            if args.device=='cpu':
                assert 64%n==0
                threads=64//n
                cmd=['taskset','-c',f'{i*threads}-{(i+1)*threads-1}',*cmd]
            else:
                threads=2
                env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
            env.update(OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads))
            with (folder/f'worker_{i}.log').open('a') as log:
                jobs.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env))
        codes = [job.wait() for job in jobs]
        assert not any(codes),codes
    scores = defaultdict(list)
    for path, group in tasks:
        rows = list(map(json.loads,path.read_text().splitlines()))
        assert [x['id'] for x in rows]==[x['id'] for x in group]
        scores[path.stem[0]].extend(rows)
    assert sum(map(len,scores.values()))==6626
    for k,rows in scores.items():
        write(folder/f'global_{k}.jsonl',''.join(json.dumps(row)+'\n' for row in rows))
    print('All 6626 complete.',flush=True)


if __name__=='__main__':
    main()
