"""Reproduce Table 2 on fixed proposals. Freeze both controls before scoring."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np

from table2_infer import HERE, BASE, SCORER, STILL, MODEL, T1, SPLITS, EXP, sha
from validation_replay import (SD, DATA, REL, ARGS, VIDEOS, SEED, N_BOOT,
                               em, masks, ranking, metric)

sys.path[:0] = [str(SD/'scripts'), str(SCORER.parent)]
import fuse_and_eval_official as fusion
from eval_scenediff_official import run_official_eval

B0 = SD/'outputs/scenediff_pred'
VAL = BASE/'scenediff_b0_vlm_4b/outputs'
MAIN = BASE/'scenediff_r5d_test_frozen_4b/outputs'
CONTROLS = ('dual','dual_support')
METHODS = ('B0','T1',*CONTROLS)
PAIRS = (('dual_support','dual'),('T1','dual_support'),('T1','dual'))


def filehash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def input_check():
    files = [HERE/'table2_protocol.md', HERE/'table2_infer.py', SCORER, STILL/'still_common.py',
             MODEL/'config.json',MODEL/'_download_manifest_verified.json']
    for sp in SPLITS:
        files.extend([T1/f'queries/items_test_{sp}.jsonl', T1/f'qwen_scores/zs_test_{sp}_crop.jsonl'])
    files.extend((EXP/'queries').glob('global_*.jsonl'))
    assert {p.name:sha(p) for p in files}==json.loads((EXP/'inputs.json').read_text())
    for desc in json.loads(files[5].read_text())['files']:
        path = MODEL/desc['path']
        assert path.stat().st_size==desc['size'] and filehash(path)==desc['sha256'],path


def scenes(split, sp):
    names = json.loads((DATA/f'splits/{split}_split.json').read_text())[sp]
    if split=='test':
        assert names==json.loads((MAIN/f'stageA/test_{sp}_scenes.json').read_text())
    assert len(names)==len(set(names))
    return names


def read(*paths):
    rows = {}
    for p in paths:
        for row in map(json.loads,p.read_text().splitlines()):
            key = row['id']
            assert key not in rows,key
            if 'p' in row:
                probs = row['p']
                assert len(probs)==3 and all(0<=p<=1 for p in probs)
                assert abs(sum(probs)-1)<0.00003,(key,probs)
            rows[key]=row
    return rows


def t1root(split,sp):
    return T1/f'preds/T1_test_{sp}' if split=='test' else REL/f'preds/T1/{sp}'


def same_masks(baseline, other):
    assert list(baseline)==list(other)
    for key,track in baseline.items():
        if key in ('H','W'):
            assert other[key]==track
            continue
        assert list(track)==list(other[key])
        for video,observations in track.items():
            assert list(observations)==list(other[key][video])
            for frame,obs in observations.items():
                assert dict(other[key][video][frame],cost=obs['cost'])==obs


def check_split(split, sp, root=None, scores=None):
    names = scenes(split,sp)
    if split=='test':
        items = read(T1/f'queries/items_test_{sp}.jsonl')
        crop = T1/f'qwen_scores/zs_test_{sp}_crop.jsonl'
        if root:
            scores = {key:scores[key] for key in items}
            for key,row in scores.items():
                assert all(row[k]==items[key][k] for k in ('query','item','group','obj','kind','gold'))
            gfile = root/f'scores/{sp}.jsonl'
            gfile.parent.mkdir(parents=True,exist_ok=True)
            gfile.write_text(''.join(json.dumps(x)+'\n' for x in scores.values()))
            fused,_ = fusion.combine_two_views(gfile,crop,root/f'scores/tv_{sp}.jsonl')
            dualroot = root/f'preds/dual/{sp}'
            fusion.write_rescored_preds(fused,names,1.,dualroot,p_thr=None)
    else:
        folder = VAL/'scores/zeroshot'
        scores = items = read(folder/f'zs_val_{sp}_scene.jsonl')
        crop = folder/f'zs_val_{sp}_crop.jsonl'
        dualroot = VAL/f'preds/zeroshot_4b/{sp}_full_ap'
    crops = read(crop)
    assert crops.keys()<=items.keys()
    used = set()
    n_tracks = 0
    for scene in names:
        base = masks(B0,scene)
        reference = masks(t1root(split,sp),scene)
        same_masks(base,reference)
        n_tracks += len(base)-2
        frames = {v:len(list((SD/f'cache/scenediff_frames/{scene}/video{idx}_frames').glob('*.jpg')))
                  for idx,v in enumerate(VIDEOS,1)}
        if scores is not None:
            dual = masks(dualroot,scene)
            same_masks(base,dual)
        for oid,track in base.items():
            if oid in ('H','W'):
                continue
            for idx,video in enumerate(VIDEOS,1):
                seq = track.get(video,{})
                assert len(seq)<=frames[video] and frames[video]>0
                r = round(len(seq)/frames[video],6)
                for f,obs in seq.items():
                    k = f'{scene}|o{oid}|{idx}:{int(f)}'
                    assert k not in used
                    used.add(k)
                    c = float(obs['cost'])
                    assert abs(items[k]['query']['score']-c)<1e-7,k
                    pc = crops[k]['p'][1] if k in crops else None
                    local = max(c,1e-6)*pc if pc is not None else c
                    t = reference[oid][video][f]['cost']
                    assert abs(t-local*r)<1e-8,(k,t,local,r)
                    if scores is not None:
                        pg = scores[k]['p'][1]
                        q = round(math.sqrt(pc*pg) if pc is not None else pg,5)
                        d = dual[oid][video][f]
                        assert abs(d['cost']-max(c,1e-6)*q)<1e-12,k
                        d['cost'] *= r
        if root:
            out = root/f'preds/dual_support/{sp}/{scene}/object_masks.pkl'
            out.parent.mkdir(exist_ok=True,parents=True)
            out.write_bytes(pickle.dumps(dual))
            same_masks(base,masks(root/f'preds/dual_support/{sp}',scene))
    assert used==items.keys()
    if split=='test':
        assert (len(names),n_tracks,len(used),len(crops))=={
            'varied':(150,1242,3996,3748),'kitchen':(100,948,2630,2514)}[sp]
    counts = dict(scenes=len(names),tracks=n_tracks,observations=len(used),valid_crops=len(crops),
                  fallback=len(used)-len(crops))
    print(split,sp,counts,flush=True)
    return counts


def preflight():
    checks = {s:{sp:check_split(s,sp) for sp in SPLITS} for s in ('val','test')}
    input_check()
    print('Model files, queries and source hashes verified.',flush=True)
    (EXP/'preflight.json').write_text(json.dumps(checks,indent=2)+'\n')
    return checks


def roots(root,split,sp):
    return dict(B0=B0,T1=t1root(split,sp),dual=root/f'preds/dual/{sp}' if split=='test'
                else VAL/f'preds/zeroshot_4b/{sp}_full_ap',dual_support=root/f'preds/dual_support/{sp}')


def freeze(folder,root,checks):
    source = EXP/folder
    files = [source/f'global_{i}.jsonl' for i in range(4)]
    scores = read(*files)
    assert len(scores)==6626
    for i,f in enumerate(files):
        assert read(f).keys()==read(EXP/f'queries/global_{i}.jsonl').keys()
    manifest = {p.name:sha(p) for p in files}
    if folder!='scores':
        run = json.loads((source/'manifest.json').read_text())
        assert run['input_manifest']==sha(EXP/'inputs.json')
        assert run['runner']==sha(HERE/'table2_resume.py')
        manifest['manifest.json']=sha(source/'manifest.json')
    for sp in SPLITS:
        assert check_split('test',sp,root,scores)==checks['test'][sp]
    checksums = {str(p.relative_to(root)):sha(p)
                 for p in sorted((root/'preds').glob('*/*/*/object_masks.pkl'))}
    assert len(checksums)==500
    for sp in SPLITS:
        for arm,path in roots(root,'test',sp).items():
            if arm in CONTROLS:
                assert sorted(s.name for s in path.iterdir())==sorted(scenes('test',sp))
    record = dict(input_manifest=sha(EXP/'inputs.json'),score_source=folder,
                  score_hashes=manifest,predictions=checksums)
    path = root/'frozen.json'
    if path.exists():
        assert record==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(record,indent=2)+'\n')
    print('Frozen',len(checksums),'scene predictions',sha(path),flush=True)


def match_scene(job):
    root,split,sp,scene = job
    paths = roots(root,split,sp)
    base,gt = em.load_scene_data(B0/scene,DATA/'data'/scene)
    hw = em.get_target_hw_from_gt(gt,1024)
    if hw is None:
        scale = 1024/max(base['H'],base['W'])
        hw = tuple(max(1,round(base[k]*scale)) for k in ('H','W'))
    obs,labels,counts = em.extract_ground_truth(gt,*hw,30)
    truth = em.organize_gt_objects(obs,labels)
    assert len(truth)==sum(counts.values())
    pred = {m:masks(p,scene) for m,p in paths.items()}
    for data in pred.values():
        same_masks(base,data)
    rows = []
    for oid,track in base.items():
        if oid in ('H','W'):
            continue
        match = em.match_object_to_gt_overall_iou(track,truth,ARGS,*hw)[0]
        scores = {m:float(em.compute_object_confidence(data[oid])) for m,data in pred.items()}
        assert all(math.isfinite(x) for x in scores.values())
        rows.append(dict(split=sp,scene=scene,n_gt=len(truth),track=oid,
                         matched_gt=None if match is None else str(match),**scores))
    return len(truth),rows


def official(job):
    root,split,sp,arm = job
    r = run_official_eval(roots(root,split,sp)[arm],split,sp,
                          root/f'eval/{arm}_{sp}.txt',str(SD/'.venv/bin/python'))
    assert r['iou_threshold']==0.5 and r['duplicate_match_threshold']==1
    return {k:v for k,v in r.items() if k!='raw_file'}


def summary(records):
    n = len(records)
    gt = sum(g for g,_ in records)
    groups = {m:[] for m in METHODS}
    for no,(n_gt,rows) in enumerate(records):
        for m in METHODS:
            ranked = ranking([(r[m],r['matched_gt']) for r in rows])
            groups[m].append((n_gt,ranked['pairs'],{(no,g) for g in ranked['hits']}))
    baseline = set().union(*(g[2] for g in groups['B0']))
    result = {}
    for m,group in groups.items():
        ap,recall = metric(group,range(n))
        hits = set().union(*(g[2] for g in group))
        assert hits==baseline
        pairs = np.concatenate([g[1] for g in group],axis=0)
        sorted_pairs = pairs[np.argsort(-pairs[:,0],kind='stable')]
        assert sorted_pairs[:,1].sum()==len(hits)
        result[m] = dict(ap_pct=float(ap),p100_pct=int(sorted_pairs[:100,1].sum()),hits=len(hits),
                         recall_pct=float(recall),gained=len(hits-baseline),lost=len(baseline-hits),
                         tracks=len(pairs),tie_at_100=bool(sorted_pairs[99,0]==sorted_pairs[100,0]))
    draws = np.random.default_rng(SEED).integers(n,size=(N_BOOT,n))
    aps = {m:np.array([metric(groups[m],ix)[0] for ix in draws]) for m in METHODS[1:]}
    deltas = {}
    for a,b in PAIRS:
        interval = np.percentile(aps[a]-aps[b],[2.5,97.5]).tolist()
        deltas[f'{a}-{b}'] = dict(diff_pp=result[a]['ap_pct']-result[b]['ap_pct'],ci95_pp=interval)
    return dict(n_scenes=n,n_gt=gt,empty_gt=sum(count==0 for count,_ in records),metrics=result,
                contrasts=deltas)


def evaluate(root,split,checks):
    if split=='test':
        frozen = json.loads((root/'frozen.json').read_text())
        assert len(frozen['predictions'])==500
        for path,h in frozen['predictions'].items():
            assert sha(root/path)==h
    originals = json.loads((MAIN/'eval/r5d_test_frozen_4b_summary.json').read_text()) if split=='test' else {}
    references = {(x['group'],x['method']):x for x in csv.DictReader((HERE/'validation.csv').open())}
    stats = {}
    details = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        commands = {(sp,m):pool.submit(official,(root,split,sp,m)) for sp in SPLITS for m in CONTROLS}
        jobs = {sp:[pool.submit(match_scene,(root,split,sp,s)) for s in scenes(split,sp)] for sp in SPLITS}
        for sp in SPLITS:
            records = [f.result() for f in jobs[sp]]
            stats[sp] = item = summary(records)
            item['inputs'] = checks[split][sp]
            item['official'] = {}
            for m,res in item['metrics'].items():
                if m in CONTROLS:
                    ref = item['official'][m] = commands[sp,m].result()
                if split=='val':
                    prior = references[sp,m]
                    assert abs(float(prior['scene_ap_pct'])-res['ap_pct'])<1e-8,(sp,m,res)
                    assert int(prior['tp'])==res['hits']
                    if m not in CONTROLS:
                        continue
                elif m not in CONTROLS:
                    ref = originals['official'][f'test_{sp}'][m]
                    assert res['p100_pct']==originals['patk'][f'test_{sp}'][m]['P@100']['tp']
                assert res['hits']==ref['obj_tp'] and res['tracks']==ref['obj_tp']+ref['obj_fp'],(sp,m,ref)
                assert item['n_gt']==ref['obj_tp']+ref['obj_fn']
                assert abs(res['ap_pct']-100*ref['obj_sc_ap_without_class'])<0.0051,(sp,m,res,ref)
            assert item['official']['dual']['px_im_iou']==item['official']['dual_support']['px_im_iou']
            print(sp,{m:round(r['ap_pct'],3) for m,r in item['metrics'].items()},item['contrasts'],flush=True)
            for sc,(ng,tracks) in zip(scenes(split,sp),records,strict=True):
                details.extend(tracks or [dict(split=sp,scene=sc,n_gt=ng)])
    return stats,details


def save_csv(dest,rows):
    with dest.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','validate','freeze','evaluate','all'],default='all')
    parser.add_argument('--source',choices=['scores','resume_cuda','resume_cpu'],default='scores')
    parser.add_argument('--output',type=Path,default=HERE)
    args = parser.parse_args()
    checks = preflight()
    if args.stage=='check':
        return
    if args.stage=='validate':
        root = EXP/'validation_check'
        for sp in SPLITS:
            check_split('val',sp,root)
        metrics,_ = evaluate(root,'val',checks)
        (root/'results.json').write_text(json.dumps(metrics,indent=2)+'\n')
        return
    root = EXP/('test_'+args.source)
    if args.stage in ('freeze','all'):
        freeze(args.source,root,checks)
    if args.stage=='freeze':
        return
    stats,details = evaluate(root,'test',checks)
    report = dict(status='Post-main-evaluation controls on fixed test tracks.',source=args.source,
                  seed=SEED,paired_scene_draws=N_BOOT,input_sha256=sha(EXP/'inputs.json'),
                  frozen_sha256=sha(root/'frozen.json'),evaluator_sha256=sha(Path(em.__file__)),
                  splits=stats)
    rows = [dict(split=sp,n_scenes=stats[sp]['n_scenes'],n_gt=stats[sp]['n_gt'],method=m,**r)
            for sp in SPLITS for m,r in stats[sp]['metrics'].items()]
    args.output.mkdir(parents=True,exist_ok=True)
    save_csv(args.output/'table2_results.csv',rows)
    save_csv(args.output/'table2_tracks.csv',details)
    (args.output/'table2_results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
