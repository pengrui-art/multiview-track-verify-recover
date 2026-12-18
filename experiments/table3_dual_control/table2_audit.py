"""Recompute Table 2 metrics and paired differences from the released tracks.

Only NumPy and the bundled data files are needed. A repeated scene
in a bootstrap sample is an independent copy of its annotated objects.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def export_observations(path,report):
    """Export the frozen branch inputs without copying any images or masks."""
    from table2_infer import BASE, EXP, T1, sha
    run = EXP/('test_'+report['source'])
    state = run/'frozen.json'
    assert sha(state)==report['frozen_sha256']
    assert sha(EXP/'inputs.json')==report['input_sha256']
    frozen = json.loads(state.read_text())
    assert frozen['score_source']==report['source']
    for name,digest in frozen['score_hashes'].items():
        assert sha(EXP/report['source']/name)==digest
    original = json.loads((EXP/'inputs.json').read_text())
    scene = {}
    for i in range(4):
        for rec in map(json.loads,(EXP/report['source']/f'global_{i}.jsonl').read_text().splitlines()):
            assert rec['id'] not in scene
            scene[rec['id']]=rec
    output=[]
    lengths={}
    for sp in ('varied','kitchen'):
        local=T1/f'qwen_scores/zs_test_{sp}_crop.jsonl'
        items=T1/f'queries/items_test_{sp}.jsonl'
        for file in (local,items):
            assert sha(file)==original[file.name]
        crop={r['id']:r['p'][1] for r in map(json.loads,local.read_text().splitlines())}
        for row in map(json.loads,items.read_text().splitlines()):
            key=row['id']
            q=row['query']
            g=scene.pop(key)
            assert g['query']==q and g['group']==row['group'] and g['obj']==row['obj']
            s,v=row['group'],q['video']
            if (s,v) not in lengths:
                frames=BASE/f'scenediff_official/cache/scenediff_frames/{s}/video{v}_frames'
                lengths[s,v]=len(list(frames.glob('*.jpg')))
            output.append((sp,s,row['obj'],v,q['orig_frame'],lengths[s,v],q['score'],
                           g['p'][1],crop.pop(key,None)))
        assert not crop
    assert not scene
    with path.open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['split','scene','track','video','frame','sampled_frames','base','global_p','local_p'])
        writer.writerows(output)


def verify_scores(observations,tracks,ref):
    """Fold frame probabilities into track scores independently of the evaluator."""
    grouped=defaultdict(list)
    frames=defaultdict(set)
    lengths={}
    counts=defaultdict(int)
    for row in observations:
        sp,sc,t,v=(row[k] for k in ('split','scene','track','video'))
        key=(sp,sc,t)
        f,n=int(row['frame']),int(row['sampled_frames'])
        assert v in ('1','2') and 0<=f<n
        assert lengths.setdefault((sp,sc,v),n)==n
        assert f not in frames[key,v]
        frames[key,v].add(f)
        c,g=float(row['base']),float(row['global_p'])
        q=float(row['local_p']) if row['local_p'] else None
        assert math.isfinite(c) and 0<=g<=1 and (q is None or 0<=q<=1)
        counts[sp,'observations']+=1
        counts[sp,'valid_crops' if q is not None else 'fallback']+=1
        grouped[key].append((v,c,g,q))
    for sp,summary in ref.items():
        for field in ('observations','valid_crops','fallback'):
            assert counts[sp,field]==summary['inputs'][field]
    for row in tracks:
        if not row['track']:
            continue
        key=tuple(row[k] for k in ('split','scene','track'))
        scores=defaultdict(list)
        for v,c,g,q in grouped.pop(key):
            r=round(len(frames[key,v])/lengths[key[:2]+(v,)],6)
            dual=round(g if q is None else math.sqrt(g*q),5)*max(c,1e-6)
            scores['B0'].append(c)
            scores['T1'].append(r*(c if q is None else max(c,1e-6)*q))
            scores['dual'].append(dual)
            scores['dual_support'].append(dual*r)
        for method,values in scores.items():
            assert abs(math.fsum(values)/len(values)-float(row[method]))<1e-10,(key,method)
    assert not grouped
    print('All four track scores agree with their observation-level inputs.')


def pooled(scored,n_gt):
    order = np.argsort(-scored[:,0],kind='stable')
    tp = scored[order,1].astype(bool)
    precision = np.cumsum(tp)/np.arange(1,len(tp)+1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(100*sum(envelope[tp])/n_gt),int(sum(tp[:100]))


def verify(sp,expected,records,seed,n_boot):
    scenes = defaultdict(list)
    total = {}
    for row in records:
        if row['split']!=sp:
            continue
        name = row['scene']
        assert total.setdefault(name,int(row['n_gt']))==int(row['n_gt'])
        scenes[name].append(row)
    assert len(scenes)==expected['n_scenes']
    ng = np.array(list(total.values()))
    assert sum(ng)==expected['n_gt'] and sum(ng==0)==expected['empty_gt']
    for rows in scenes.values():
        assert len({r['track'] for r in rows})==len(rows)
    draws = np.random.default_rng(seed).integers(len(scenes),size=(n_boot,len(scenes)))
    boots = {}
    baseline = None
    for method in ('B0','T1','dual','dual_support'):
        covered = set()
        parts = []
        for scene,rows in scenes.items():
            candidates = [(float(r[method]),r['matched_gt']) for r in rows if r['track']]
            best = {}
            for i,(score,gt) in enumerate(candidates):
                if gt and (gt not in best or score>candidates[best[gt]][0]):
                    best[gt]=i
            winners = set(best.values())
            covered.update((scene,g) for g in best)
            parts.append(np.asarray([(s,i in winners) for i,(s,_) in enumerate(candidates)],float).reshape(-1,2))
        if baseline is None:
            baseline=covered
        mat = np.concatenate(parts)
        ap,top = pooled(mat,ng.sum())
        ref = expected['metrics'][method]
        assert abs(ref['ap_pct']-ap)<1e-9 and ref['p100_pct']==top
        assert len(covered)==ref['hits'] and len(mat)==ref['tracks']
        assert abs(ref['recall_pct']-100*len(covered)/ng.sum())<1e-9
        assert len(covered-baseline)==ref['gained']==0 and len(baseline-covered)==ref['lost']==0
        if method!='B0':
            boots[method] = np.array([pooled(np.concatenate([parts[j] for j in ix]),ng[ix].sum())[0]
                                      for ix in draws])
    for key,ci in expected['contrasts'].items():
        lhs,rhs = key.split('-')
        difference = expected['metrics'][lhs]['ap_pct']-expected['metrics'][rhs]['ap_pct']
        assert abs(difference-ci['diff_pp'])<1e-9
        np.testing.assert_allclose(np.percentile(boots[lhs]-boots[rhs],[2.5,97.5]),
                                   ci['ci95_pp'],rtol=0,atol=1e-9)
    print(sp,'all rankings, matched identities and confidence intervals verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path',type=Path,default=HERE)
    parser.add_argument('--export-observations',action='store_true',
                        help='Recreate the observation CSV from the project caches first')
    args = parser.parse_args()
    report = json.loads((args.path/'table2_results.json').read_text())
    with (args.path/'table2_tracks.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len([row for row in rows if row['track']])==2190
    assert {row['split'] for row in rows}==set(report['splits'])=={'varied','kitchen'}
    obs=args.path/'table2_observations.csv'
    if args.export_observations:
        export_observations(obs,report)
    with obs.open() as f:
        verify_scores(csv.DictReader(f),rows,report['splits'])
    for sp,ref in report['splits'].items():
        verify(sp,ref,rows,report['seed'],report['paired_scene_draws'])


if __name__=='__main__':
    main()
