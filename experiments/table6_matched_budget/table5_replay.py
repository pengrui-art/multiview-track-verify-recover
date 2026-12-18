"""Reproduce Table 5 from the validation caches, with no inference or tuning.

The scoring pass reads no annotations. It writes the selected original track IDs
and scores into a temporary manifest, then a separate pass matches masks by ID.
See table5_protocol.md for the design. Run from the local SceneDiff environment.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
from validation_replay import (SD, BASE, DATA, OUT, REC, EXTRA, REF, VIDEOS, ARGS,
                               SEED, N_BOOT, em, masks, signature, ranking, metric)

# Only the code is imported from this directory. All predictions are validation.
sys.path.insert(0, str(BASE / 'scenediff_r5d_test_frozen_4b/scripts'))
import stageC2_assemble_r4_and_features as features
import stageD3_freeze_r5d_and_orig as select

CACHE = Path('/data3/pengrui')
ARMS = ('base', 'depth', 'site', 'local', 'depth_local', 'full')
GROUPS = ('dev10', 'sdv40', 'kitchen')


def pkl(path):
    with path.open('rb') as f:
        return pickle.load(f)


def inputs(group):
    extra = group == 'sdv40'
    root = EXTRA / 'upstream' if extra else REC
    cache = (CACHE / 'scenediff_pixel_p7_sdv40_frozen_4b_cache/stageA_scene_cache' if extra
             else CACHE / 'scenediff_innov2_recovery_r1_r4_cache/scene_cache')
    return dict(
        cache=cache, proposals=root / ('stageB_proposals' if extra else 'proposals'),
        scores=root / ('stageC1_scores' if extra else 'scores'),
        preds=root / 'outputs/preds' if extra else REC / 'preds',
        contrast=(root if extra else REF.parent / 'preds') / f'track_contrast_{group}.pkl',
        final=(EXTRA / 'preds/R5_D' if extra else REF / 'preds/D') / group)


def track_ids(obj):
    return [k for k in obj if k not in ('H', 'W')]


def equal_preds(a, b):
    # Verify track order, frame keys, encoded masks and per-frame scores.
    assert track_ids(a) == track_ids(b)
    assert (a['H'], a['W']) == (b['H'], b['W'])
    for oid in track_ids(a):
        assert signature(a[oid]) == signature(b[oid]), oid
        for view in VIDEOS:
            for f, record in a[oid].get(view, {}).items():
                assert record['cost'] == b[oid][view][f]['cost'], (oid, view, f)


def site_scores(region, q, support, edge):
    """Six products with a common base. Missing pairs keep the frozen score."""
    u = region['cf_vis_share']
    g, full = features.compute_cf_gate_and_r2_score(region, q, edge, support)
    if q is None:
        return dict.fromkeys(ARMS, full)
    # Free-space fraction is stored per source pixel, i.e. u times the
    # free-space proportion among visible pixels (rounded to four decimals).
    depth = g if u < .30 else .25*u + .75*region['cf_free_frac']
    base = region['c0_raw'] * (.5 + .5*edge) * support
    assert np.isclose(full, base*g*q, atol=1e-12, rtol=0)
    return dict(base=base, depth=base*depth, site=base*g, local=base*q,
                depth_local=base*depth*q, full=full)


def paired_inputs():
    """Audit every original linked observation and freeze dev10 normalizers."""
    data, masses = {}, Counter()
    for group in GROUPS:
        root = inputs(group)
        tracks = json.loads((root['proposals']/f'{group}_r1_tracks.json').read_text())
        queries = features.load_scores(root['proposals']/f'{group}_r1_r2_queries.jsonl')
        scores = features.load_scores(root['scores']/f'{group}_r1_r2_scores.jsonl')
        assert queries.keys() == scores.keys()
        contrasts = pkl(root['contrast'])
        assert contrasts.keys() == tracks.keys()
        for sc, links in tracks.items():
            cache = pkl(root['cache']/f'{sc}.pkl')
            t1 = masks(root['preds']/'R0'/group, sc)
            r2 = masks(root['preds']/'R2'/group, sc)
            ids = [i for i in track_ids(r2) if i not in t1]
            assert sc not in data and len(links) == len(ids)
            assert all(t1[k] == r2[k] for k in t1)
            obs, pair_ids = {}, []
            for oid, tr in zip(ids, links):
                v, members = tr['video'], tr['members']
                view = VIDEOS[v-1]
                r = round(len(members)/tr['n_video_frames'], 6)
                assert sorted(r2[oid][view]) == [f for f, _ in members]
                for f, rid in members:
                    reg = cache['regions'][v, f, rid]
                    key = f"{sc}|{tr['r1_track_id']}|{v}:{f}:r{rid}"
                    src, dst = reg['bbox_1000'], reg['anchor_bbox_1000']
                    valid = (reg['anchor_frame'] is not None and dst is not None
                             and src[2] > src[0] and src[3] > src[1]
                             and dst[2] > dst[0] and dst[3] > dst[1]
                             and reg['cf_in_bounds'] >= .15)
                    assert valid == (key in queries), key
                    q = None
                    if valid:
                        query = queries.pop(key)
                        assert query['anchor']['frame'] == reg['anchor_frame']+1
                        assert query['anchor']['bbox_2d'] == dst
                        assert query['query']['bbox_2d'] == src
                        q = scores.pop(key)['p'][1]
                        assert 0 <= q <= 1
                        pair_ids.append(key)
                    scores_by_arm = site_scores(reg, q, r, tr['repro_score'])
                    assert scores_by_arm['full'] == r2[oid][view][f]['cost'], key
                    obs[oid, view, f] = (valid, scores_by_arm)
                    if group == 'dev10' and valid:
                        for arm, val in scores_by_arm.items():
                            masses[arm] += val / len(members)
            data[sc] = (group, obs, contrasts[sc], pair_ids)
        assert not scores and not queries
    return data, {k: masses['full']/masses[k] for k in ARMS}


def variants(scales):
    for arm in ARMS:
        yield arm, arm, scales[arm]
        if arm != 'full':
            yield 'raw_'+arm, arm, 1.


def score_scene(job):
    sc, (group, obs, contrast, pair_ids), scales = job
    roots = inputs(group)
    t1, r2, r3, r4 = [masks(roots['preds']/st/group, sc) for st in ('R0','R2','R3','R4')]
    sam = pkl(SD/'cache/scenediff_frames'/sc/'sam_masks.pkl')
    cache = pkl(roots['cache']/f'{sc}.pkl')
    obj_masks = select.predecode_masks(r4, sorted(track_ids(r4)))
    assert set(contrast) == set(obj_masks)
    multipliers = {i: v['mult_bg'] for i,v in contrast.items()}
    # Completion can remove regions or retire a new track. Check provenance at
    # R3 before accessing R4: a retired integer ID may be reused for a child.
    survivors = {i for i in track_ids(r3) if i not in t1}
    assert all(r4[i] == r3[i] for i in survivors)
    active = {key for key in obs if key[0] in survivors and key[2] in r3[key[0]][key[1]]}
    assert len(active) == sum(len(r3[i].get(v,{})) for i in survivors for v in VIDEOS)
    for i,v,f in active:
        assert r2[i][v][f] == r3[i][v][f]
    out = dict(group=group, linked=len(track_ids(r2))-len(track_ids(t1)),
               observations=len(obs), pairs=len(pair_ids), survivors=len(survivors),
               pair_sha256=hashlib.sha256(json.dumps(sorted(pair_ids)).encode()).hexdigest(),
               active_pairs=sum(obs[key][0] for key in active), methods={})
    for name, arm, factor in variants(scales):
        # R3 and R4 use no score from the new tracks to generate or edit masks.
        # Replay the original fixed edits, carrying each surviving region score.
        for (i,v,f), (valid, scores) in obs.items():
            val = scores[arm]*factor if valid else scores['full']
            r2[i][v][f]['cost'] = val
            if (i,v,f) in active:
                r4[i][v][f]['cost'] = val
        feat = features.extract_r4_features_one_scene(sc, r4, t1, cache, sam)
        kept, _, _, _ = select.run_step_C_adaptive_px(feat, r4, obj_masks, contrast, use_bg=False)
        pred, orig_id = select.build_subset_pred_with_mult(r4, kept, multipliers)
        if arm == 'full':
            equal_preds(r4, masks(roots['preds']/'R4'/group, sc))
            equal_preds(pred, masks(roots['final'], sc))
        def confidences(d, mapping=None):
            return [(mapping[i] if mapping else i, float(em.compute_object_confidence(d[i])))
                    for i in track_ids(d)]
        out['methods'][name] = dict(linked=confidences(r2), pre=confidences(r4),
                                    final=confidences(pred, orig_id))
    return sc, out


def freeze(path, workers):
    data, scales = paired_inputs()
    print('Verified inputs for',len(data),'scenes. Dev10 scales', scales, flush=True)
    for arm, scale in scales.items():
        # All dev10 observations have a valid pair, so mass normalization
        # also matches the total including the common fallback (zero here).
        assert np.isfinite(scale) and scale > 0
    assert all(valid for group,obs,_,_ in data.values() if group == 'dev10'
               for valid,_ in obs.values())
    assert Counter(v[0] for v in data.values()) == dict(dev10=10,sdv40=40,kitchen=55)
    frozen = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(sc, entry, scales) for sc,entry in data.items()]
        for sc,result in pool.map(score_scene, jobs):
            frozen[sc] = result
            if len(frozen)%10 == 0:
                print('Score parity verified through scene',len(frozen),flush=True)
    path.write_text(json.dumps(dict(scales=scales, scenes=frozen), sort_keys=True, allow_nan=False))
    print('All full predictions reproduced exactly.', flush=True)


def match_scene(job):
    sc, entry = job
    group = entry['group']
    root = inputs(group)['preds']
    t1 = masks(root/'R0'/group, sc)
    r2 = masks(root/'R2'/group, sc)
    r4 = masks(root/'R4'/group, sc)
    base, gt = em.load_scene_data(SD/'outputs/scenediff_pred'/sc, DATA/'data'/sc)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(base['H'], base['W'])
        hw = tuple(max(1, round(base[k]*scale)) for k in ('H', 'W'))
    objects, labels, counts = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(objects, labels)
    assert len(truth) == sum(counts.values())
    cache = {}

    def matched(track):
        key = signature(track)
        if key not in cache:
            cache[key] = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw)[0]
        return cache[key]

    gt_r2, gt_r4 = [{i: matched(d[i]) for i in track_ids(d)} for d in (r2, r4)]
    ref = ranking([(float(em.compute_object_confidence(t1[i])),matched(t1[i]))
                   for i in track_ids(t1)])
    by_arm = {'T1': (len(truth), ref['pairs'], ref['hits'])}
    for arm, results in entry['methods'].items():
        for st, pairs in results.items():
            ids = [i for i, s in pairs]
            match = gt_r2 if st=='linked' else gt_r4
            assert ids == (sorted(set(ids)) if st=='final' else list(match))
            rank = ranking([(score, match[i]) for i,score in pairs])
            by_arm[st,arm] = len(truth), rank['pairs'], rank['hits']
        assert by_arm['pre',arm][2] >= by_arm['final',arm][2]
    for st in ('linked','pre'):
        assert all(by_arm[st,k][2] == by_arm[st,'full'][2] for k in entry['methods'])
    # Trace every matched linked track whose survival changes across calibrated
    # variants. Use the R3 membership to exclude IDs reused by split children.
    examples = []
    r3 = masks(root/'R3'/group, sc)
    ids = [i for i in track_ids(r2) if i not in t1]
    changing = [i for i in ids if i in r3 and gt_r4[i] is not None and
                0 < sum(i in dict(entry['methods'][a]['final']) for a in ARMS) < len(ARMS)]
    if changing:
        dirs = inputs(group)
        links = json.loads((dirs['proposals']/f'{group}_r1_tracks.json').read_text())[sc]
        region = pkl(dirs['cache']/f'{sc}.pkl')['regions']
        for i in changing:
            link = links[ids.index(i)]
            v = link['video']
            kept = [region[v,f,r] for f,r in link['members'] if f in r4[i][VIDEOS[v-1]]]
            assert len(kept) == len(r4[i][VIDEOS[v-1]])
            gt_id, j = em.match_object_to_gt_overall_iou(r4[i],truth,ARGS,*hw)
            example = dict(scene=sc, group=group, track=i, gt=str(gt_id),
                           iou=float(j), observations=len(kept),
                           free=[r['cf_free_frac'] for r in kept],
                           replacement=[r['cf_replace_frac'] for r in kept])
            for arm in ARMS:
                scores = entry['methods'][arm]
                example[arm] = dict(score=dict(scores['pre'])[i], selected=i in dict(scores['final']))
            examples.append(example)
    return sc, by_arm, examples


def summarize(key, names, matched, data, reference):
    n = len(names)
    counts = {k:sum(data[s][k] for s in names) for k in
              ('linked','observations','pairs','survivors','active_pairs')}
    ref = [matched[s]['T1'] for s in names]
    full_ids = {(s,i) for s in names for i,_ in data[s]['methods']['full']['final']}
    full_hits = {(s,g) for s in names for g in matched[s]['final','full'][2]}
    gt = sum(e[0] for e in ref)
    out = dict(n_scenes=n, n_gt=gt, budget=counts, methods={}, paired_final={})
    draws = np.random.default_rng(SEED).integers(n, size=(N_BOOT,n))
    boots = {}
    arm_names = data[names[0]]['methods']
    for arm in arm_names:
        stages = {}
        for st in ('linked','pre','final'):
            records = [matched[s][st,arm] for s in names]
            ap, recall = metric(records, range(n))
            gained = sum(len(cur[2]-base[2]) for cur,base in zip(records,ref))
            lost = sum(len(base[2]-cur[2]) for cur,base in zip(records,ref))
            hits = sum(len(e[2]) for e in records)
            assert hits == sum(len(e[2]) for e in ref)+gained-lost
            candidates = sum(len(e[1]) for e in records)
            stages[st] = dict(ap=ap,recall=recall,tp=hits,new=gained,lost=lost,candidates=candidates)
            if arm == 'full':
                old = reference[{'linked':'R2','pre':'R4','final':'R5_D'}[st]]
                for field, val in stages[st].items():
                    assert abs(val-old[field]) < 1e-9,(key, st, field, val, old[field])
            if st=='final':
                ids = {(s,i) for s in names for i,_ in data[s]['methods'][arm]['final']}
                covered = {(s,g) for s in names for g in matched[s]['final',arm][2]}
                out.setdefault('full_vs_control',{})[arm] = dict(
                    added_tracks=len(full_ids-ids), removed_tracks=len(ids-full_ids),
                    added_hits=len(full_hits-covered), lost_hits=len(covered-full_hits))
                boots[arm] = np.array([metric(records, draw) for draw in draws])
        out['methods'][arm] = stages
    for a,b in [('full',k) for k in arm_names if k!='full'] + [
            ('depth_local','local'),('depth_local','depth'),('site','depth'),('local','base')]:
        diff = boots[a]-boots[b]
        out['paired_final'][f'{a} - {b}'] = {
            field:[out['methods'][a]['final'][field]-out['methods'][b]['final'][field],
                   *np.percentile(diff[:,j],[2.5,97.5])]
            for j,field in enumerate(('ap','recall'))}
    return out


def evaluate(path, workers, dest):
    submitted = json.loads(path.read_text())
    data = submitted['scenes']
    split = json.loads((DATA/'splits/val_split.json').read_text())
    assert set(data) == set(split['varied']) | set(split['kitchen'])
    groups = dict(varied=split['varied'], kitchen=split['kitchen'],
                  sdv40=[s for s in split['varied'] if data[s]['group']=='sdv40'],
                  dev10=[s for s in split['varied'] if data[s]['group']=='dev10'])
    assert list(map(len,groups.values())) == [50,55,40,10]
    reference = json.loads((OUT/'validation.json').read_text())['groups']
    matched, examples = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, rows, changed in pool.map(match_scene, data.items()):
            matched[sc] = rows
            examples.extend(changed)
    print('All masks matched, now bootstrapping.', flush=True)
    out = dict(protocol_sha256=hashlib.sha256((OUT/'table5_protocol.md').read_bytes()).hexdigest(),
               scores_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               seed=SEED, n_boot=N_BOOT, valid_pair_scales=submitted['scales'],
               notes='Validation only. Paired differences in points, then 95% limits. '
                     'All arms replay the same cached pairs. Missing pairs keep the full score. '
                     'raw_ means no rescaling. No new VLM inference.',
               matched_links_with_changed_selection=examples, groups={})
    for key,names in groups.items():
        result = summarize(key, names, matched, data, reference[key]['methods'])
        out['groups'][key] = result
        print(key,result['budget'],flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'table5_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with (dest/'table5_results.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['split','method','scale','stage','pairs_available','q_used_on_links',
                    'new_inferences','scene_ap_pct','recall_pct','hits','gained','lost','tracks'])
        for key,res in out['groups'].items():
            count = res['budget']['pairs']
            for name,arm,scale in variants(submitted['scales']):
                used = count if arm in ('local','depth_local','full') else 0
                for stage, stats in res['methods'][name].items():
                    w.writerow([key,name,scale,stage,count,used,0,*stats.values()])
    with (dest/'table5_scenes.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['group','scene','pairs_sha256','pairs','method','selected_ids_before_renumbering',
                    'gt_count','covered_ids','new_ids','lost_ids'])
        for s,entry in data.items():
            ref = matched[s]['T1'][2]
            for arm,stage in entry['methods'].items():
                n, _, hits = matched[s]['final',arm]
                w.writerow([entry['group'],s,entry['pair_sha256'],entry['pairs'],arm,
                            ' '.join(str(i) for i,score in stage['final']),n,
                            *[' '.join(sorted(map(str,items))) for items in (hits,hits-ref,ref-hits)]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--save-manifest',type=Path,help='Keep the pre-evaluation validation scores.')
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        path = args.save_manifest or Path(tmp)/'scores.json'
        freeze(path,args.workers)
        evaluate(path,args.workers,args.out)


if __name__ == '__main__':
    main()
