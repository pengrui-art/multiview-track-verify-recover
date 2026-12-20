"""Post-hoc SceneDiff validation diagnostics only. Read cached scores, never tune."""
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import csv
import json
import pickle
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
import os
BENCH = Path(os.environ.get('SCENEDIFF_BENCH', OUT.parents[2] / 'benchmark'))
BASE = BENCH / 'results/pr_ext'
DATA = BENCH / 'data/raw/scenediff/scenediff_benchmark'
SD = BASE / 'scenediff_official'
REL = BASE / 'scenediff_innov1_track_reliability_zs/outputs'
REC = BASE / 'scenediff_innov2_recovery_r1_r4/outputs'
REF = BASE / 'scenediff_innov2_r5_refine_4b/outputs/exploratory_D'
EXTRA = BASE / 'scenediff_pixel_p7_sdv40_frozen_4b/outputs'
sys.path.insert(0, str(SD / 'repos/scene_diff/scripts'))
import evaluate_multiview as em

ARGS = SimpleNamespace(iou_threshold=0.5, duplicate_match_threshold=1)
VIDEOS = ('video_1', 'video_2')
STAGES = ('R1', 'R2_ctrl', 'R2', 'R3', 'R4', 'R5_D')
N_BOOT = 2000
SEED = 2026


def index(path):
    return {row['id']: row for row in map(json.loads, path.read_text().splitlines())}


def masks(root, scene):
    with (root / scene / 'object_masks.pkl').open('rb') as source:
        return pickle.load(source)


def signature(track):
    return tuple((video, int(frame), tuple(d['mask']['size']), d['mask']['counts'])
                 for video in VIDEOS for frame, d in sorted(track.get(video, {}).items()))


def ranking(tracks):
    claimed = set()
    scored = []
    for score, gt in sorted(tracks, key=lambda t: -t[0]):
        hit = gt is not None and gt not in claimed
        if hit:
            claimed.add(gt)
        scored.append((score, hit))
    return {'pairs': np.asarray(scored, dtype=float).reshape(-1, 2), 'hits': claimed}


def scene_data(scene, subset, group, rel, crops):
    pred, gt = em.load_scene_data(SD / 'outputs/scenediff_pred' / scene, DATA / 'data' / scene)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        h, w = pred['H'], pred['W']
        scale = 1024 / max(h, w)
        hw = round(h * scale), round(w * scale)
    obj, labels, counts = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(obj, labels)
    assert len(truth) == sum(counts.values())
    cache = {}

    def match(track):
        key = signature(track)
        if key not in cache:
            cache[key] = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw)[0]
        return cache[key]

    rows = defaultdict(list)
    rdir = EXTRA / 'upstream/outputs/preds' if group == 'sdv40' else REC / 'preds'
    final = EXTRA / 'preds/R5_D' if group == 'sdv40' else REF / 'preds/D'
    t1 = masks(rdir / 'R0' / group, scene)
    dual = masks(BASE / f'scenediff_b0_vlm_4b/outputs/preds/zeroshot_4b/{subset}_full_ap', scene)
    assert t1 == masks(REL / 'preds/T1' / subset, scene)
    assert set(t1) == set(pred) == set(dual)
    for oid, track in pred.items():
        if oid in ('H', 'W'):
            continue
        assert signature(track) == signature(t1[oid]) == signature(dual[oid])
        scores = defaultdict(list)
        for side, video in enumerate(VIDEOS, 1):
            for f, frame in track.get(video, {}).items():
                key = f'{scene}|o{oid}|{side}:{int(f)}'
                c, r = float(frame['cost']), float(rel[key]['r_T1'])
                scores['B0'].append(c)
                scores['support'].append(c*r)
                d = float(dual[oid][video][f]['cost'])
                scores['dual'].append(d)
                scores['dual_support'].append(d*r)
                if key in crops:
                    q = float(crops[key]['p'][1])
                    x = max(c, 1e-6)
                    scores['A1'].append(x*q)
                    scores['T1'].append(x*q*r)
                    scores['mean'].append(x*(q+r)/2)
                    scores['min'].append(x*min(q, r))
                    scores['max'].append(x*max(q, r))
                else:
                    scores['A1'].append(c)
                    for method in ('T1', 'mean', 'min', 'max'):
                        scores[method].append(c*r)
                assert abs(scores['T1'][-1]-t1[oid][video][f]['cost']) < 1e-8, key
        for method, vals in scores.items():
            rows[method].append((float(np.mean(vals)), match(track)))
    added = {}
    for method in STAGES:
        root = final if method == 'R5_D' else rdir / method
        arm = masks(root / group, scene)
        if method in ('R1', 'R2', 'R2_ctrl'):
            assert all(arm[k] == t1[k] for k in t1)
            keys = {k: signature(v) for k, v in arm.items() if k not in t1}
            if method == 'R1':
                added = keys
            else:
                assert keys == added
        for oid, track in arm.items():
            if oid not in ('H', 'W'):
                rows[method].append((float(em.compute_object_confidence(track)), match(track)))
        if method in ('R2_ctrl', 'R2'):
            assert list(arm)[:len(t1)] == list(t1)
    return len(truth), rows


def metric(group, ix):
    gt = sum(group[j][0] for j in ix)
    scores = np.concatenate([group[j][1] for j in ix], axis=0)
    hits = scores[np.argsort(-scores[:, 0], kind='stable'), 1].cumsum()
    if not gt or not len(hits):
        return (0., 0.)
    ap = em.calculate_voc_ap(hits / gt, hits / np.arange(1, len(hits)+1))
    return (100*ap, 100*hits[-1]/gt)


def gamma_for(data, scenes):
    # Match aggregate score mass of newly added tracks, independent of labels.
    def mass(arm):
        return sum(sum(s for s, _ in data[k][1][arm][len(data[k][1]['T1']):]) for k in scenes)
    return mass('R2') / mass('R2_ctrl')


def evaluate(data, scenes, fixed_gamma):
    gamma = gamma_for(data, scenes)
    series = defaultdict(list)
    for name in scenes:
        n, raw = data[name]
        arms = dict(raw)
        for key, scale in [('mass_matched', gamma), ('dev10_scale', fixed_gamma)]:
            arms[key] = [(s if i < len(raw['T1']) else s*scale, g)
                         for i, (s, g) in enumerate(raw['R2_ctrl'])]
        for arm, candidates in arms.items():
            result = ranking(candidates)
            series[arm].append((n, result['pairs'], result['hits']))
    m = len(scenes)
    idx = np.random.default_rng(SEED).integers(m, size=(N_BOOT, m))
    results, boots, contrasts = {}, {}, {}
    for arm, entries in series.items():
        ap, recall = metric(entries, range(m))
        new = sum(len(e[2] - ref[2]) for e, ref in zip(entries, series['T1']))
        lost = sum(len(ref[2] - e[2]) for e, ref in zip(entries, series['T1']))
        results[arm] = dict(ap=ap, recall=recall, tp=sum(len(e[2]) for e in entries),
                            candidates=sum(len(e[1]) for e in entries), new=new, lost=lost)
        if arm not in ('B0', 'R1', 'R3'):
            boots[arm] = np.array([metric(entries, sample) for sample in idx])
    for a, b in [('T1', other) for other in ('support','A1','mean','min','max','dual','dual_support')] + [
            ('dual_support','dual'),
            ('R2','R2_ctrl'), ('R2','mass_matched'), ('R2','dev10_scale'),
            ('R4','T1'), ('R5_D','R4'), ('R5_D','T1')]:
        intervals = np.percentile(boots[a]-boots[b], [2.5, 97.5], axis=0)
        contrasts[f'{a} - {b}'] = {key:[results[a][key]-results[b][key], *intervals[:, i]]
                                    for i, key in enumerate(('ap', 'recall'))}
    return dict(scenes=m, gt=sum(data[k][0] for k in scenes), gamma=gamma,
                methods=results, paired=contrasts)


def main():
    split = json.loads((DATA / 'splits/val_split.json').read_text())
    dev = {p.name for p in (REC / 'preds/R0/dev10').iterdir() if p.is_dir()}
    extra = {p.name for p in (EXTRA / 'preds/R5_D/sdv40').iterdir() if p.is_dir()}
    assert len(dev) == 10 and len(extra) == 40 and dev.isdisjoint(extra)
    assert set(split['varied']) == dev | extra and len(set(split['kitchen'])) == 55
    data = {}
    for subset in ('varied', 'kitchen'):
        rel = index(REL / f'track_rel/track_rel_val_{subset}.jsonl')
        crops = index(BASE / f'scenediff_b0_vlm_4b/outputs/scores/zeroshot/zs_val_{subset}_crop.jsonl')
        for i, scene in enumerate(split[subset]):
            group = 'dev10' if scene in dev else 'sdv40' if scene in extra else 'kitchen'
            data[scene] = scene_data(scene, subset, group, rel, crops)
            if i % 10 == 0:
                print(subset, i+1)
    groups = {'dev10':[s for s in split['varied'] if s in dev],
              'sdv40':[s for s in split['varied'] if s in extra],
              'varied':split['varied'], 'kitchen':split['kitchen']}
    fixed = gamma_for(data, groups['dev10'])
    out = dict(status='Post-hoc validation replay only. Nominal paired percentile intervals in points.',
               seed=SEED, n_boot=N_BOOT, dev10_scale=fixed, groups={})
    official = json.loads((REC / 'eval/recovery_r1_r4_ablation_summary.json').read_text())['official']
    archive = json.loads((REL / 'eval/B0_x_Tlen_2x2_attrib/decomp_t1_fast_replay.json').read_text())['subsets']
    for name, scenes in groups.items():
        stats = evaluate(data, scenes, fixed)
        checks = {'dev10':{'R5_D':.6207}, 'sdv40':{'R5_D':.6006},
                  'varied':{}, 'kitchen':{'R5_D':.3776}}[name]
        if name != 'sdv40':
            checks['dual'] = {'dev10':.5112, 'varied':.4668, 'kitchen':.2057}[name]
        if name in official:
            for arm, rec in official[name].items():
                if arm != 'R3_rescore_LT':
                    method = {'R0':'T1', 'R2_uniform':'mass_matched'}.get(arm, arm)
                    checks[method] = rec['obj_sc_ap_without_class']
                    assert stats['methods'][method]['tp'] == rec['obj_tp']
        if name in split:
            old = archive[f'val_{name}_{len(scenes)}']['obj_sc_ap_no_cls']
            checks.update({k:old[k] for k in ('B0','A1','T1')}, support=old['B0_x_LoverT'])
        for arm, expected in checks.items():
            actual = stats['methods'][arm]['ap']
            assert abs(actual - 100*expected) <= .006, (name, arm, actual, expected)
        stats['reference_checks_percent'] = {k:v*100 for k,v in checks.items()}
        out['groups'][name] = stats
        print(name, stats['methods']['R5_D'], stats['paired']['R5_D - T1'])
    (OUT / 'validation.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    with (OUT / 'validation.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['group','n_scenes','n_gt','method','scene_ap_pct','recall_pct','tp',
                         'candidates','new_vs_T1','lost_vs_T1'])
        for name, stats in out['groups'].items():
            for key, values in stats['methods'].items():
                writer.writerow([name, stats['scenes'], stats['gt'], key, *values.values()])


if __name__ == '__main__':
    main()
