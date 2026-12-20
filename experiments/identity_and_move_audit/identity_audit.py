"""Post-hoc validation transitions and test identity audit using frozen masks.

With --details FILE, also write a local index for tracing example masks.
No training, inference, threshold search or changes to cached predictions.
"""
from collections import Counter
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "table4_5_validation"))
from validation_replay import (SD, BASE, REC, EXTRA, REF, OUT, DATA, ARGS, em,
                               masks, signature, VIDEOS)

TEST = BASE / 'scenediff_r5d_test_frozen_4b/outputs'
VAL = json.loads((DATA / 'splits/val_split.json').read_text())


def methods(scene, split, test):
    if test:
        tag = f'test_{split}'
        return {
            'B0': SD / 'outputs/scenediff_pred',
            'T1': BASE / f'scenediff_t1_test_frozen/outputs/preds/T1_{tag}',
            'R5_D': TEST / f'preds/R5_D/{tag}'}
    group = ('dev10' if (REC / 'preds/R0/dev10' / scene).is_dir() else
             'sdv40' if split == 'varied' else 'kitchen')
    root = EXTRA / 'upstream/outputs/preds' if group == 'sdv40' else REC / 'preds'
    final = EXTRA / 'preds/R5_D' if group == 'sdv40' else REF / 'preds/D'
    return {**{('T1' if stage == 'R0' else stage): root / stage / group
               for stage in ('R0', 'R1', 'R2', 'R3', 'R4')}, 'R5_D': final / group}


def read_scene(scene, split, test):
    base, gt = em.load_scene_data(SD / 'outputs/scenediff_pred' / scene, DATA / 'data' / scene)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(base['H'], base['W'])
        hw = tuple(max(1, round(base[k] * scale)) for k in ('H', 'W'))
    obj, labels, counts = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(obj, labels)
    assert len(truth) == sum(counts.values())
    result, cache = {}, {}
    for stage, root in methods(scene, split, test).items():
        pred = base if stage == 'B0' else masks(root, scene)
        records = []
        for key, track in pred.items():
            if key in ('H', 'W'):
                continue
            ident = signature(track)
            if ident not in cache:
                cache[ident] = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw)
            match, iou = cache[ident]
            records.append(dict(key=int(key), gt=None if match is None else str(match),
                                iou=float(iou), score=float(em.compute_object_confidence(track)),
                                sides=[len(track.get(side, {})) for side in VIDEOS]))
        result[stage] = sorted(records, key=lambda r: -r['score'])
    return {str(g): int(t['label']) for g,t in truth.items()}, result


def run(split, test, details):
    scenes = (json.loads((TEST / f'stageA/test_{split}_scenes.json').read_text())
              if test else VAL[split])
    contract = json.loads((OUT / 'validation.json').read_text())['groups'][split]['methods']
    name = ('test_' if test else 'val_') + split
    report = json.loads((TEST / 'eval/r5d_test_frozen_4b_summary.json').read_text())
    steps, before = {}, None
    gt_count = 0
    covered, one_sided, moved = {}, {}, set()
    empty_scenes, nonempty, false_alarms = 0, Counter(), Counter()
    for scene in scenes:
        labels, records = read_scene(scene, split, test)
        gt_count += len(labels)
        moved.update((scene,key) for key,label in labels.items() if label)
        if not labels:
            empty_scenes += 1
            for stage, rows in records.items():
                false_alarms[stage] += len(rows)
                nonempty[stage] += bool(rows)
        if details is not None:
            details[scene] = dict(group=name, labels=labels, stages=records)
        for stage, tracks in records.items():
            hits = covered.setdefault(stage, set())
            singles = one_sided.setdefault(stage, set())
            for tr in tracks:
                g = tr['gt']
                uid = (scene, g)
                if g is None or uid in hits:
                    continue
                hits.add(uid)
                if labels[g] and min(tr['sides']) == 0:
                    singles.add(uid)
    for stage, curr in covered.items():
        count = report['official'][name][stage]['obj_tp'] if test else contract[stage]['tp']
        assert len(curr) == count, (name, stage, count, len(curr))
        ref = covered['T1']
        steps[stage] = dict(hits=len(curr), gained=len(curr-before) if before is not None else None,
                            lost=len(before-curr) if before is not None else None,
                            newly_covered_moves_vs_verification=len((curr-ref) & moved),
                            lost_moves_vs_verification=len((ref-curr) & moved),
                            unchanged_scenes_with_predictions=nonempty[stage],
                            predictions_on_unchanged_scenes=false_alarms[stage],
                            moved_hit_by_one_sided_track=len(one_sided[stage]),
                            new_moved_hit_by_one_sided_track=len(one_sided[stage]-ref))
        before = curr
    if test:
        assert covered['B0'] == covered['T1']
        diag = report['gt_gain_loss_diagnostics'][name]['R5_D_vs_T1']
        assert steps['R5_D']['gained'] == diag['no_cls_gained_n']
        assert steps['R5_D']['lost'] == diag['no_cls_lost_n']
    print(name,steps)
    return dict(n_scenes=len(scenes), n_gt=gt_count, n_unchanged=empty_scenes, stages=steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--details',type=Path)
    args = parser.parse_args()
    details = {} if args.details else None
    out = {}
    for test in (False, True):
        for split in ('varied', 'kitchen'):
            out[('test_' if test else 'val_')+split]=run(split, test, details)
            if args.details:
                args.details.write_text(json.dumps(details))
    Path(__file__).resolve().with_name('identity_audit.json').write_text(json.dumps(out,indent=2)+'\n')
