"""Recover the two test-set precision envelopes from cached masks on CPU.

Run inside paper/information_fusion using the local SceneDiff environment.
Only the aggregate plot coordinates are needed to compile the manuscript.
"""
import csv
import json
import numpy as np

from validation_replay import ARGS, BASE, DATA, OUT, SD, em, masks, ranking, signature

FROZEN = BASE / 'scenediff_r5d_test_frozen_4b/outputs'
REPORT = json.loads((FROZEN / 'eval/r5d_test_frozen_4b_summary.json').read_text())


def evaluate(split):
    scenes = json.loads((FROZEN / f'stageA/{split}_scenes.json').read_text())
    roots = {
        'B0': SD / 'outputs/scenediff_pred',
        'T1': BASE / f'scenediff_t1_test_frozen/outputs/preds/T1_{split}',
        'R5_D': FROZEN / f'preds/R5_D/{split}',
    }
    pairs, covered = {m: [] for m in roots}, {m: set() for m in roots}
    n_gt = 0
    for scene in scenes:
        base, gt = em.load_scene_data(roots['B0'] / scene, DATA / 'data' / scene)
        hw = em.get_target_hw_from_gt(gt, 1024)
        if hw is None:
            scale = 1024 / max(base['H'], base['W'])
            hw = tuple(max(1, round(base[k] * scale)) for k in ('H', 'W'))
        objects, labels, counts = em.extract_ground_truth(gt, *hw, 30)
        truth = em.organize_gt_objects(objects, labels)
        assert len(truth) == sum(counts.values())
        n_gt += len(truth)
        cache = {}
        for method, root in roots.items():
            pred = base if method == 'B0' else masks(root, scene)
            if method == 'T1':
                assert pred.keys() == base.keys()
            observations = []
            for key, track in pred.items():
                if key in ('H', 'W'):
                    continue
                ident = signature(track)
                if method == 'T1':
                    assert ident == signature(base[key])
                if ident not in cache:
                    cache[ident] = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw)[0]
                observations.append((em.compute_object_confidence(track), cache[ident]))
            scored = ranking(observations)
            pairs[method].extend(scored['pairs'])
            covered[method].update((scene, g) for g in scored['hits'])
    assert len(scenes) == len(set(scenes)) == REPORT['split_meta'][split]['n_scenes']
    assert n_gt == REPORT['split_meta'][split]['total_gt_objects']
    assert covered['B0'] == covered['T1']
    gained = len(covered['R5_D'] - covered['T1'])
    lost = len(covered['T1'] - covered['R5_D'])
    assert (gained, lost) == {'test_varied': (36, 9), 'test_kitchen': (34, 2)}[split]
    print(split, len(scenes), 'scenes', n_gt, 'objects, gains/losses', gained, lost)
    for method, records in pairs.items():
        ref = REPORT['official'][split][method]
        hit = np.array([h for _, h in sorted(records, key=lambda row: -row[0])], dtype=bool)
        recall = hit.cumsum() / n_gt
        precision = hit.cumsum() / np.arange(1, hit.size + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1][hit]
        ap = em.calculate_voc_ap(recall, precision)
        assert abs(ap - envelope.sum() / n_gt) < 1e-12
        assert hit.size == ref['total_candidates']
        assert hit.sum() == len(covered[method]) == ref['obj_tp']
        assert hit[:100].sum() == REPORT['patk'][split][method]['P@100']['tp']
        print(method, hit.size, 'candidates', hit.sum(), 'hits, AP', 100*ap, 'target', 100*ref['obj_sc_ap_without_class'])
        assert abs(ap - ref['obj_sc_ap_without_class']) < 0.000051
        # Each precision value holds over the recall interval ending at the hit.
        # Remove interior points of a flat run, preserving its right endpoint.
        out = OUT / 'figures' / f'{split}_{method}.csv'
        with out.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['recall', 'precision'])
            writer.writerow(['0', f'{100*envelope[0]:.8f}'])
            for j, p in enumerate(envelope, 1):
                if j == len(envelope) or p != envelope[j]:
                    writer.writerow([f'{100*j/n_gt:.8f}', f'{100*p:.8f}'])


if __name__ == '__main__':
    for name in ('test_varied', 'test_kitchen'):
        evaluate(name)
