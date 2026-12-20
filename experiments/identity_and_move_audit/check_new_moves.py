"""Post-hoc check of Sec. 5.9. Only read the frozen accuracy runs and labels.
For every newly covered move, search all final two-visit tracks, even duplicates.
"""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from identity_audit import TEST, DATA, ARGS, VIDEOS, em, masks, methods, signature


def check_scene(item):
    split, scene = item
    roots = methods(scene, split, True)
    verified, gt = em.load_scene_data(roots['T1'] / scene, DATA / 'data' / scene)
    final = masks(roots['R5_D'], scene)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(verified['H'], verified['W'])
        hw = tuple(max(1, round(verified[k] * scale)) for k in ('H', 'W'))
    obj, labels, _ = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(obj, labels)
    moves = {g for g, t in truth.items() if t['label'] == 1}
    cache = {}

    def hits(pred):
        by_gt = {}
        typed = set()
        tracks = [(k, t) for k, t in pred.items() if k not in ('H', 'W')]
        for k, t in sorted(tracks, key=lambda x: -em.compute_object_confidence(x[1])):
            two = all(v in t for v in VIDEOS)
            assert two == all(t.get(v) for v in VIDEOS)
            sig = signature(t)
            if sig not in cache:
                cache[sig] = tuple(em.match_object_to_gt_overall_iou(
                    t, truth, ARGS, *hw, required_label=label)[0] for label in [None, int(two)])
            g, h = cache[sig]
            if g is not None:
                by_gt.setdefault(g, (k, two))
            if h is not None:
                typed.add(h)
        return by_gt, typed

    old, old_typed = hits(verified)
    new, new_typed = hits(final)
    gained = set(new) - set(old)
    two_sided = {k: t for k, t in final.items()
                 if k not in ('H', 'W') and all(t.get(v) for v in VIDEOS)}
    examples = []
    for g in sorted(gained & moves):
        best = max((em.compute_stacked_mask_iou(em.build_pred_masks_by_video(t, *hw),
                                               truth[g], *hw) for t in two_sided.values()), default=None)
        k, both = new[g]
        examples.append(dict(scene=scene, gt=str(g), credited_track=str(k),
                             credited_visits=2 if both else 1, type_aware_hit=g in new_typed,
                             two_visit_tracks=len(two_sided), best_two_visit_iou=best))
    return dict(before=len(old), after=len(new), gained=len(gained), lost=len(set(old)-set(new)),
                moved_gained=len(examples), moved_lost=len((set(old)-set(new)) & moves),
                typed_gained=len(new_typed-old_typed), typed_lost=len(old_typed-new_typed),
                typed_moved_gained=len((new_typed-old_typed) & moves),
                typed_moved_lost=len((old_typed-new_typed) & moves)), examples


def main():
    report = json.loads((TEST / 'eval/r5d_test_frozen_4b_summary.json').read_text())
    prior = json.loads((HERE.parent / 'identity_audit.json').read_text())
    result = dict(comparison='R5_D vs T1, full accuracy lists', threshold='stacked IoU > 0.5',
                  missing_iou='No two-visit track in the final list for this scene.', splits={})
    with ProcessPoolExecutor(max_workers=4) as workers:
        for split in ('varied', 'kitchen'):
            name = 'test_' + split
            scenes = json.loads((TEST / f'stageA/{name}_scenes.json').read_text())
            rows = list(workers.map(check_scene, [(split, scene) for scene in scenes]))
            counts = {k: sum(obj[k] for obj, _ in rows) for k in rows[0][0]}
            diag = report['gt_gain_loss_diagnostics'][name]['R5_D_vs_T1']
            assert counts['before'] == diag['no_cls_b'] and counts['after'] == diag['no_cls_a']
            for prefix, tag in [('', 'no_cls'), ('typed_', 'with_cls')]:
                for change in ('gained', 'lost'):
                    assert counts[prefix+change] == diag[f'{tag}_{change}_n']
                    assert counts[prefix+'moved_'+change] == diag[f'{tag}_{change}_by_type'].get('moved', 0)
            cases = [entry for _, entries in rows for entry in entries]
            singles = [e for e in cases if e['credited_visits']==1]
            assert len(singles) == prior[name]['stages']['R5_D']['new_moved_hit_by_one_sided_track']
            counts.update(scenes=len(scenes), new_moves_credited_on_one_visit=len(singles),
                          also_type_aware_hits=sum(e['type_aware_hit'] for e in singles),
                          any_two_visit_iou_above_threshold=sum((e['best_two_visit_iou'] or 0)>ARGS.iou_threshold for e in singles))
            result['splits'][name] = dict(counts=counts, newly_covered_moves=cases)
            print(name, counts, flush=True)
    (HERE/'new_moves.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__=='__main__':
    main()
