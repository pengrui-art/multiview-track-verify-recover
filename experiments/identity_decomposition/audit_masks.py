"""Post-hoc CPU check using the frozen masks and the local SceneDiff evaluator.
Run from this directory with the Python environment in scenediff_official/.venv.
Output contains only IDs, labels and scores. No change to predictions.
"""
from pathlib import Path
import sys, json
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "table4_5_validation"))
from validation_replay import SD, BASE, DATA, ARGS, em, masks, signature

def audit_one(pair):
    split, scene = pair
    t1 = masks(BASE / f'scenediff_t1_test_frozen/outputs/preds/T1_test_{split}',scene)
    full = masks(BASE / f'scenediff_r5d_test_frozen_4b/outputs/preds/R5_D/test_{split}',scene)
    base, gt = em.load_scene_data(SD / 'outputs/scenediff_pred' / scene, DATA / 'data' / scene)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        hw = tuple(max(1,round(base[k]*1024/max(base['H'],base['W']))) for k in ('H','W'))
    obj, labels, counts = em.extract_ground_truth(gt,*hw,30)
    truth = em.organize_gt_objects(obj, labels)
    assert len(truth) == sum(counts.values())
    output = {'gt':{str(i):int(y['label']) for i,y in truth.items()}}
    assert set(t1)==set(base)
    for oid in set(base)-{'H','W'}:
        assert signature(base[oid])==signature(t1[oid])
    for name,pred in [('T1',t1), ('Full',full)]:
        rows = []
        for oid,tr in pred.items():
            if oid in ('H','W'):
                continue
            label = int('video_1' in tr and 'video_2' in tr)
            any_id, _ = em.match_object_to_gt_overall_iou(tr,truth,ARGS,*hw)
            same_id, _ = em.match_object_to_gt_overall_iou(tr,truth,ARGS,*hw,required_label=label)
            rows.append([str(oid),float(em.compute_object_confidence(tr)),label,
                         str(any_id) if any_id is not None else None,
                         str(same_id) if same_id is not None else None])
        output[name]=rows
    return output

if __name__=='__main__':
    splits = json.loads((DATA/'splits/test_split.json').read_text())
    em.cv2.setNumThreads(1)
    em.torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=5) as pool:
        result = {}
        for split,scenes in splits.items():
            result[split] = dict(zip(scenes,pool.map(audit_one,[(split,sc) for sc in scenes])))
            print(split,len(scenes),flush=True)
    (HERE/'matches.json').write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
