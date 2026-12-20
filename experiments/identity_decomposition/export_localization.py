"""Export region match flags and pixel counts from the local SceneDiff experiment tree.

Run only with the original benchmark data and frozen predictions, using the
SceneDiff environment and the paths in stageE_eval_and_bootstrap_test.py.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src/stage2_recovery'))
import stageE_eval_and_bootstrap_test as stage

def collect(item):
    split, scene = item
    tag = 'test_' + split
    paths = {
        'B0': stage.B0_PRED_DIR,
        'T1': stage.T1_TEST_ROOT / 'outputs/preds' / ('T1_' + tag),
        'Full': stage.EXP / 'outputs/preds/R5_D' / tag,
        'P5': stage.EXP.parent / 'scenediff_r5d_p5_test_frozen_4b/outputs/preds/P5' / tag,
    }
    row = {}
    for method, folder in paths.items():
        record = stage.collect_per_scene_records_with_px(folder, [scene])[scene]
        assert row.setdefault('gt_regions', record['gt_regions']) == record['gt_regions']
        row[method] = {'pixels': [record['px_tp'], record['px_fp'], record['px_fn']]}
        if method != 'P5':
            row[method]['regions'] = record['reg_infos']
    assert row['B0']['pixels'] == row['T1']['pixels']
    return row

if __name__ == '__main__':
    stage.em.cv2.setNumThreads(1)
    stage.torch.set_num_threads(1)
    splits = json.loads((stage.RAW_ROOT / 'splits/test_split.json').read_text())
    out = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for split, scenes in splits.items():
            out[split] = dict(zip(scenes, pool.map(collect, [(split, s) for s in scenes])))
            print(split, len(scenes), flush=True)
    (HERE / 'localization.json').write_text(json.dumps(out, separators=(',', ':')) + '\n')
