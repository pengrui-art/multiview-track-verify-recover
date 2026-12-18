"""Count comparisons in the separate accuracy runs, without loading evaluation labels."""
from common7 import B, ROOT, R, T, csv, json, scenarios, Counter, defaultdict
from table7_audit import VLM, FROZEN_Q, RECIPES, check

def extract():
    roster = {row['scene']:row['split'] for row in scenarios()}
    counts = defaultdict(Counter)
    ids = {k:set() for k in VLM}
    for split in ('varied', 'kitchen'):
        source = dict(local=T/f'outputs/qwen_scores/zs_test_{split}_crop.jsonl',
                      scene=T/f'outputs/queries/items_test_{split}.jsonl',
                      links=R/f'outputs/stageC1/test_{split}_r1_r2_scores.jsonl',
                      parts=R/f'outputs/stageC1/test_{split}_r4_scores.jsonl',
                      background=R/f'outputs/stageD2/qwen4b_test_{split}_contrast_scores.jsonl')
        for key,path in source.items():
            with path.open() as f:
                for line in f:
                    item = json.loads(line)
                    sc = item['group']
                    idx = item['id']
                    check(roster[sc]==split and idx.startswith(sc+'|') and idx not in ids[key], key, idx)
                    counts[sc][key]+=1
                    ids[key].add(idx)
    observed = {'local':set(), 'scene':set()}
    with (B.parents[2]/'paper/information_fusion/table2_observations.csv').open() as f:
        for item in csv.DictReader(f):
            key = "{scene}|o{track}|{video}:{frame}".format(**item)
            check(item['global_p'] and key not in observed['scene'],key)
            observed['scene'].add(key)
            if item['local_p']:
                observed['local'].add(key)
    for key,scored in observed.items():
        check(ids[key]==scored,key,'Table 2 comparison IDs')
    totals={k:sum(len(ids[s]) for s in recipe if s in ids) for k,recipe in RECIPES.items()}
    check(totals==FROZEN_Q,totals)
    out=ROOT/'release'
    out.mkdir(exist_ok=True)
    with (out/'accuracy_queries.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['split','scene_name',*VLM])
        for sc,split in roster.items():
            w.writerow([split,sc,*[counts[sc][k] for k in VLM]])
    print('Accuracy runs:',len(roster),'scenes,',totals)

if __name__=='__main__':
    extract()
