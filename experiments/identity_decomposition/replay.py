"""Read-only post-hoc diagnostics. Uses the bundled matches.json. Requires Python + numpy."""
import csv, json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'table3_dual_control'
records = json.loads((HERE/'matches.json').read_text())
frames = defaultdict(list)
with (DUAL/'table2_observations.csv').open() as f:
    for r in csv.DictReader(f):
        frames[r['split'],r['scene'],r['track']].append(r)
with (DUAL/'table2_tracks.csv').open() as f:
    tracks = {(r['split'],r['scene'],r['track']):r for r in csv.DictReader(f) if r['track']}
assert len(tracks)==len(frames)==2190 and sum(map(len,frames.values()))==6626

def initial_scores(key):
    rows = frames[key]
    count = Counter(r['video'] for r in rows)
    scores = []
    for r in rows:
        c = float(r['base'])
        support = round(count[r['video']]/int(r['sampled_frames']),6)
        local = max(1e-6,c)*float(r['local_p']) if r['local_p'] else c
        scores.append((c,local,c*support,local*support))
    return np.mean(scores,axis=0)

def prepare(split,scenes):
    metrics = ['B0','Local','Support','T1','Full','Type_T1','Type_Full','Type_B0']
    parts = {name:[] for name in metrics}
    covered = {mode:[] for mode in ('agnostic','typed','typed_move','typed_nonmove')}
    for sc,d in scenes.items():
        rows = defaultdict(list)
        for oid,score,label,m,t in d['T1']:
            key = (split,sc,oid)
            c = initial_scores(key)
            ref = tracks[key]
            assert abs(c[0]-float(ref['B0']))<1e-10 and abs(c[3]-score)<1e-10
            assert m==(ref['matched_gt'] or None)
            for i,name in enumerate(metrics[:4]):
                rows[name].append((c[i],m))
            rows['Type_B0'].append((c[0],t))
            rows['Type_T1'].append((score,t))
        for oid,score,label,m,t in d['Full']:
            rows['Full'].append((score,m))
            rows['Type_Full'].append((score,t))
        hits = {}
        for name in metrics:
            a = []
            seen = set()
            for score,m in sorted(rows[name], key=lambda p:-p[0]):
                a.append((score,int(m is not None and m not in seen)))
                if m is not None:
                    seen.add(m)
            hits[name]=seen
            parts[name].append(np.array(a,dtype=float).reshape(-1,2))
        for mode in covered:
            ids = [set(hits[name]) for name in (('T1','Full') if mode=='agnostic' else ('Type_T1','Type_Full'))]
            gt = set(d['gt'])
            if mode in ('typed_move','typed_nonmove'):
                gt = {s for s in gt if d['gt'][s]==int(mode=='typed_move')}
            before,after = [ids[i]&gt for i in range(2)]
            covered[mode].append((len(gt),len(before),len(after),len(after-before),len(before-after)))
    return parts, {mode:np.array(values) for mode,values in covered.items()}

def ap(mat,n_gt):
    order = np.argsort(-mat[:,0],kind='stable')
    tp = mat[order,1].astype(bool)
    env = np.maximum.accumulate((np.cumsum(tp)/np.arange(1,len(tp)+1))[::-1])[::-1]
    return 100*env[tp].sum()/n_gt

def paired(parts,covered,groups):
    ng = covered['agnostic'][:,0]
    rng = np.random.default_rng(2026)
    contrasts = [('T1','B0'),('T1','Local'),('T1','Support'),('Full','T1'),('Type_Full','Type_T1')]
    draws = rng.integers(len(groups),size=(2000,len(groups)))
    by_key=defaultdict(list)
    for sample in draws:
        ix = [i for j in sample for i in groups[j]]
        n = int(ng[ix].sum())
        aps = {name:ap(np.concatenate([arr[i] for i in ix]),n) for name,arr in parts.items()}
        for a,b in contrasts:
            by_key[a+' - '+b].append(aps[a]-aps[b])
        for mode,arr in covered.items():
            tot,pre,post,g,l = arr[ix].sum(axis=0)
            if tot:
                by_key[mode+' recall change'].append(100*(post-pre)/tot)
    return {name:list(np.percentile(vals,[2.5,97.5]).round(7)) for name,vals in by_key.items()}

def shared_capture_groups(scenes):
    # Sensitivity only. Connect pairs by shared capture ID, not by participant.
    parent = list(range(len(scenes)))
    def root(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    owners = {}
    for i,s in enumerate(scenes):
        a = re.fullmatch(r'(P\d+-\d+-\d+_\d+)_(P\d+-\d+-\d+_\d+)',s)
        assert a
        for k in a.groups():
            parent[root(i)]=root(owners.setdefault(k,i))
    groups=defaultdict(list)
    for i in range(len(scenes)):
        groups[root(i)].append(i)
    return list(groups.values()),len(owners)

def summarize(split,scenes):
    parts,covered = prepare(split,scenes)
    out = {}
    ap_table = {name:ap(np.concatenate(arr),covered['agnostic'][:,0].sum()) for name,arr in parts.items()}
    # B0 and T1 have identical mask groups and change categories.
    base_type = ap_table.pop('Type_B0')
    assert round(base_type, 2) == {'varied': 19.47, 'kitchen': 8.98}[split]
    print(split, 'B0 Type AP', round(float(base_type), 5))
    ranked = np.concatenate(parts['Full'])
    top = ranked[np.argsort(-ranked[:, 0], kind='stable')[:100], 1]
    assert top.sum() == {'varied': 67, 'kitchen': 72}[split]
    out['pooled_ap_percent'] = {n:round(float(v),5) for n,v in ap_table.items()}
    expected = {'varied':[24.01,37.77,40.79,30.63,28.29], 'kitchen':[12.07,26.21,31.95,20.61,22.83]}
    assert [round(ap_table[k],2) for k in ('B0','T1','Full','Type_T1','Type_Full')]==expected[split]
    out['coverage'] = {mode:dict(zip(['gt','T1','Full','gained','lost'],arr.sum(axis=0).tolist())) for mode,arr in covered.items()}
    out['paired_bootstrap_ci95_pp'] = paired(parts,covered,[[i] for i in range(len(scenes))])
    if split=='kitchen':
        groups,ids = shared_capture_groups(scenes)
        out['num_distinct_capture_ids'] = ids
        out['group_size_counts'] = dict(Counter(map(len,groups)))
        out['shared_capture_bootstrap_ci95_pp'] = paired(parts,covered,groups)
        out['by_participant'] = {}
        for p in sorted(set(s.split('-')[0] for s in scenes)):
            idx = [i for i,s in enumerate(scenes) if s.startswith(p+'-')]
            aps = {name:ap(np.concatenate([arr[i] for i in idx]),covered['agnostic'][idx,0].sum()) for name,arr in parts.items()}
            out['by_participant'][p]=dict(n_pairs=len(idx),stage2_gain_pp=round(float(aps['Full']-aps['T1']),3))
    return out

results={split:summarize(split,scenes) for split,scenes in records.items()}
# JSON stores integer histogram keys as strings.
reference = json.loads((HERE/'diagnostics.json').read_text())
assert json.loads(json.dumps(results)) == reference, 'diagnostic replay mismatch'
for split, data in results.items():
    print(split, data['pooled_ap_percent'])
    print('95% paired intervals (points)', data['paired_bootstrap_ci95_pp'])
    if 'shared_capture_bootstrap_ci95_pp' in data:
        print('Shared captures', data['shared_capture_bootstrap_ci95_pp']['Full - T1'])
    print('Distinct matches', data['coverage'])
