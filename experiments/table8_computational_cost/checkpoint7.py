"""Seal or verify the last complete Table 7 records and their offline inputs."""
from export7 import *
from table7_audit import distribution
from statistics import median
import argparse

def files_for(r,complete):
    sc=r['scene']
    space=W/f"lane{r['lane']}"
    out=space/'items'/sc
    yield from (FRAMES/sc).rglob('*')
    yield PREDS/sc/'object_masks.pkl'
    yield space/'features'/(sc+'.pkl')
    yield space/'geometry'/(sc+'.pt')
    yield out/'proposals.json'
    yield out/'base_result.pkl'
    for tag in VLM[:4]:
        q=out/(tag+'.jsonl')
        yield q
        for item in lines(q):
            for p in item['images']:
                f=Path(p)
                check(f.is_relative_to(space),sc,f)
                if not f.is_relative_to(space/'input'):
                    yield f
                else:
                    check(f.is_file() and f.resolve().is_relative_to(FRAMES/sc),sc,f)
    if complete:
        for tag in VLM[:4]:
            yield out/(tag+'_scores.jsonl')
        for kind in ('dual','verify','r4'):
            yield space/kind/sc/'object_masks.pkl'
        for name in ('dual_result.pkl','verify_result.pkl','r4_features.pkl'):
            yield out/name

def freeze():
    seen={}
    kept=[]
    raw=[]
    base=[]
    records=[]
    working=[]
    for row in scenarios():
        sc=row['scene']
        lane=row['lane']
        stats={k:read_stat(k,sc) for k in STAGES if stat_path(k,sc).exists()}
        complete='assemble' in stats
        have={'raw','align','recovery','emit_base'}
        if complete:
            have|={'local','scene','links','parts','fuse_dual','emit_dual','fuse_verify','emit_verify','assemble'}
        check(have==set(stats),sc,have^set(stats))
        for stage,x in stats.items():
            check(x['gpu']==str(lane+1) and x['lane']==lane and x['split']==row['split'] and x['scene']==sc and
                  x['stage']==stage and x['seconds']>0 and x['reserved']>=x['peak']>=x.get('resident',0),sc,stage)
            check(x['peak']==0 or x['time_utc']<'2026-12-17T14:53:37Z',sc,stage)
            records.append(x)
        a,b,c=stats['raw'],stats['align'],stats['recovery']
        om=masks(PREDS,sc)
        compare(sc,a,om)
        check(a['frames_identical'] and a['sam_bytes_identical'],sc,'input files')
        check(stats['emit_base']['n_tracks']==a['tracks']==stats['emit_base']['n_pixel'],sc,'base')
        base.append(stats['emit_base'])
        raw.append(a)
        out=W/f'lane{lane}'/'items'/sc
        ranked=pick(out/'base_result.pkl')['ranking']
        ids=tracks(om)
        check(set(ids)==set(k for k,v in ranked) and len(ranked)==len(ids),sc,'ranking')
        check(all(math.isclose(fmean(t['cost'] for _,_,t in instances(ids[k])),v) for k,v in ranked)
              and sorted(ranked,key=lambda item:-item[1])==ranked,sc,'baseline mean')
        if complete: kept.append(sc)
        for stage,n in zip(VLM[:4],(b['n_local'],b['n_global'],c['n_links'],c['n_parts'])):
            qs=lines(out/(stage+'.jsonl'))
            check(len(qs)==n==len(set(q['id'] for q in qs)),sc,stage,'query count')
            if complete:
                scores=lines(out/(stage+'_scores.jsonl'))
                check(len(scores)==n==stats[stage]['queries'] and {q['id'] for q in qs}=={q['id'] for q in scores},sc,stage,'score ids')
                check(all(len(q['p'])==3 and abs(sum(q['p'])-1)<3e-5 and all(0<=x<=1 for x in q['p']) for q in scores),sc,stage,'scores')
        working.extend(stat_path(k,sc) for k in stats)
        working.extend(p for p in files_for(row,complete) if not p.is_dir())
    check(len(kept)==96 and len(records)==1864,len(kept),len(records))
    dest=ROOT/'recovery'
    working.extend([ROOT/'inputs7.json',ROOT/'manifest.json'])
    for p in sorted(set(working)):
        seen[str(p.relative_to(ROOT))]=sha(p)
    for r in raw:
        for base_path,expected in [(PREDS/r['scene']/'object_masks.pkl',r['b0_sha256']),(FRAMES/r['scene']/'sam_masks.pkl',r['sam_sha256'])]:
            check(seen[str(base_path.relative_to(ROOT))]==expected,r['scene'],base_path.name)
    dump(dest/'checkpoint_sha256.json',seen)
    report=dict(stages=dict(Counter(x['stage'] for x in records)),observations=len(records),
                files=len(seen),base=dict(full=distribution([a['seconds']+b['seconds'] for a,b in zip(raw,base)]),
                    cached=distribution([b['seconds'] for b in base]),peak_GiB=max(r['peak'] for r in raw)/2**30),
                old_vs_new={k:sum(v[k] for v in raw) for k in ['frames_identical','sam_bytes_identical','exact','same_masks','tracks','prior_tracks','matched_tracks']},
                generated={k:sum(r.get(k,0) for r in records) for k in ['n_local','n_global','n_links','n_parts']},
                completed_queries={k:sum(r['queries'] for r in records if r['stage']==k) for k in VLM[:4]},
                completed=kept)
    dump(dest/'checkpoint.json',report)
    fields=list(dict.fromkeys(k for row in records for k in row))
    with (dest/'checkpoint_stages.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print(len(records),'measurements,',len(kept),'scored scenes,',len(seen),'files sealed.')
def verify():
    seen=json.loads((ROOT/'recovery/checkpoint_sha256.json').read_text())
    for name,ref in seen.items():
        check(sha(ROOT/name)==ref,name,'changed since checkpoint')
    print(len(seen),'checkpoint files verified.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',action='store_true')
    args=ap.parse_args()
    if args.freeze:
        check(not (ROOT/'recovery/checkpoint.json').exists(),'existing checkpoint')
        freeze()
    else:
        verify()
