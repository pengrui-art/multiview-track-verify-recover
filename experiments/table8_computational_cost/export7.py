"""Validate the local outputs before exporting the timing records for the paper."""
from common7 import *
from table7_audit import STAGES, VLM, RECIPES, build, check
from pycocotools import mask as mu
from statistics import fmean
SIDES = ('video_1','video_2')

def tracks(om):
    return {k:v for k,v in om.items() if k not in ('H','W')}

def instances(track):
    for v in SIDES:
        for f,item in sorted(track.get(v,{}).items()):
            yield v,f,item

def signature(track):
    return tuple((v,int(f),tuple(item['mask']['size']),item['mask']['counts'])
                 for v,f,item in instances(track))

def compare(sc,row,initial):
    prior=masks(SD/'outputs/scenediff_pred',sc)
    check((prior==initial)==row['exact'] and row['tracks']==len(tracks(initial)) and
          row['prior_tracks']==len(tracks(prior)),sc,'initial tracks')
    a,b = (Counter(map(signature,tracks(om).values())) for om in (initial,prior))
    row.update(same_masks=(a==b),matched_tracks=sum((a&b).values()))

def products(sc,folder,measurements,initial,actual=None):
    out=folder/'items'/sc
    scores={}
    files={}
    for k in VLM:
        src=out/(k+'.jsonl')
        dest=out/(k+'_scores.jsonl')
        q=lines(src)
        data=lines(dest)
        ids={r['id'] for r in q}
        check(ids=={r['id'] for r in data} and len(ids)==len(q)==len(data)==measurements[k]['queries'],sc,k,'ids')
        check(all(r['group']==sc and len(r['p'])==3 and abs(sum(r['p'])-1)<3e-5 and
                  all(0<=x<=1 for x in r['p']) for r in data),sc,k,'posterior')
        check(all(Path(f).is_relative_to(folder) and Path(f).is_file() for r in q for f in r['images']),sc,k,'files')
        scores[k]={r['id']:r['p'][1] for r in data}
        files[k]=[sha(src),sha(dest)]
    check(scores['local'].keys()<=scores['scene'].keys(),sc,'alignment')
    n=0
    verify=masks(folder/'verify',sc)
    dual=masks(folder/'dual',sc)
    for oid,tr in tracks(initial).items():
        check(signature(tr)==signature(verify[oid])==signature(dual[oid]),sc,oid,'changed mask')
        for v,f,item in instances(tr):
            key=f"{sc}|o{oid}|{v[-1]}:{int(f)}"
            p=scores['scene'][key]
            q=scores['local'].get(key)
            z=max(float(item['cost']),1e-6)
            wt=round(len(tr[v])/measurements['raw']['n'+v[-1]],6)
            expected=[z*round(p if q is None else math.sqrt(p*q),5),wt*z*(1 if q is None else q)]
            for cur,val in zip((dual,verify),expected):
                check(math.isclose(cur[oid][v][f]['cost'],val,abs_tol=1e-12),sc,oid,'score mismatch')
            n+=1
    check(n==len(scores['scene']),sc,'global scores')
    full=masks(folder/'full',sc)
    filtered=masks(folder/'filtered',sc)
    check(not (Counter(map(signature,tracks(filtered).values()))-Counter(map(signature,tracks(full).values()))),sc,'pixel subset')
    for name,om in [('base',initial),('dual',dual),('verify',verify),('full',full)]:
        result=out/f'{name}_result.pkl'
        saved=pick(result)
        ranking=saved['ranking']
        check(len(ranking)==len(tracks(om))==len(set(k for k,_ in ranking)) and
              ranking==sorted(ranking,key=lambda pair:-pair[1]),sc,name,'ranking order')
        for oid,score in ranking:
            check(math.isclose(score,fmean(float(it['cost']) for _,_,it in instances(om[oid])),abs_tol=1e-12),sc,name,oid)
        regions=defaultdict(list)
        for t in tracks(filtered if name=='full' else om).values():
            for v,f,inst in instances(t):
                regions[v,f].append(inst['mask'])
        check({k:mu.merge(v) for k,v in regions.items()}==saved['union'],sc,name,'pixel output')
        files[name+'_result']=sha(result)
    return files

def main():
    target=ROOT/'release'
    target.mkdir(parents=True,exist_ok=True)
    rows=[]
    checksums={}
    manifest=json.loads((ROOT/'manifest.json').read_text())
    dump(target/'manifest.json',manifest)
    restart=None
    if (ROOT/'restart7.json').is_file():
        restart=json.loads((ROOT/'restart7.json').read_text())
        dump(target/'restart7.json',restart)
    for stage in STAGES:
        files={p.stem for p in (STATS/stage).glob('*.json')}
        check(files=={r['scene'] for r in scenarios()}|{'warm_0','warm_1','warm_2'},stage,'file list')
        for lane in range(3):
            warm=json.loads((STATS/stage/f'warm_{lane}.json').read_text())
            warm_gpu=lane+1
            if restart and stage not in ('raw','align','recovery'):
                warm_gpu=restart['resumed_gpu_by_lane'][lane]
            check(warm['scene']==VAL and warm['split']=='warm' and warm['lane']==lane and
                  warm['gpu']==str(warm_gpu),stage,lane,'warmup')
    for row in scenarios():
        sc=row['scene']
        readings={k:read_stat(k,sc) for k in STAGES}
        for k,item in readings.items():
            check(item['stage']==k and item['scene']==sc, sc,k)
        raw=readings['raw']
        check(sha(PREDS/sc/'object_masks.pkl')==raw['b0_sha256'] and
              sha(FRAMES/sc/'sam_masks.pkl')==raw['sam_sha256'],sc,'input digest')
        initial=masks(PREDS,sc)
        compare(sc,raw,initial)
        checksums[sc]=products(sc,W/f"lane{row['lane']}",readings,initial)
        rows.extend(readings.values())
    dump(ROOT/'output_digests.json',checksums)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (target/'table7_stages.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    build(target,write=True)
    build(target)

if __name__=='__main__':
    main()
