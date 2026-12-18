"""CPU scoring and output serialization shared across all timing arms."""
from paths7 import *
from pycocotools import mask as mu
sys.path[:0]=[str(R/'scripts'),str(P5/'scripts')]
import stageC2_assemble_r4_and_features as c
import stageD3_freeze_r5d_and_orig as select
from precheck_and_freeze_r5d_p5_test import run_p5_on_scene

VIDEOS=('video_1','video_2')
def emit(source,sc,out,method,pixel=None):
    # The same postprocessing is charged in all arms including the cached baseline.
    with timing(False) as t:
        tracks=masks(source,sc)
        pixels=tracks if pixel is None else masks(pixel,sc)
        ranked=[]
        for oid,track in tracks.items():
            if oid in ('H','W'): continue
            values=[obs['cost'] for side in VIDEOS for obs in track.get(side,{}).values()]
            ranked.append((oid,math.fsum(values)/len(values)))
        ranked.sort(key=lambda x:-x[1])
        pieces=defaultdict(list)
        for oid,track in pixels.items():
            if oid in ('H','W'): continue
            for side in VIDEOS:
                for fr,obs in track.get(side,{}).items():
                    pieces[side,fr].append(obs['mask'])
        union={key:mu.merge(rles) for key,rles in pieces.items()}
        writep(out/f'{method}_result.pkl',dict(ranking=ranked,union=union))
    record('emit_'+method,split_for(sc),sc,t,n_tracks=len(ranked),n_pixel=len(pixels)-2)

def split_for(sc):
    return read_stat('raw',sc)['split']

def fuse(sc,out,arm):
    initial=masks(SPACE/'initial',sc)
    counts=json.loads((SPACE/'input'/sc/'.frames_done.json').read_text())
    local=c.load_scores(out/'local_scores.jsonl')
    use_scene=arm=='dual'
    global_scores=c.load_scores(out/'scene_scores.jsonl') if use_scene else {}
    for oid,track in initial.items():
        if oid in ('H','W'):
            continue
        for v,video in enumerate(VIDEOS,1):
            obs=track.get(video,{})
            weight=round(len(obs)/counts[f'n{v}'],6)
            for f,row in obs.items():
                key=f'{sc}|o{oid}|{v}:{int(f)}'
                base=max(float(row['cost']),1e-6)
                q=local.pop(key)['p'][1] if key in local else None
                if use_scene:
                    g=global_scores.pop(key)['p'][1]
                    row['cost']=base*round(math.sqrt(g*q) if q is not None else g,5)
                else:
                    row['cost']=weight*(base*q if q is not None else base)
    assert not global_scores and not local
    writep(SPACE/arm/sc/'object_masks.pkl',initial)

def initial(sp,sc,out):
    if sp=='warm' or not stat_path('emit_base',sc).is_file():
        emit(SPACE/'initial',sc,out,'base')
    if os.environ.get('COST_READY_ONLY') and not all(
            stat_path(k,sc).is_file() for k in ('local','scene','links','parts')):
        return
    for arm in ('dual','verify'):
        with timing(False) as t:
            fuse(sc,out,arm)
        record('fuse_'+arm,sp,sc,t)
        emit(SPACE/arm,sc,out,arm)
    with timing(False) as t:
        prop=json.loads((out/'proposals.json').read_text())
        _,_,features=c._worker_scene((sc,str(SPACE/'verify'),str(SPACE/'features'),
            prop['r1_tracks'],prop['r3_completions'],prop['r4_parent_proposals'],
            c.load_scores(out/'links_scores.jsonl'),c.load_scores(out/'parts_scores.jsonl'),str(SPACE/'r4')))
        writep(out/'r4_features.pkl',features)
    record('assemble',sp,sc,t,n_r4=len(features['tracks']))

def final(sp,sc,out):
    with timing(False) as t:
        d4=masks(SPACE/'r4',sc)
        features=pick(out/'r4_features.pkl')
        scene_data=pick(out/'contrast.pkl')
        vlm_scores=c.load_scores(out/'background_scores.jsonl')
        ids=sorted(features['tracks'])
        decoded=select.predecode_masks(d4,ids)
        contrast,_=select.compute_track_contrast(scene_data,vlm_scores)
        kept,_,_,_=select.run_step_C_adaptive_px(features,d4,decoded,contrast,use_bg=False)
        mult={oid:contrast[oid]['mult_bg'] for oid in ids}
        tracks,mapping=select.build_subset_pred_with_mult(d4,kept,mult)
        writep(SPACE/'full'/sc/'object_masks.pkl',tracks)
        obj=defaultdict(list)
        for row in vlm_scores.values():
            if row['kind']=='obj':
                a,b,z=row['p']
                obj[sc,int(row['obj'])].append(dict(id=row['id'],p_same=a,p_changed=b,p_unseen=z))
        filtered=run_p5_on_scene(sc,tracks,d4,features,obj,{str(k):v for k,v in mapping.items()})
        writep(SPACE/'filtered'/sc/'object_masks.pkl',filtered['out_om'])
    record('selection',sp,sc,t,n_selected=len(kept))
    emit(SPACE/'full',sc,out,'full',SPACE/'filtered')

def main():
    c.FRAMES_ROOT=select.FRAMES_ROOT=SPACE/'input'
    after=os.environ.get('COST_FINAL')=='1'
    for sp,sc,out in jobs('emit_full' if after else 'assemble'):
        (final if after else initial)(sp,sc,out)

if __name__=='__main__':
    main()
