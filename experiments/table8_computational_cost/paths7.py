"""Per-group paths stay stable when a job resumes on another GPU."""
from common7 import *
LANE=int(os.environ['COST_LANE'])
SPACE=W/f'lane{LANE}'
def paths(sc):
    alias=f'warm_{LANE}' if sc==VAL else sc
    assert stat_path('raw',sc).is_file()
    for group,orig in [('input',FRAMES),('initial',PREDS)]:
        target=orig/alias
        link=SPACE/group/sc
        link.parent.mkdir(exist_ok=True,parents=True)
        if not link.exists():
            link.symlink_to(target,target_is_directory=True)
        assert link.resolve()==target.resolve()
    p=SPACE/'items'/sc
    p.mkdir(exist_ok=True,parents=True)
    return p

def jobs(stage):
    for sp,sc in targets():
        if os.environ.get('COST_SMOKE') and sp!='warm':
            continue
        if sp!='warm' and stat_path(stage,sc).exists():
            continue
        yield sp,sc,paths(sc)
def writep(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('wb') as f:
        pickle.dump(x,f,protocol=pickle.HIGHEST_PROTOCOL)
