"""Start a lane's downstream steps once its own raw job releases the device."""
import sys,json,subprocess
from common7 import ROOT,SRC,stat_path,scenarios,sha,PREDS,FRAMES
lane=int(sys.argv[1])
assert lane in (0,1,2)
if (p:=ROOT/f'lane_{lane}.lock').exists():
    import fcntl
    with p.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
rows=[row for row in scenarios() if row['lane']==lane]
for row in rows:
    name=row['scene']
    data=json.loads(stat_path('raw',name).read_text())
    assert data['lane']==lane and data['gpu']==str(lane+1)
    assert data['b0_sha256']==sha(PREDS/name/'object_masks.pkl')
    assert data['sam_sha256']==sha(FRAMES/name/'sam_masks.pkl')
print('Checked',len(rows),'raw outputs on lane',lane,flush=True)
subprocess.run(['bash',SRC/'downstream7.sh',str(lane),str(lane+1)],check=True)
