from common_rc import *
guard()
import torch,time
import stageA_extract_geo_dino_4gpu as A
import stageD1_extract_r5d_contrast_4gpu as D
A.FRAMES_ROOT=D.FRAMES_ROOT=F
A.B0_PRED_ROOT=B
mode,shard=sys.argv[1:];shard=int(shard)
assert mode in ['geo','contrast'] and torch.cuda.device_count()==1
x=torch.ones(64,64,device='cuda',dtype=torch.bfloat16)
assert (x@x).mean().item()==64
print(f'GPU {shard} CUDA BF16 OK',flush=True)
start=time.monotonic()
work=scenes()[shard::4]
engine=None
records=[]
for sc in work:
 pa=C/'geo'/f'{sc}.pkl'
 pg=C/'pi3'/f'{sc}.pt'
 pd=C/'contrast'/f'{sc}.pkl'
 if mode=='geo' and all(p.exists() for p in (pa,pg)) and A.is_cache_complete(pa,pg)[0]:continue
 if mode=='contrast' and pd.exists() and D.is_scene_done(pd):continue
 if engine is None:engine,cache=A.build_scenediff_engine('cuda',load_pi3=mode=='geo')
 if mode=='geo':
  row=A.extract_one_scene(engine,cache,sc,pa,pg)
  assert row['n_frames']==2
 else:
  assert pg.is_file()
  pd.parent.mkdir(exist_ok=True,parents=True)
  z=D.extract_scene_contrast(engine,cache,'rc3d',sc,C/'r4',C/'pi3',pd,C/'r5_crops')
  row=dict(scene=sc,n=z['n_r4_objects'],obj=len(z['queries_obj']),bg=len(z['queries_bg']))
 print(row,flush=True)
 records.append(row)
summary=dict(shard=shard,mode=mode,scenes=len(work),completed=len(records),wall=time.monotonic()-start,peakGiB=torch.cuda.max_memory_allocated()/1024**3,records=records)
save(O/f'{mode}.{shard}.json',summary)
print('DONE',len(work),summary['wall'],summary['peakGiB'])

