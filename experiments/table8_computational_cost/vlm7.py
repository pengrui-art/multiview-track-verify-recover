"""Qwen scoring, batch size at most 8 within each scene, with no cross-stage prefix reuse."""
from paths7 import *
from functools import lru_cache
from transformers import AutoModelForImageTextToText,AutoProcessor
import torch
sys.path[:0]=[str(STILL),str(B/'scenediff_b0_vlm_4b/scripts')]
import still_common as sc
from score_verifier import WORDS

def score(model,proc,ids,src,dest):
    items=lines(src)
    rows=[]
    by=defaultdict(list)
    for it in items:
        by[it['item'] if it['task']=='bin3' else 'crop'].append(it)
    for group in by.values():
        for j in range(0,len(group),8):
            batch=group[j:j+8]
            texts=[proc.apply_chat_template([{'role':'user','content':sc.content(it)}],
                      tokenize=False,add_generation_prompt=True,enable_thinking=False) for it in batch]
            enc=sc.encode(proc,texts,[im for it in batch for im in sc.images(it)],'V',padding=True).to('cuda')
            with torch.no_grad():
                logits=model(**enc,logits_to_keep=1).logits[:, -1].float()
                prob=torch.softmax(logits,-1)
                vals=torch.stack([prob[:,idx].sum(-1) for idx in ids],-1)
                mass=vals.sum(-1,keepdim=True)
                norm=vals/mass.clamp(min=1e-9)
            for item,ps,m in zip(batch,norm.cpu().tolist(),mass.squeeze(-1).cpu().tolist(),strict=True):
                row={k:item[k] for k in ('id','item','group','gold','obj','kind','query')}
                row.update(p=[round(x,5) for x in ps],raw_mass=round(m,5))
                rows.append(row)
    jsonlines(dest,rows)
    return len(rows)

def main():
    torch.set_num_threads(4)
    sc.load_image=lru_cache(maxsize=96)(sc.load_image)
    proc=AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side='left'
    model=AutoModelForImageTextToText.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    ids=[sorted({proc.tokenizer(x,add_special_tokens=False)['input_ids'][0] for x in (w,w.capitalize())}) for w in WORDS]
    labels=os.environ.get('COST_LABELS','local,scene,links,parts').split(',')
    for sp,scn in targets():
        if os.environ.get('COST_SMOKE') and sp!='warm':
            continue
        out=paths(scn)
        for tag in labels:
            if stat_path(tag,scn).exists() and sp!='warm':
                continue
            sc.load_image.cache_clear()
            src,dest=out/f'{tag}.jsonl',out/f'{tag}_scores.jsonl'
            with timing() as t:
                n=score(model,proc,ids,src,dest)
            rows=lines(dest)
            assert len({r['id'] for r in rows})==n and all(abs(sum(x['p'])-1)<3e-5 for x in rows)
            record(tag,sp,scn,t,queries=n)

if __name__=='__main__':
    main()
