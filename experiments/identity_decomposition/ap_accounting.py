"""Exact bookkeeping for the area under the all-point precision envelope.
Each credited identity receives interpolated precision / N at its hit rank.
This assigns AP differences descriptively, without counterfactual causal claims.
"""
from pathlib import Path
import json
import numpy as np
HERE = Path(__file__).resolve().parent

def contributions(scenes,method,idx):
    n = sum(len(data['gt']) for data in scenes.values())
    rows = [(r[1],(s,r[idx]) if r[idx] is not None else None)
            for s,data in scenes.items() for r in data[method]]
    rows.sort(key=lambda pair:-pair[0])
    hits = {}
    for rank,(_,k) in enumerate(rows):
        if k is not None:
            hits.setdefault(k,rank)
    flags = np.zeros(len(rows))
    flags[list(hits.values())] = 1
    precision = np.cumsum(flags)/np.arange(1,len(rows)+1)
    env = np.maximum.accumulate(precision[::-1])[::-1]
    return {k:float(env[r])*100/n for k,r in hits.items()}

def main():
    matches = json.loads((HERE/'matches.json').read_text())
    diag = json.loads((HERE/'diagnostics.json').read_text())
    result = {}
    for split,scenes in matches.items():
        for prefix,idx in [('',3),('Type_',4)]:
            a,b = [contributions(scenes,method,idx) for method in ('T1','Full')]
            sets = {'gained':b.keys()-a.keys(),'lost':a.keys()-b.keys(),'retained':a.keys()&b.keys()}
            delta = {name:sum(b.get(k,0)-a.get(k,0) for k in ids) for name,ids in sets.items()}
            assert abs(sum(delta.values())-sum(b.values())+sum(a.values()))<1e-9
            for v,method in [(a,'T1'), (b,'Full')]:
                assert round(sum(v.values()),5) == diag[split]['pooled_ap_percent'][prefix+method]
            result[split+'_'+prefix+'AP'] = {**{k:round(v,5) for k,v in delta.items()}, 'total':round(sum(delta.values()),5)}
    print(result)
    assert result == json.loads((HERE/'ap_accounting.json').read_text())
if __name__ == '__main__':
    main()
